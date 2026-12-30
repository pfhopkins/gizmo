#include <Kokkos_Core.hpp>
#include <mpi.h>
#include "ml_state_registry.h"
#include "../declarations/allvars.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_deploy_engine.h"
#ifdef GALSF_RESOLVEDISM_RECORDS
#include "../galaxy_sf/single_star_record.h"
#endif
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <exception>
#include "../declarations/gpu_dispatch_templates.h"
#include <type_traits>
#include <utility>
#include <vector>

// Native nontrimming, rank-local memory admission (core/proto.h). Avoid that
// umbrella header's unrelated gravity/cooling/HDF5 declarations in this GPU TU.
int gizmo_tree_speculative_grow_fits(size_t host_bytes, size_t dev_bytes);

namespace ml_state {
namespace {

template<class T>
constexpr size_t element_count = sizeof(T) / sizeof(std::remove_all_extents_t<T>);

template<class T>
constexpr NativeScalar scalar_kind()
{
    if constexpr(std::is_same_v<T, bool>) {return NativeScalar::Boolean;}
    else if constexpr(std::is_floating_point_v<T>) {return NativeScalar::Floating;}
    else if constexpr(std::is_enum_v<T>) {return scalar_kind<std::underlying_type_t<T>>();}
    else if constexpr(std::is_integral_v<T> && std::is_signed_v<T>) {return NativeScalar::SignedInteger;}
    else if constexpr(std::is_integral_v<T>) {return NativeScalar::UnsignedInteger;}
    else {return NativeScalar::Opaque;}
}

template<class T>
struct NativeComponents {
    using Scalar = T;
    static constexpr auto layout = scalar_kind<T>() == NativeScalar::Opaque ? NativeElement::Opaque : NativeElement::Scalar;
    static constexpr size_t count = 1;
};

template<class T>
struct NativeComponents<Vec3<T>> {
    using Array = decltype(Vec3<T>::data);
    using Scalar = std::remove_extent_t<Array>;
    static constexpr auto layout = NativeElement::Vector;
    static constexpr size_t count = std::extent_v<Array>;
};

template<class T>
struct NativeComponents<Mat3<T>> {
    using Rows = decltype(Mat3<T>::row);
    using Row = NativeComponents<std::remove_extent_t<Rows>>;
    using Scalar = typename Row::Scalar;
    static constexpr auto layout = NativeElement::Matrix;
    static constexpr size_t count = std::extent_v<Rows> * Row::count;
};

template<class T>
struct NativeComponents<SymmetricTensor2<T>> {
    using Array = decltype(SymmetricTensor2<T>::data);
    using Scalar = std::remove_extent_t<Array>;
    static constexpr auto layout = NativeElement::PackedSymmetric;
    static constexpr size_t count = std::extent_v<Array>;
};

template<class T, size_t... Axes>
constexpr std::array<size_t, sizeof...(Axes)> native_extents(std::index_sequence<Axes...>)
{
    return {std::extent_v<T, Axes>...};
}

template<class T>
constexpr auto field_extents = native_extents<T>(std::make_index_sequence<std::rank_v<T>>{});

template<class T>
constexpr NativeShape native_shape()
{
    using Element = std::remove_all_extents_t<T>;
    using Components = NativeComponents<Element>;
    using Scalar = typename Components::Scalar;
    constexpr auto kind = scalar_kind<Scalar>();
    static_assert(kind == NativeScalar::Opaque || sizeof(Element) == sizeof(Scalar) * Components::count);
    return {kind, Components::layout, kind == NativeScalar::Opaque ? 0 : sizeof(Scalar),
            Components::count, field_extents<T>.data(), field_extents<T>.size()};
}

static_assert(native_shape<Mat3<float>[2]>().element == NativeElement::Matrix &&
              native_shape<Mat3<float>[2]>().components == 9 &&
              native_shape<Mat3<float>[2]>().scalar_bytes == sizeof(float) &&
              native_shape<Mat3<float>[2]>().rank == 1 &&
              native_shape<Mat3<float>[2]>().extents[0] == 2);

#ifdef GALSF_RESOLVEDISM_RECORDS
#define COUNT_STELLAR_FIELD(type, member, comment) + 1
constexpr size_t stellar_field_count = 0 GALSF_RESOLVEDISM_RECORD_FIELDS(COUNT_STELLAR_FIELD);
#undef COUNT_STELLAR_FIELD
#define SIZE_STELLAR_FIELD(type, member, comment) + sizeof(type)
constexpr size_t stellar_packed_bytes = 0 GALSF_RESOLVEDISM_RECORD_FIELDS(SIZE_STELLAR_FIELD);
#undef SIZE_STELLAR_FIELD

constexpr auto stellar_catalogue()
{
    std::array<StellarAttachmentField, stellar_field_count> out{};
    size_t field = 0, offset = 0;
#define DESCRIBE_STELLAR_FIELD(type, member, comment)                                   \
    static_assert(std::is_trivially_copyable_v<type> &&                                 \
                  !std::is_pointer_v<std::remove_all_extents_t<type>>);                  \
    out[field++] = {#member, comment, native_shape<type>(), offset, sizeof(type)};       \
    offset += sizeof(type);
    GALSF_RESOLVEDISM_RECORD_FIELDS(DESCRIBE_STELLAR_FIELD)
#undef DESCRIBE_STELLAR_FIELD
    return out;
}
constexpr auto stellar_fields = stellar_catalogue();
#endif

#define STATE_FIELD_TYPE(type, member) decltype(std::declval<type &>().member)
#define STATE_FIELD(type, column, member, units, category, scale, clock)                         \
    {#member, units, Storage::column, Role::category, Scaling::scale, clock,                     \
     offsetof(type, member), sizeof(std::remove_all_extents_t<STATE_FIELD_TYPE(type, member)>),   \
     element_count<STATE_FIELD_TYPE(type, member)>, native_shape<STATE_FIELD_TYPE(type, member)>()}
#define P_FIELD(...) STATE_FIELD(particle_data, Particle, __VA_ARGS__)
#define C_FIELD(...) STATE_FIELD(gas_cell_data, Cell, __VA_ARGS__)

struct ByteRange {
    size_t begin;
    size_t end;
    const char *work_counter_name = nullptr;
};

#define EXCL_RANGE(type, member) \
    ByteRange{offsetof(type, member), offsetof(type, member) + sizeof(decltype(type::member))}
#define WORK_RANGE(type, member) \
    ByteRange{offsetof(type, member), offsetof(type, member) + sizeof(decltype(type::member)), #member}

/* Explicit native-owned particle_data exclusion ranges preserved across FullPhysics restore:
 *  - Identity & scheduler ownership (ID, ID_child_number, ID_generation, Type, TimeBin, wakeup)
 *  - Pending tree-momentum & per-step feedback accumulators (dp, SNe_ThisTimeStep, MassReturn_ThisTimeStep, ...)
 *  - Live domain load-balance counters (GravWork, MinGravWorkBin, MinExtraWorkBin, ExtraWorkEstimate)
 *  - Native handles & external-writer indices (FluidType, StarIdx, SwallowID, IndexMapToTempStruc,
 *    Sink_Ngb_Flag, Sink_TimeBinGasNeighbor, Min_Distance_to_Sink, Min_xyz_to_Sink, Grain_CoagClaim,
 *    SUBFIND/FOF tags, KETJU chain/integrated handles) */
constexpr ByteRange particle_exclusions_raw[] = {
    EXCL_RANGE(particle_data, Type),
    EXCL_RANGE(particle_data, TimeBin),
#ifdef HYDRO_MULTIFLUID
    EXCL_RANGE(particle_data, FluidType),
#endif
    EXCL_RANGE(particle_data, ID),
    EXCL_RANGE(particle_data, ID_child_number),
    EXCL_RANGE(particle_data, ID_generation),
#ifdef GALSF_RESOLVEDISM_RECORDS
    EXCL_RANGE(particle_data, StarIdx),
#endif
    EXCL_RANGE(particle_data, dp),
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
    EXCL_RANGE(particle_data, SNe_ThisTimeStep),
#if defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_RESOLVEDISM_MASS_RETURN_EVENTS)
    EXCL_RANGE(particle_data, MassReturn_ThisTimeStep),
#ifdef GALSF_FB_FIRE_RPROCESS
    EXCL_RANGE(particle_data, RProcessEvent_ThisTimeStep),
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    EXCL_RANGE(particle_data, AgeDeposition_ThisTimeStep),
#endif
#endif
#endif
#if defined(DO_FLUID_ALTSPECIES_DRAG_CALCULATION) && defined(GRAIN_EVOLUTION) && ((GRAIN_EVOLUTION) & 1)
    EXCL_RANGE(particle_data, Grain_CoagClaim),
#endif
#ifdef SINK_PARTICLES
    EXCL_RANGE(particle_data, SwallowID),
    EXCL_RANGE(particle_data, IndexMapToTempStruc),
#if (SINGLE_STAR_SINK_FORMATION & 8)
    EXCL_RANGE(particle_data, Sink_Ngb_Flag),
#endif
    EXCL_RANGE(particle_data, Sink_TimeBinGasNeighbor),
#endif
#ifdef SINK_CALC_DISTANCES
    EXCL_RANGE(particle_data, Min_Distance_to_Sink),
    EXCL_RANGE(particle_data, Min_xyz_to_Sink),
#endif
#ifdef SUBFIND
    EXCL_RANGE(particle_data, GrNr),
    EXCL_RANGE(particle_data, SubNr),
    EXCL_RANGE(particle_data, targettask),
    EXCL_RANGE(particle_data, origintask2),
    EXCL_RANGE(particle_data, origintask),
    EXCL_RANGE(particle_data, submark),
    EXCL_RANGE(particle_data, origindex),
#endif
    WORK_RANGE(particle_data, GravWork),
    WORK_RANGE(particle_data, MinGravWorkBin),
#if defined(GALSF) && !defined(CHIMES)
    WORK_RANGE(particle_data, MinExtraWorkBin),
    WORK_RANGE(particle_data, ExtraWorkEstimate),
#endif
    EXCL_RANGE(particle_data, wakeup),
#ifdef KETJU_REGULARIZATION
    EXCL_RANGE(particle_data, KetjuChainID),
    EXCL_RANGE(particle_data, KetjuIntegrated),
#endif
};

/* Explicit native-owned gas_cell_data exclusion ranges preserved across CellRestore::Physics:
 *  - Live domain load-balance counters (HydroWorkEstimate, MinHydroWorkBin)
 *  - External neighbor-pass pair counter (MetalExchangeNumPairs) */
constexpr ByteRange cell_exclusions_raw[] = {
    WORK_RANGE(gas_cell_data, HydroWorkEstimate),
    WORK_RANGE(gas_cell_data, MinHydroWorkBin),
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    EXCL_RANGE(gas_cell_data, MetalExchangeNumPairs),
#endif
};

#undef EXCL_RANGE
#undef WORK_RANGE

template<size_t N>
constexpr bool valid_exclusions(const ByteRange (&ranges)[N], size_t row_size)
{
    for(size_t i = 0; i < N; ++i) {
        if(ranges[i].begin >= ranges[i].end || ranges[i].end > row_size) {return false;}
        for(size_t j = 0; j < i; ++j) {
            if(ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end) {return false;}
        }
    }
    return true;
}

template<size_t N>
constexpr std::array<ByteRange, N> sort_ranges(const ByteRange (&raw)[N])
{
    std::array<ByteRange, N> out{};
    for(size_t i = 0; i < N; ++i) {out[i] = raw[i];}
    for(size_t i = 1; i < N; ++i) {
        ByteRange key = out[i];
        size_t j = i;
        while(j > 0 && out[j - 1].begin > key.begin) {
            out[j] = out[j - 1];
            --j;
        }
        out[j] = key;
    }
    return out;
}

static_assert(valid_exclusions(particle_exclusions_raw, sizeof(particle_data)),
              "particle_data exclusion ranges must be in-bounds and non-overlapping.");
static_assert(valid_exclusions(cell_exclusions_raw, sizeof(gas_cell_data)),
              "gas_cell_data exclusion ranges must be in-bounds and non-overlapping.");

constexpr auto particle_exclusions = sort_ranges(particle_exclusions_raw);
constexpr auto cell_exclusions = sort_ranges(cell_exclusions_raw);

template<size_t N>
struct RestorePlan {
    std::array<RestoreSpan, N + 1> spans{};
    size_t count = 0;
};

template<size_t N>
constexpr RestorePlan<N> restore_plan(size_t row_size, const std::array<ByteRange, N> &exclusions)
{
    RestorePlan<N> plan;
    size_t cursor = 0;
    for(const ByteRange &range : exclusions) {
        if(range.begin > cursor) {plan.spans[plan.count++] = {cursor, range.begin - cursor};}
        cursor = range.end;
    }
    if(cursor < row_size) {plan.spans[plan.count++] = {cursor, row_size - cursor};}
    return plan;
}

constexpr auto particle_restore_plan = restore_plan(sizeof(particle_data), particle_exclusions);
constexpr auto cell_restore_plan = restore_plan(sizeof(gas_cell_data), cell_exclusions);

template<size_t N>
inline void copy_restore_spans(std::byte *dst, const std::byte *src, const RestorePlan<N> &plan)
{
    for(size_t i = 0; i < plan.count; ++i) {
        const auto &span = plan.spans[i];
        std::memcpy(dst + span.offset, src + span.offset, span.bytes);
    }
}

constexpr Field catalogue[] = {
    P_FIELD(ID, "identifier", Identity, Discrete, "identity"),
    P_FIELD(ID_child_number, "identifier", Identity, Discrete, "identity"),
    P_FIELD(ID_generation, "lineage counter", Identity, Discrete, "identity"),
    P_FIELD(Type, "particle type", Identity, Discrete, "identity"),
    P_FIELD(TimeBin, "time bin", Clock, Discrete, "assigned step"),
    P_FIELD(Ti_begstep, "integer timeline", Clock, Discrete, "opening kick"),
    P_FIELD(Ti_current, "integer timeline", Clock, Discrete, "particle drift time"),
    P_FIELD(dt_step, "integer timeline interval", Clock, Discrete, "assigned step"),
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    P_FIELD(TimestepDilationFactor, "dimensionless", Clock, Intensive, "assigned step"),
#endif
    P_FIELD(Pos, "native coordinate length", Primary, Intensive, "particle drift time"),
    P_FIELD(Vel, "native kick velocity", Primary, Intensive, "last kick"),
    P_FIELD(Mass, "mass", Primary, Extensive, "current particle state"),
    P_FIELD(dp, "native momentum", Pending, Extensive, "pending tree update"),
    P_FIELD(GravAccel, "acceleration", Rebuildable, Intensive, "last force evaluation"),
    P_FIELD(OldAcc, "acceleration", Rebuildable, Intensive, "stored force history"),
    P_FIELD(OldAcc_LatestWalk, "acceleration", Rebuildable, Intensive, "last tree walk"),
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
    P_FIELD(GravAccel_Retained, "acceleration", Rebuildable, Intensive, "last tree walk"),
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    P_FIELD(time_since_last_treeforce, "time", Clock, Intensive, "force history"),
    P_FIELD(tdyn_step_for_treeforce, "time", Clock, Intensive, "force history"),
#endif
#ifdef COMPUTE_JERK_IN_GRAVTREE
    P_FIELD(GravJerk, "acceleration per time", Rebuildable, Intensive, "last force evaluation"),
#endif
    P_FIELD(KernelRadius, "native coordinate length", Rebuildable, Intensive, "particle drift time"),
    P_FIELD(ForceSoftening, "native coordinate length", Rebuildable, Intensive, "last force evaluation"),
    P_FIELD(NumNgb, "cube root of neighbor count", Rebuildable, Intensive, "particle drift time"),
    P_FIELD(DrkernNgbFactor, "dimensionless", Rebuildable, Intensive, "density evaluation"),
    P_FIELD(Particle_DivVel, "inverse time", Rebuildable, Intensive, "density evaluation"),
    P_FIELD(wakeup, "wakeup flag", Pending, Discrete, "pending timestep synchronization"),
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    P_FIELD(DensityAroundParticle, "native density", Rebuildable, Intensive, "neighbor evaluation"),
#endif
#if defined(DO_DENSITY_AROUND_NONGAS_PARTICLES) || defined(COOLING)
    P_FIELD(GradRho, "native density gradient", Rebuildable, Intensive, "neighbor evaluation"),
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
    P_FIELD(AGS_zeta, "native adaptive softening correction", Rebuildable, Intensive, "last softening correction evaluation"),
#endif
#ifdef RT_SOURCE_INJECTION
    P_FIELD(KernelSum_Around_RT_Source, "dimensionless kernel weight sum", Rebuildable, Intensive, "density evaluation for radiation injection"),
#endif
#ifdef METALS
    P_FIELD(Metallicity, "native composition fractions and passive scalars", Primary, Intensive, "current composition"),
#endif
#ifdef DO_FLUID_ALTSPECIES_DRAG_CALCULATION
#ifdef GRAIN_FLUID
    P_FIELD(Grain_Size, "centimeters", Primary, Intensive, "last grain evolution update"),
#endif
    P_FIELD(Gas_Density, "native density", Rebuildable, Intensive, "last drag neighborhood evaluation"),
    P_FIELD(Gas_Temperature, "kelvin", Rebuildable, Intensive, "last drag neighborhood evaluation"),
    P_FIELD(Gas_fion, "ionized fraction or unavailable sentinel", Rebuildable, Intensive, "last drag neighborhood evaluation"),
    P_FIELD(Gas_Velocity, "native velocity", Rebuildable, Intensive, "last drag neighborhood evaluation"),
    P_FIELD(Grain_AccelTimeMin, "native time", Clock, Intensive, "last drag or backreaction timestep limit"),
#ifdef GRAIN_BACKREACTION
    P_FIELD(Grain_DeltaMomentum, "native momentum", Pending, Extensive, "pending drag backreaction"),
#ifdef CBE_INTEGRATOR_DUST
    P_FIELD(Grain_DeltaInternalEnergyDrag, "native energy", Pending, Extensive, "pending drag heating"),
#ifdef CBE_DUST_PHASE_TRANSFER
    P_FIELD(Grain_PhaseMass, "native mass", Pending, Extensive, "pending dust phase exchange"),
    P_FIELD(Grain_PhaseMomentum, "native momentum", Pending, Extensive, "pending dust phase exchange"),
    P_FIELD(Grain_PhaseKineticEnergy, "native energy", Pending, Extensive, "pending dust phase exchange"),
#endif
#endif
#endif
#ifdef DO_FLUID_DRAG_CALCULATION_WITHBFIELDS
    P_FIELD(Gas_B, "native magnetic field", Rebuildable, Intensive, "last drag neighborhood evaluation"),
#endif
#ifdef GRAIN_EVOLUTION
    P_FIELD(Composition, "species mass fraction", Primary, Intensive, "last grain evolution update"),
#if (GRAIN_EVOLUTION & (32|64))
    P_FIELD(Gas_VolatileSpecies, "species mass fraction", Rebuildable, Intensive, "last drag neighborhood evaluation"),
    P_FIELD(Grain_DeltaVolatileMass, "native mass per species", Pending, Extensive, "pending gas and grain exchange"),
    P_FIELD(Grain_DeltaInternalEnergyHeating, "native energy", Pending, Extensive, "pending latent heat transfer"),
#endif
#endif
#endif
#ifdef GALSF
    P_FIELD(StellarAge, "simulation time or scale factor", Primary, Intensive, "formation event"),
#endif
#ifdef SINK_PARTICLES
    P_FIELD(SwallowID, "identifier", Pending, Discrete, "pending sink event"),
    P_FIELD(Sink_Mass, "mass", Primary, Extensive, "current sink state"),
    P_FIELD(Sink_Formation_Mass, "mass", Primary, Extensive, "formation event"),
    P_FIELD(Sink_Mdot, "mass per time", Rebuildable, Extensive, "last sink evaluation"),
#ifdef GRAIN_FLUID
    P_FIELD(Sink_Dust_Mass, "native mass", Primary, Extensive, "last sink capture of dust"),
#endif
#ifdef SINK_WIND_SPAWN
    P_FIELD(unspawned_wind_mass, "mass", Pending, Extensive, "pending wind injection"),
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
    P_FIELD(unspawned_snia_mass, "mass", Pending, Extensive, "pending supernova ejecta"),
#endif
#ifdef SINGLE_STAR_FB_JETS
    P_FIELD(unspawned_jet_mass, "mass", Pending, Extensive, "pending jet injection"),
#endif
#endif
#ifdef SINK_ALPHADISK_ACCRETION
    P_FIELD(Sink_Mass_Reservoir, "mass", Primary, Extensive, "current sink state"),
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
    P_FIELD(SwallowTime, "time", Pending, Intensive, "pending sink event"),
#endif
#if defined(SINK_SWALLOWGAS) && !defined(SINK_GRAVCAPTURE_GAS)
    P_FIELD(Sink_AccretionDeficit, "mass", Pending, Extensive, "continuous inflow minus discrete catch-up"),
#endif
#ifdef SINK_FOLLOW_ACCRETED_ANGMOM
    P_FIELD(Sink_Specific_AngMom, "sink angular momentum per mass or unit direction", Primary, Intensive, "current sink or stellar state"),
#endif
#endif
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
    P_FIELD(Potential, "native specific gravitational potential", Rebuildable, Intensive, "last gravity evaluation"),
#endif
#ifdef PMGRID
    P_FIELD(GravPM, "acceleration", Rebuildable, Intensive, "last long-range particle mesh solve"),
#if defined(EVALPOTENTIAL)
    P_FIELD(PM_Potential, "native specific gravitational potential", Rebuildable, Intensive, "last long-range particle mesh solve"),
#endif
#endif
#ifdef GALSF_SFR_IMF_VARIATION
    P_FIELD(IMF_Mturnover, "solar masses", Primary, Intensive, "stellar formation"),
#endif
#ifdef GALSF_SFR_IMF_SAMPLING
    P_FIELD(IMF_NumMassiveStars, "surviving massive stars", Primary, Extensive, "last stellar population update"),
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
    P_FIELD(TimeDistribOfStarFormation, "native physical time", Primary, Intensive, "stellar formation"),
    P_FIELD(IMF_WeightedMeanStellarFormationTime, "simulation time or scale factor", Primary, Intensive, "last massive-star formation"),
#endif
#endif
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
    P_FIELD(CBE_Rad_moments, "radiation moments per bin and basis", Primary, Extensive, "last radiation update"),
    P_FIELD(CBE_Rad_moments_pred, "radiation moments per bin and basis", Predicted, Extensive, "prediction time"),
    P_FIELD(CBE_Rad_moments_dt, "radiation moments per time per bin and basis", Pending, Extensive, "transport source interval"),
#ifdef RT_INFRARED
    P_FIELD(CBE_Rad_IR_S, "IR radiation source moments per basis", Primary, Extensive, "last radiation update"),
    P_FIELD(CBE_Rad_IR_S_pred, "IR radiation source moments per basis", Predicted, Extensive, "prediction time"),
    P_FIELD(CBE_Rad_IR_S_dt, "IR radiation source moments per time per basis", Pending, Extensive, "transport source interval"),
#endif
#endif
    C_FIELD(Mass, "mass", Primary, Extensive, "current gas state"),
    C_FIELD(Density, "native density", Rebuildable, Intensive, "density evaluation or drift"),
    C_FIELD(Pressure, "native pressure", Rebuildable, Intensive, "equation-of-state evaluation"),
    C_FIELD(InternalEnergy, "energy per mass", Primary, Intensive, "last thermal update"),
    C_FIELD(InternalEnergyPred, "energy per mass", Predicted, Intensive, "prediction time"),
    C_FIELD(DtInternalEnergy, "energy per mass per time", Pending, Intensive, "hydro source interval"),
    C_FIELD(VelPred, "native velocity", Predicted, Intensive, "prediction time"),
    C_FIELD(HydroAccel, "acceleration", Rebuildable, Intensive, "last hydro force evaluation"),
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_DUST)
    C_FIELD(CBE_GrainNumber, "grain number proxy", Primary, Extensive, "last dust transport update"),
    C_FIELD(CBE_GrainNumber_dt, "grain number proxy per time", Pending, Extensive, "dust transport source interval"),
#ifdef GRAIN_EVOLUTION
    C_FIELD(CBE_DustSpeciesMass, "native mass per species", Primary, Extensive, "last dust transport update"),
    C_FIELD(CBE_DustSpeciesMass_dt, "native mass per species per time", Pending, Extensive, "dust transport source interval"),
#endif
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    C_FIELD(CBE_Rad_moments, "radiation moments per bin and basis", Primary, Extensive, "last radiation update"),
    C_FIELD(CBE_Rad_moments_pred, "radiation moments per bin and basis", Predicted, Extensive, "prediction time"),
    C_FIELD(CBE_Rad_moments_dt, "radiation moments per time per bin and basis", Pending, Extensive, "transport source interval"),
#ifdef RT_INFRARED
    C_FIELD(CBE_Rad_IR_S, "IR radiation source moments per basis", Primary, Extensive, "last radiation update"),
    C_FIELD(CBE_Rad_IR_S_pred, "IR radiation source moments per basis", Predicted, Extensive, "prediction time"),
    C_FIELD(CBE_Rad_IR_S_dt, "IR radiation source moments per time per basis", Pending, Extensive, "transport source interval"),
#endif
#endif
#if defined(GRAIN_EVOLUTION) && (GRAIN_EVOLUTION & (32|64))
    C_FIELD(VolatileSpecies, "species mass fraction", Primary, Intensive, "last gas and grain exchange"),
#endif
    C_FIELD(MaxSignalVel, "velocity", Clock, Intensive, "retained from the last native signal-speed update"),
    C_FIELD(Gradients.Density, "native density per length", Rebuildable, Intensive, "gradient evaluation"),
    C_FIELD(Gradients.Pressure, "native pressure per length", Rebuildable, Intensive, "gradient evaluation"),
    C_FIELD(Gradients.Velocity, "native velocity per length", Rebuildable, Intensive, "gradient evaluation"),
#ifdef GENERAL_RELATIVITY
    C_FIELD(Gradients.RestMassDensity, "native rest-mass density per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#ifdef MAGNETIC
    C_FIELD(Gradients.B, "native magnetic field per length", Rebuildable, Intensive, "gradient evaluation"),
#ifdef DIVBCLEANING_DEDNER
    C_FIELD(Gradients.Phi, "native divergence-cleaning scalar per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#endif
#ifdef DOGRAD_SOUNDSPEED
    C_FIELD(Gradients.SoundSpeed, "native sound speed per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#ifdef DOGRAD_INTERNAL_ENERGY
    C_FIELD(Gradients.InternalEnergy, "native specific energy per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#if defined(TURB_DIFF_METALS) && !defined(TURB_DIFF_METALS_LOWORDER)
    C_FIELD(Gradients.Metallicity, "native composition fraction per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#ifdef COSMIC_RAY_FLUID
    C_FIELD(Gradients.CosmicRayPressure, "native cosmic-ray pressure per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    C_FIELD(Gradients.Rad_E_gamma_ET, "native radiation closure gradient", Rebuildable, Intensive, "gradient evaluation"),
#endif
#if defined(RT_M1_SECONDORDER) && defined(RT_EVOLVE_FLUX)
    C_FIELD(Gradients.Rad_E_gamma_Grad, "native radiation energy gradient", Rebuildable, Intensive, "gradient evaluation"),
    C_FIELD(Gradients.Rad_Flux_Grad, "native radiation flux gradient", Rebuildable, Intensive, "gradient evaluation"),
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & 1)
    C_FIELD(Gradients.ElectronNumberDensity, "native electron number density per length", Rebuildable, Intensive, "gradient evaluation"),
    C_FIELD(Gradients.ElectronTemperature, "native electron temperature per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#if defined(MHD_BATTERY_MECHANISMS) && (MHD_BATTERY_MECHANISMS & (2|4|8))
    C_FIELD(Gradients.E_battery_T2, "native battery electromotive force per length", Rebuildable, Intensive, "gradient evaluation"),
#endif
#ifdef TURB_DIFFUSION
    C_FIELD(TD_DiffCoeff, "native diffusion coefficient", Rebuildable, Intensive, "last turbulent diffusion evaluation"),
#endif
    C_FIELD(ConditionNumber, "dimensionless", Rebuildable, Intensive, "density evaluation"),
    C_FIELD(FaceClosureError, "native closure measure", Rebuildable, Intensive, "last hydro force evaluation"),
    C_FIELD(NV_T, "native moment matrix", Rebuildable, Intensive, "density evaluation"),
    C_FIELD(NV_T_face_weights, "native face weights", Rebuildable, Intensive, "geometry evaluation"),
#ifdef HYDRO_EXACT_FACE_CLOSURE
    C_FIELD(FaceClosurePhi, "native closure vector potential", Rebuildable, Intensive, "face closure projection"),
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    C_FIELD(FaceClosureG, "native closure normalization tensor", Rebuildable, Intensive, "face closure projection"),
    C_FIELD(FaceClosureLambda, "native closure tensor potential", Rebuildable, Intensive, "face closure projection"),
#endif
#endif
#ifdef HYDRO_VOLUME_CORRECTIONS
    C_FIELD(Volume_0, "native volume", Rebuildable, Extensive, "volume correction"),
    C_FIELD(Volume_1, "native volume", Rebuildable, Extensive, "volume correction"),
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
    C_FIELD(Volume_ExplicitInt, "native volume", Primary, Extensive, "last volume kick"),
    C_FIELD(Volume_Pred, "native volume", Predicted, Extensive, "prediction time"),
    C_FIELD(Volume_Target, "native volume", Rebuildable, Extensive, "density evaluation"),
    C_FIELD(dVolume, "native volume", Pending, Extensive, "pending pairwise volume exchange"),
#ifndef GENERAL_RELATIVITY
    C_FIELD(DtVolume, "native volume per time", Pending, Extensive, "hydro source interval"),
#endif
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    C_FIELD(MassTrue, "mass", Primary, Extensive, "last mass kick"),
    C_FIELD(dMass, "mass", Pending, Extensive, "pending hydrodynamic transfer"),
    C_FIELD(DtMass, "mass per time", Pending, Extensive, "hydro source interval"),
    C_FIELD(GravWorkTerm, "native length per time", Pending, Intensive, "last hydro force evaluation"),
    C_FIELD(ParticleVel, "native mesh velocity", Primary, Intensive, "mesh motion"),
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE
    C_FIELD(dHydroMomentum, "native momentum", Pending, Extensive, "pending pairwise momentum exchange"),
    C_FIELD(dHydroEnergy, "native energy", Pending, Extensive, "pending pairwise energy exchange"),
#endif
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    C_FIELD(Dyield, "extensive species exchange by slot", Pending, Extensive, "pending composition update"),
#endif
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    C_FIELD(MetalExchangeNumPairs, "pair count", Pending, Discrete, "gradient pass pair tally"),
#endif
    C_FIELD(Temperature, "kelvin", Rebuildable, Intensive, "thermal anchor"),
    C_FIELD(Gamma, "dimensionless", Primary, Intensive, "composition update"),
    C_FIELD(MeanMolecularWeight, "proton masses", Primary, Intensive, "composition update"),
#ifdef EOS_GENERAL
    C_FIELD(SoundSpeed, "velocity", Rebuildable, Intensive, "equation-of-state evaluation"),
#ifdef EOS_ELASTIC
    C_FIELD(Elastic_Stress_Tensor, "deviatoric stress tensor", Primary, Intensive, "last elastic stress update"),
    C_FIELD(Elastic_Stress_Tensor_Pred, "deviatoric stress tensor", Predicted, Intensive, "prediction time"),
    C_FIELD(Dt_Elastic_Stress_Tensor, "deviatoric stress tensor per time", Pending, Intensive, "hydro source interval"),
#ifdef EOS_ELASTIC_MELT
    C_FIELD(StrengthFraction, "dimensionless thermal softening fraction", Primary, Intensive, "last elastic melt update"),
    C_FIELD(StrengthFractionPred, "dimensionless thermal softening fraction", Predicted, Intensive, "prediction time"),
#endif
#endif
#endif
#if defined(COOLING) || (defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION))
    C_FIELD(Ne, "electrons per hydrogen nucleus", Primary, Intensive, "chemistry update"),
    C_FIELD(HI, "fraction of hydrogen nuclei", Primary, Intensive, "chemistry update"),
#endif
#if (defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)) || (defined(COOLING) && defined(EXTERNAL_CHEMISTRY_REPORTS_SPECIES) && !defined(RT_CHEM_PHOTOION))
    C_FIELD(HII, "fraction of hydrogen nuclei", Primary, Intensive, "chemistry update"),
#endif
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION) && defined(RT_CHEM_PHOTOION_HE)
    C_FIELD(HeI, "native helium abundance", Primary, Intensive, "chemistry update"),
    C_FIELD(HeII, "native helium abundance", Primary, Intensive, "chemistry update"),
    C_FIELD(HeIII, "native helium abundance", Primary, Intensive, "chemistry update"),
#endif
#ifdef GALSF
    C_FIELD(Sfr, "solar masses per year", Rebuildable, Extensive, "last native star formation evaluation"),
#endif
#ifdef GALSF_SUBGRID_WINDS
    C_FIELD(DelayTime, "native physical time", Clock, Intensive, "wind decoupling countdown"),
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION_PER_DIRECTION
    C_FIELD(PhotoionizedUntil, "integer clock", Clock, Discrete, "directional photoionization stamp on the current timebase"),
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    C_FIELD(DelayTimeHII, "native physical time", Clock, Intensive, "HII heating countdown or pending recombination"),
#endif
#ifdef GALSF_RESOLVEDISM_SF_CRITERION
    C_FIELD(SingleStarSFCooldown, "native physical time", Clock, Intensive, "star formation cooldown"),
    C_FIELD(SingleStarSpawnBlock, "phase flag", Clock, Discrete, "birth through first subsequent star formation step"),
#endif
#ifdef GALSF_FB_TURNOFF_COOLING
    C_FIELD(DelayTimeCoolingSNe, "native physical time", Clock, Intensive, "supernova cooling suppression countdown"),
#endif
#ifdef CHIMES_TURB_DIFF_IONS
    /* Ion diffusion carries its latest update here. The catalogue reports the array
     * capacity. Only the active prefix is copied to and from the separate CHIMES state. */
    C_FIELD(ChimesNIons, "particle count per species", Primary, Extensive, "chemistry or ion diffusion update"),
#endif
#if defined(COOLING) && defined(COOL_GRACKLE)
#if (COOL_GRACKLE_CHEMISTRY >= 1)
    C_FIELD(grHI, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grHII, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grHM, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grHeI, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grHeII, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grHeIII, "species mass fraction", Primary, Intensive, "chemistry update"),
#endif
#if (COOL_GRACKLE_CHEMISTRY >= 2)
    C_FIELD(grH2I, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grH2II, "species mass fraction", Primary, Intensive, "chemistry update"),
#endif
#if (COOL_GRACKLE_CHEMISTRY >= 3)
    C_FIELD(grDI, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grDII, "species mass fraction", Primary, Intensive, "chemistry update"),
    C_FIELD(grHDI, "species mass fraction", Primary, Intensive, "chemistry update"),
#endif
#endif
#if defined(COOLING) && defined(SGCHEM_ACTS_ON_GAS)
    C_FIELD(TracAbund, "species per hydrogen nucleus", Primary, Intensive, "chemistry update"),
#endif
#if defined(COOLING) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS)
    C_FIELD(u_anchor, "energy per mass", Primary, Intensive, "thermal anchor"),
#endif
#if defined(COOL_MOLECFRAC_NONEQM) || defined(EXTERNAL_CHEMISTRY_REPORTS_H2)
    C_FIELD(MolecularMassFraction, "mass fraction", Primary, Intensive, "chemistry update"),
#elif defined(OUTPUT_MOLECULAR_FRACTION)
    C_FIELD(MolecularMassFraction, "mass fraction", Rebuildable, Intensive, "last cooling rate evaluation"),
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    C_FIELD(MolecularMassFraction_perNeutralH, "fraction of neutral hydrogen in molecules", Primary, Intensive, "explicit molecular chemistry"),
#endif
#if defined(OUTPUT_COOLRATE_DETAIL) && defined(COOLING)
    C_FIELD(CoolingRate, "erg cm^3 s^-1", Rebuildable, Intensive, "last cooling rate evaluation"),
    C_FIELD(HeatingRate, "erg cm^3 s^-1", Rebuildable, Intensive, "last cooling rate evaluation"),
    C_FIELD(NetHeatingRateQ, "erg cm^3 s^-1", Rebuildable, Intensive, "last cooling rate evaluation"),
    C_FIELD(HydroHeatingRate, "cooling-phase DtInternalEnergy / cgs hydrogen number density", Rebuildable, Intensive, "last cooling rate evaluation"),
    C_FIELD(MetalCoolingRate, "erg cm^3 s^-1", Rebuildable, Intensive, "last cooling rate evaluation"),
    C_FIELD(PElecHeatingRate, "erg cm^3 s^-1", Rebuildable, Intensive, "last cooling rate evaluation"),
#if defined(GALSF_ISMDUSTCHEM_MODEL) && defined(GALSF_ISMDUSTCHEM_HIGHTEMPDUSTCOOLING)
    C_FIELD(DustCoolingRate, "erg cm^3 s^-1", Rebuildable, Intensive, "last cooling rate evaluation"),
#endif
#endif
#if defined(RT_INFRARED) && defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    C_FIELD(InternalEnergy_FromIR_Pending, "energy per mass", Pending, Intensive, "pending IR heating"),
#endif
#ifdef MAGNETIC
    C_FIELD(Face_Area, "native area vector", Rebuildable, Extensive, "density or face evaluation"),
    C_FIELD(B, "native magnetic field times cell volume", Primary, Extensive, "last magnetic update"),
    C_FIELD(BPred, "native magnetic field times cell volume", Predicted, Extensive, "prediction time"),
    C_FIELD(DtB, "native magnetic volume integral per time", Pending, Extensive, "hydro source interval"),
    C_FIELD(BField_prerefinement, "native magnetic field", Pending, Intensive, "before volume remap"),
    C_FIELD(divB, "native magnetic divergence", Rebuildable, Intensive, "last hydro force evaluation"),
#ifdef DIVBCLEANING_DEDNER
    C_FIELD(Phi, "mass-weighted cleaning scalar", Primary, Extensive, "last cleaning kick"),
    C_FIELD(PhiPred, "mass-weighted cleaning scalar", Predicted, Extensive, "prediction time"),
    C_FIELD(DtPhi, "mass-weighted cleaning scalar per time", Pending, Extensive, "hydro source interval"),
    C_FIELD(DtB_PhiCorr, "native magnetic volume integral per time", Rebuildable, Extensive, "raw correction folded into DtB"),
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    C_FIELD(FlagForConstrainedGradients, "constrained-gradient flag", Rebuildable, Discrete, "gradient evaluation"),
#endif
#ifdef MHD_MODIFIED_GRADIENT
    /* Persistent across non-solve steps via mg_face_coefficient_difference() envelope clamping. */
    C_FIELD(MG_cgcoeff, "modified-gradient scalar potential", Primary, Intensive, "last accepted MG solve"),
    C_FIELD(MG_piece_token, "connected-piece gauge token", Primary, Discrete, "last accepted MG solve"),
    C_FIELD(MG_envelope, "maximum accepted face correction flux", Primary, Extensive, "last accepted MG solve"),
#endif
#if defined(SPH_TP12_ARTIFICIAL_RESISTIVITY)
    C_FIELD(Balpha, "dimensionless resistivity parameter", Primary, Intensive, "last resistivity update"),
#endif
#if defined(MHD_NON_IDEAL) && defined(MHD_NON_IDEAL_EVOLVED_FLUX)
    C_FIELD(NonIdealMHDFlux, "non-ideal MHD electric field times c", Primary, Intensive, "last non-ideal MHD update"),
    C_FIELD(NonIdealMHDFluxPred, "non-ideal MHD electric field times c", Predicted, Intensive, "prediction time"),
#endif
#endif
#ifdef COSMIC_RAY_FLUID
    /* Thermal losses and injection can revise the committed spectrum between transport updates. */
    C_FIELD(CosmicRayEnergy, "energy per bin", Primary, Extensive, "last committed CR source or transport update"),
    C_FIELD(CosmicRayEnergyPred, "energy per bin", Predicted, Extensive, "prediction time"),
    C_FIELD(DtCosmicRayEnergy, "energy per bin per time", Pending, Extensive, "transport source interval"),
    C_FIELD(CosmicRayFlux, "volume-integrated CR flux per bin", Primary, Extensive, "last committed CR source or transport update"),
    C_FIELD(CosmicRayFluxPred, "volume-integrated CR flux per bin", Predicted, Extensive, "prediction time"),
    C_FIELD(CosmicRayDiffusionCoeff, "area per time per bin", Rebuildable, Intensive, "transport diffusivity evaluation"),
    C_FIELD(Face_DivVel_ForAdOps, "inverse time", Rebuildable, Intensive, "hydro face divergence"),
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
    C_FIELD(DtCREgyNewInjectionFromShocks, "energy per time", Pending, Extensive, "shock CR injection"),
#elif defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    C_FIELD(CRShock, "shock crossing CR debit window", Primary, Extensive, "shock finder crossing"),
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    C_FIELD(CRShockCoolingPayment, "energy", Pending, Extensive, "cooling shock debit"),
#endif
#endif
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
    C_FIELD(Sink_CR_Energy_Available_For_Injection, "energy", Primary, Extensive, "sink CR reservoir"),
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    C_FIELD(CosmicRayAlfvenEnergy, "forward/backward Alfven wave energy per bin", Primary, Extensive, "last transport update"),
    C_FIELD(CosmicRayAlfvenEnergyPred, "forward/backward Alfven wave energy per bin", Predicted, Extensive, "prediction time"),
    C_FIELD(DtCosmicRayAlfvenEnergy, "forward/backward Alfven wave energy per time", Pending, Extensive, "transport source interval"),
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM
    C_FIELD(CosmicRay_Number_in_Bin, "CR particle number per bin", Primary, Extensive, "last committed CR source or transport update"),
    C_FIELD(DtCosmicRay_Number_in_Bin, "CR particle number per time per bin", Pending, Extensive, "transport source interval"),
    C_FIELD(Flux_Number_to_Energy_Correction_Factor, "dimensionless", Rebuildable, Intensive, "spectral bin slope"),
#endif
#if defined(TRANSPORT_SUBCYCLE) && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
    C_FIELD(DtCosmicRayEnergy_StreamingLoss, "energy per time per bin", Pending, Extensive, "hydro streaming loss"),
#endif
#endif
#ifdef RADTRANSFER
    C_FIELD(ET, "dimensionless", Rebuildable, Intensive, "radiation closure evaluation"),
    C_FIELD(Rad_Je, "radiation energy per bin per time", Pending, Extensive, "radiation source interval"),
    C_FIELD(Rad_Kappa, "area per mass", Rebuildable, Intensive, "opacity evaluation"),
#ifdef RT_FLUXLIMITER
    C_FIELD(Rad_Flux_Limiter, "dimensionless", Rebuildable, Intensive, "radiation closure evaluation"),
#endif
#ifdef RT_INFRARED
    C_FIELD(Radiation_Temperature, "kelvin", Primary, Intensive, "last radiation update"),
    C_FIELD(Dt_Rad_E_gamma_T_weighted_IR, "IR energy per kelvin per time", Pending, Extensive, "transport source interval"),
#endif
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_ENERGY)
    C_FIELD(Rad_E_gamma, "radiation energy per bin", Primary, Extensive, "last radiation update"),
    C_FIELD(Rad_E_gamma_Pred, "radiation energy per bin", Predicted, Extensive, "prediction time"),
    C_FIELD(Dt_Rad_E_gamma, "radiation energy per bin per time", Pending, Extensive, "transport source interval"),
#elif defined(RADTRANSFER) || defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    C_FIELD(Rad_E_gamma, "radiation energy per bin", Rebuildable, Extensive, "radiation estimate"),
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_FLUX)
    C_FIELD(Rad_Flux, "volume-integrated radiation flux per bin", Primary, Extensive, "last radiation update"),
#elif (defined(RADTRANSFER) && defined(CBE_INTEGRATOR_RADIATION)) || (defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX) && !defined(RT_EVOLVE_FLUX))
    C_FIELD(Rad_Flux, "volume-integrated radiation flux per bin", Rebuildable, Extensive, "radiation estimate"),
#endif
#if defined(RADTRANSFER) && (defined(RT_EVOLVE_FLUX) || defined(CBE_INTEGRATOR_RADIATION))
    C_FIELD(Rad_Flux_Pred, "volume-integrated radiation flux per bin", Predicted, Extensive, "prediction time"),
#ifndef RT_COMPGRAD_EDDINGTON_TENSOR
    C_FIELD(Dt_Rad_Flux, "volume-integrated radiation flux per bin per time", Pending, Extensive, "transport source interval"),
#endif
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_INTENSITIES)
    C_FIELD(Rad_Intensity, "radiation energy per bin per solid angle", Primary, Extensive, "last radiation update"),
    C_FIELD(Rad_Intensity_Pred, "radiation energy per bin per solid angle", Predicted, Extensive, "prediction time"),
    C_FIELD(Dt_Rad_Intensity, "radiation energy per bin per solid angle per time", Pending, Extensive, "transport source interval"),
#endif
#ifdef TRANSPORT_SUBCYCLE
    C_FIELD(Transport_Dt_Subcycle, "time", Clock, Intensive, "transport schedule"),
#if defined(RT_RAD_PRESSURE_FORCES) && defined(RT_EVOLVE_ENERGY)
    C_FIELD(Dt_Rad_E_gamma_Work, "radiation energy per bin per time", Pending, Extensive, "transport work interval"),
#endif
#ifdef TRANSPORT_SUBCYCLE_COOLING
    C_FIELD(Dt_Transport_Subcycle_Saved, "energy per mass per time", Pending, Intensive, "saved thermal rate across transport substeps"),
#endif
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    C_FIELD(Rad_Flux_UV, "code incident or shielded Habing flux", Rebuildable, Intensive, "tree and shielding updates"),
    C_FIELD(Rad_Flux_EUV, "code incident or shielded Habing flux", Rebuildable, Intensive, "tree and shielding updates"),
#endif
#ifdef SINK_COMPTON_HEATING
    C_FIELD(Rad_Flux_AGN, "code incident energy flux", Rebuildable, Intensive, "last gravity tree evaluation"),
#endif
    C_FIELD(recent_refinement_flag, "refinement status", Pending, Discrete, "awaiting density finalization"),
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    C_FIELD(CoolingIsOperatorSplitThisTimestep, "cooling integration mode", Primary, Discrete, "persistent mode used by kicks and cooling"),
#endif
#if defined(RADTRANSFER) && defined(RT_INFRARED)
    C_FIELD(Dust_Temperature, "kelvin", Primary, Intensive, "last accepted dust equilibrium"),
#ifdef COOLING
    C_FIELD(Radiation_Temperature_CoolingWeighted, "kelvin", Rebuildable, Intensive, "computed and consumed in cooling call"),
#endif
#elif defined(COOLING) && defined(SGCHEM_ACTS_ON_GAS)
    C_FIELD(Dust_Temperature, "kelvin", Primary, Intensive, "last chemistry dust equilibrium"),
#elif defined(GALSF_ISMDUSTCHEM_MODEL) && !defined(RADTRANSFER) && !defined(RT_INFRARED) && defined(OUTPUT_DUST_TEMPERATURE) && (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
    C_FIELD(Dust_Temperature, "kelvin", Rebuildable, Intensive, "diagnostic dust equilibrium evaluation"),
#elif defined(COOLING) && defined(OUTPUT_DUST_TEMPERATURE) && (GALSF_FB_FIRE_STELLAREVOLUTION > 2) && !(defined(RADTRANSFER) && defined(RT_INFRARED)) && !defined(SGCHEM_ACTS_ON_GAS) && !(defined(GALSF_ISMDUSTCHEM_MODEL) && !defined(RADTRANSFER) && !defined(RT_INFRARED))
    C_FIELD(Dust_Temperature, "kelvin", Rebuildable, Intensive, "diagnostic dust equilibrium evaluation"),
#endif
#if defined(RADTRANSFER) && (defined(COOLING) || defined(RT_INFRARED))
    C_FIELD(Lambda_RadiativeCooling_toRHDBins, "erg cm^3 per second by radiation bin", Rebuildable, Intensive, "computed and consumed in cooling call"),
#endif
};

#undef C_FIELD
#undef P_FIELD
#undef STATE_FIELD
#undef STATE_FIELD_TYPE

static_assert(std::is_trivially_copyable_v<particle_data>);
static_assert(std::is_trivially_copyable_v<gas_cell_data>);
static_assert(std::is_standard_layout_v<particle_data>);
static_assert(std::is_standard_layout_v<gas_cell_data>);

constexpr size_t field_count = sizeof(catalogue) / sizeof(catalogue[0]);
constexpr size_t wakeup_offset = offsetof(particle_data, wakeup);
constexpr size_t timebin_offset = offsetof(particle_data, TimeBin);

constexpr bool valid_catalogue()
{
    for(size_t i = 0; i < field_count; ++i) {
        const Field &a = catalogue[i];
        const size_t end = a.offset + a.element_bytes * a.elements;
        if(end > (a.storage == Storage::Particle ? sizeof(particle_data) : sizeof(gas_cell_data))) {
            return false;
        }
        for(size_t j = 0; j < i; ++j) {
            const Field &b = catalogue[j];
            if(a.storage == b.storage && a.offset < b.offset + b.element_bytes * b.elements &&
               b.offset < end) {return false;}
        }
    }
    return true;
}

static_assert(valid_catalogue(), "The state catalogue must describe each native byte range once.");

constexpr bool str_eq_cx(const char *a, const char *b)
{
    while(*a && *b && *a == *b) {++a; ++b;}
    return (*a == '\0' && *b == '\0');
}

constexpr int find_field_cx(const char *name, Storage storage)
{
    for(size_t i = 0; i < field_count; ++i) {
        if(catalogue[i].storage == storage && str_eq_cx(catalogue[i].name, name)) {return (int)i;}
    }
    return -1;
}

/* Single SSOT mapping from conserved Primary fields to their drift-predicted partners. */
constexpr auto predicted_partner_table = [] {
    std::array<int, field_count> out{};
    for(size_t i = 0; i < field_count; ++i) {out[i] = -1;}
    struct PairSpec { Storage primary_storage; const char *primary; Storage pred_storage; const char *pred; };
    constexpr PairSpec specs[] = {
        {Storage::Particle, "Vel",                     Storage::Cell,     "VelPred"},
        {Storage::Cell,     "InternalEnergy",          Storage::Cell,     "InternalEnergyPred"},
        {Storage::Cell,     "Volume_ExplicitInt",      Storage::Cell,     "Volume_Pred"},
        {Storage::Cell,     "B",                       Storage::Cell,     "BPred"},
        {Storage::Cell,     "Phi",                     Storage::Cell,     "PhiPred"},
        {Storage::Cell,     "NonIdealMHDFlux",         Storage::Cell,     "NonIdealMHDFluxPred"},
        {Storage::Cell,     "CosmicRayEnergy",         Storage::Cell,     "CosmicRayEnergyPred"},
        {Storage::Cell,     "CosmicRayFlux",           Storage::Cell,     "CosmicRayFluxPred"},
        {Storage::Cell,     "CosmicRayAlfvenEnergy",   Storage::Cell,     "CosmicRayAlfvenEnergyPred"},
        {Storage::Cell,     "Rad_E_gamma",             Storage::Cell,     "Rad_E_gamma_Pred"},
        {Storage::Cell,     "Rad_Flux",                Storage::Cell,     "Rad_Flux_Pred"},
        {Storage::Cell,     "Rad_Intensity",           Storage::Cell,     "Rad_Intensity_Pred"},
        {Storage::Cell,     "Elastic_Stress_Tensor",   Storage::Cell,     "Elastic_Stress_Tensor_Pred"},
        {Storage::Cell,     "StrengthFraction",        Storage::Cell,     "StrengthFractionPred"},
        {Storage::Cell,     "CBE_Rad_moments",         Storage::Cell,     "CBE_Rad_moments_pred"},
        {Storage::Cell,     "CBE_Rad_IR_S",            Storage::Cell,     "CBE_Rad_IR_S_pred"},
        {Storage::Particle, "CBE_Rad_moments",         Storage::Particle, "CBE_Rad_moments_pred"},
        {Storage::Particle, "CBE_Rad_IR_S",            Storage::Particle, "CBE_Rad_IR_S_pred"},
    };
    for(const auto &s : specs) {
        const int pi = find_field_cx(s.primary, s.primary_storage);
        const int qi = find_field_cx(s.pred, s.pred_storage);
        if(pi >= 0 && qi >= 0) {out[(size_t)pi] = qi;}
    }
    return out;
}();

constexpr bool valid_predicted_partners()
{
    for(size_t i = 0; i < field_count; ++i) {
        const int q = predicted_partner_table[i];
        if(q < 0) {continue;}
        if((size_t)q >= field_count) {return false;}
        if(catalogue[(size_t)q].role != Role::Predicted) {return false;}
        if(catalogue[i].elements != catalogue[(size_t)q].elements) {return false;}
    }
    return true;
}
static_assert(valid_predicted_partners(), "Every predicted_partner entry must point to a matching Role::Predicted field.");

// Declaration/catalogue metadata derived once from the same publication SSOT as
// FullPhysics; selected foreground validation is O(number of requested fields).
constexpr auto selected_particle_writable = [] {
    std::array<bool, field_count> result{};
    for(size_t i = 0; i < field_count; ++i) {
        const Field &field = catalogue[i];
        if(field.storage != Storage::Particle || field.role == Role::Identity) {continue;}
        bool writable = true;
        const size_t end = field.offset + field.element_bytes * field.elements;
        for(const auto &range : particle_exclusions) {
            if(field.offset < range.end && range.begin < end) {writable = false; break;}
        }
        result[i] = writable;
    }
    return result;
}();

uint64_t layout_identity()
{
    static const uint64_t id = [] {
        const size_t sizes[] = {
            sizeof(particle_data), sizeof(gas_cell_data), wakeup_offset,
            particle_exclusions.size(), cell_exclusions.size()};
        uint64_t h = ml_fnv1a64_bytes(sizes, sizeof(sizes));
        /* Preserve the original begin/end byte sequence for saved layouts.
         * Work-counter names are query metadata and their addresses vary by rank. */
        const auto hash_exclusions = [&h](const auto &ranges) {
            for(const auto &range : ranges) {
                const size_t bounds[] = {range.begin, range.end};
                h = ml_fnv1a64_bytes(bounds, sizeof(bounds), h);
            }
        };
        hash_exclusions(particle_exclusions);
        hash_exclusions(cell_exclusions);
        for(const Field &field : catalogue) {
            h = ml_fnv1a64_bytes(field.name, std::strlen(field.name) + 1, h);
            const size_t extent[] = {
                static_cast<size_t>(field.storage), field.offset, field.element_bytes, field.elements,
                static_cast<size_t>(field.shape.scalar), static_cast<size_t>(field.shape.element),
                field.shape.scalar_bytes, field.shape.components, field.shape.rank};
            h = ml_fnv1a64_bytes(extent, sizeof(extent), h);
            if(field.shape.rank) {
                h = ml_fnv1a64_bytes(field.shape.extents, field.shape.rank * sizeof(size_t), h);
            }
        }
        return h ? h : 1;
    }();
    return id;
}

template<class T>
T read_field(const std::byte *row, size_t offset)
{
    T value{};
    std::memcpy(&value, row + offset, sizeof(value));
    return value;
}

MlParticleKey live_key(const particle_data &p)
{
    return {uint64_t(p.ID), uint64_t(p.ID_child_number), uint64_t(p.ID_generation)};
}

MlParticleKey captured_key(const std::byte *row)
{
    return {
        uint64_t(read_field<decltype(particle_data::ID)>(row, offsetof(particle_data, ID))),
        uint64_t(read_field<decltype(particle_data::ID_child_number)>(
            row, offsetof(particle_data, ID_child_number))),
        uint64_t(read_field<decltype(particle_data::ID_generation)>(
            row, offsetof(particle_data, ID_generation)))};
}

bool unique_member_keys(const Members &members, size_t *entries)
{
    size_t *order = entries;
    size_t *next = entries + members.count;
    for(size_t i = 0; i < members.count; ++i) {order[i] = i;}

    constexpr uint64_t MlParticleKey::*parts[] = {
        &MlParticleKey::id_gen, &MlParticleKey::id_child, &MlParticleKey::id
    };
    for(auto part : parts) {
        for(unsigned int shift = 0; shift < 64; shift += 8) {
            const auto digit = [&](size_t index) {
                return (members.keys[index].*part >> shift) & 0xffU;
            };
            size_t offsets[256]{};
            for(size_t i = 0; i < members.count; ++i) {++offsets[digit(order[i])];}
            if(offsets[digit(order[0])] == members.count) {continue;}

            size_t total = 0;
            for(size_t &offset : offsets) {
                const size_t previous = total;
                total += offset;
                offset = previous;
            }
            for(size_t i = 0; i < members.count; ++i) {
                const size_t index = order[i];
                next[offsets[digit(index)]++] = index;
            }
            std::swap(order, next);
        }
    }
    for(size_t i = 1; i < members.count; ++i) {
        if(members.keys[order[i - 1]] == members.keys[order[i]]) {return false;}
    }
    return true;
}

bool validate_members(const OwnedArrays &arrays, const Members &members,
                      const ValidationWorkspace &workspace, size_t &num_gas)
{
    num_gas = 0;
    if(members.ownership && (members.ownership->count() != members.count ||
       !members.ownership->matches_storage(arrays.particles, sizeof(particle_data), arrays.num_owned,
                                          arrays.cells, sizeof(gas_cell_data), arrays.cell_slots))) {
        return false;
    }
    if(members.count == 0) {return true;}
    ByteCounts bytes;
    if(!required_bytes(members.count, 0, bytes) || !arrays.particles || !members.keys ||
       !members.rows || (!members.ownership &&
       (!workspace.entries || workspace.capacity < bytes.validation_entries))) {
        return false;
    }
    const size_t slots = bytes.validation_entries;
    if(!members.ownership) {std::fill_n(workspace.entries, slots, size_t{0});}
    bool hash_clustered = false;
    for(size_t k = 0; k < members.count; ++k) {
        const int row = members.rows[k];
        if(row < 0 || size_t(row) >= arrays.num_owned) {return false;}
        if(members.ownership && members.ownership->row(k) != size_t(row)) {return false;}
        const particle_data &particle = arrays.particles[row];
        const MlParticleKey &key = members.keys[k];
        if(live_key(particle) != key) {return false;}
        if(particle.Type == 0) {
            if(!arrays.cells || size_t(row) >= arrays.cell_slots) {return false;}
            ++num_gas;
        }
        if(members.ownership || hash_clustered) {continue;}
        size_t slot = ml_deploy_hash_particle_key(key) % slots;
        bool inserted = false;
        for(int probe = 0; probe < ML_DEPLOY_MAX_PROBE; ++probe) {
            size_t &entry = workspace.entries[slot];
            if(entry == 0) {
                entry = k + 1;
                inserted = true;
                break;
            }
            if(members.keys[entry - 1] == key) {return false;}
            if(++slot == slots) {slot = 0;}
        }
        hash_clustered = !inserted;
    }
    return !hash_clustered || unique_member_keys(members, workspace.entries);
}

bool valid_snapshot(const Snapshot &snapshot)
{
    ByteCounts bytes;
    return snapshot.layout == layout_identity() &&
           required_bytes(snapshot.count, snapshot.gas_count, bytes) &&
           snapshot.bytes.particles == bytes.particles && snapshot.bytes.cells == bytes.cells &&
           snapshot.bytes.validation_entries == bytes.validation_entries &&
           (bytes.particles == 0 || snapshot.particles) && (bytes.cells == 0 || snapshot.cells) &&
           (!snapshot.owner_bound || !snapshot.count || snapshot.owner_tokens);
}

} // namespace

const Field *fields(size_t &count)
{
    count = field_count;
    return catalogue;
}

const Field *find_field(const char *name, Storage storage)
{
    if(!name) {return nullptr;}
    for(size_t i = 0; i < field_count; ++i) {
        if(catalogue[i].storage == storage && std::strcmp(catalogue[i].name, name) == 0) {
            return &catalogue[i];
        }
    }
    return nullptr;
}

int predicted_partner(size_t field_index)
{
    if(field_index >= field_count) {return -1;}
    return predicted_partner_table[field_index];
}

bool is_native_work_counter(const char *name, Storage storage)
{
    if(!name) {return false;}
    const auto contains = [name](const auto &ranges) {
        for(const auto &range : ranges) {
            if(range.work_counter_name && std::strcmp(range.work_counter_name, name) == 0) {return true;}
        }
        return false;
    };
    if(storage == Storage::Particle) {return contains(particle_exclusions);}
    if(storage == Storage::Cell) {return contains(cell_exclusions);}
    return false;
}

const RestoreSpan *full_restore_spans(Storage storage, size_t &count)
{
    if(storage == Storage::Particle) {
        count = particle_restore_plan.count;
        return particle_restore_plan.spans.data();
    }
    if(storage == Storage::Cell) {
        count = cell_restore_plan.count;
        return cell_restore_plan.spans.data();
    }
    count = 0;
    return nullptr;
}

const StellarAttachmentField *stellar_attachment_fields(size_t &count, size_t &packed_bytes)
{
#ifdef GALSF_RESOLVEDISM_RECORDS
    count = stellar_fields.size();
    packed_bytes = stellar_packed_bytes;
    return stellar_fields.data();
#else
    count = 0;
    packed_bytes = 0;
    return nullptr;
#endif
}

uint64_t state_catalogue_schema_identity()
{
    static const uint64_t id = [] {
        uint64_t hash = layout_identity();
        for(const Field &field : catalogue) {
            const uint8_t attributes[] = {static_cast<uint8_t>(field.role), static_cast<uint8_t>(field.scaling)};
            hash = ml_fnv1a64_bytes(attributes, sizeof(attributes), hash);
            hash = ml_fnv1a64_bytes(field.native_units, std::strlen(field.native_units) + 1, hash);
            hash = ml_fnv1a64_bytes(field.time_center, std::strlen(field.time_center) + 1, hash);
        }
        return hash ? hash : 1;
    }();
    return id;
}

uint64_t stellar_attachment_schema_identity()
{
#ifdef GALSF_RESOLVEDISM_RECORDS
    static const uint64_t identity = [] {
        const size_t header[] = {stellar_fields.size(), stellar_packed_bytes};
        uint64_t hash = ml_fnv1a64_bytes(header, sizeof(header));
        for(const auto &field : stellar_fields) {
            hash = ml_fnv1a64_bytes(field.name, std::strlen(field.name) + 1, hash);
            hash = ml_fnv1a64_bytes(field.native_meaning, std::strlen(field.native_meaning) + 1, hash);
            const auto &shape = field.shape;
            const size_t layout[] = {
                field.packed_offset, field.bytes, static_cast<size_t>(shape.scalar),
                static_cast<size_t>(shape.element), shape.scalar_bytes, shape.components, shape.rank};
            hash = ml_fnv1a64_bytes(layout, sizeof(layout), hash);
            if(shape.rank) {hash = ml_fnv1a64_bytes(shape.extents, shape.rank * sizeof(size_t), hash);}
        }
        return hash ? hash : 1;
    }();
    return identity;
#else
    return 0;
#endif
}

uint64_t chimes_abundance_schema_identity(const globalVariables *configuration)
{
#ifdef CHIMES
    if(!configuration) {return 0;}
    const auto &species = configuration->speciesIndices;
    constexpr size_t canonical_count = std::extent_v<decltype(configuration->speciesIndices)>;
    const int active = configuration->totalNumberOfSpecies;
    if(active <= 0 || static_cast<size_t>(active) > canonical_count) {return 0;}
    std::array<bool, canonical_count> occupied{};
    int count = 0;
    for(const int index : species) {
        if(index == -1) {continue;}
        if(index < 0 || index >= active || occupied[index]) {return 0;}
        occupied[index] = true;
        ++count;
    }
    if(count != active) {return 0;}
    const size_t layout[] = {canonical_count, static_cast<size_t>(active), sizeof(ChimesFloat)};
    const uint64_t schema = ml_fnv1a64_bytes(layout, sizeof(layout));
    const uint64_t identity = ml_fnv1a64_bytes(species, sizeof(species), schema);
    return identity ? identity : 1;
#else
    (void)configuration;
    return 0;
#endif
}

bool bind_stellar_attachment_columns(const single_star_records &records, StellarAttachmentColumn *columns,
                                     size_t column_capacity, StellarAttachmentView &view)
{
    view = {};
#ifdef GALSF_RESOLVEDISM_RECORDS
    if(records.capacity < 0 || records.n_used < 0 || records.n_used > records.capacity) {return false;}
    if(records.capacity == 0) {return true;}
    if(!columns || column_capacity < stellar_fields.size() || !records.used) {return false;}
#define CHECK_STELLAR_COLUMN(type, member, comment) if(!records.member) {return false;}
    GALSF_RESOLVEDISM_RECORD_FIELDS(CHECK_STELLAR_COLUMN)
#undef CHECK_STELLAR_COLUMN
    size_t field = 0;
#define BIND_STELLAR_COLUMN(type, member, comment)                                             \
    columns[field] = {records.member, stellar_fields[field].packed_offset, sizeof(type)};      \
    ++field;
    GALSF_RESOLVEDISM_RECORD_FIELDS(BIND_STELLAR_COLUMN)
#undef BIND_STELLAR_COLUMN
    view = {records.used, static_cast<size_t>(records.capacity)};
    return true;
#else
    (void)records;
    (void)columns;
    (void)column_capacity;
    return true;
#endif
}

bool required_bytes(size_t num_members, size_t num_gas, ByteCounts &bytes)
{
    bytes = {};
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    if(num_gas > num_members || num_members > limit / sizeof(particle_data) ||
       num_gas > limit / sizeof(gas_cell_data) || num_members > limit / (2 * sizeof(size_t))) {
        return false;
    }
    bytes = {num_members * sizeof(particle_data), num_gas * sizeof(gas_cell_data), 2 * num_members};
    return true;
}

bool capture(const OwnedArrays &arrays, const Members &members,
             const CaptureBuffers &buffers, const ValidationWorkspace &workspace, Snapshot &snapshot)
{
    snapshot = {};
    size_t num_gas = 0;
    ByteCounts bytes;
    if(!validate_members(arrays, members, workspace, num_gas) ||
       !required_bytes(members.count, num_gas, bytes) ||
       bytes.particles > buffers.particle_capacity || bytes.cells > buffers.cell_capacity ||
       (bytes.particles && !buffers.particles) || (bytes.cells && !buffers.cells) ||
       (members.ownership && members.count && (!buffers.owner_tokens || buffers.owner_capacity < members.count))) {
        return false;
    }

    auto *particle_bytes = static_cast<std::byte *>(buffers.particles);
    auto *cell_bytes = static_cast<std::byte *>(buffers.cells);
    for(size_t k = 0; k < members.count; ++k) {
        const int row = members.rows[k];
        const particle_data &p = arrays.particles[row];
        if(members.ownership) {buffers.owner_tokens[k] = members.ownership->token(k);}
        std::memcpy(particle_bytes, &p, sizeof(p));
        particle_bytes += sizeof(p);
        if(p.Type == 0) {
            std::memcpy(cell_bytes, arrays.cells + row, sizeof(gas_cell_data));
            cell_bytes += sizeof(gas_cell_data);
        }
    }
    snapshot = {buffers.particles, buffers.cells, bytes, members.count, num_gas, layout_identity()};
    snapshot.owner_bound = members.ownership != nullptr;
    snapshot.owner_tokens = snapshot.owner_bound ? buffers.owner_tokens : nullptr;
    return true;
}

bool hash_field(const Snapshot &snapshot, size_t index, size_t row, uint64_t &hash)
{
    if(!valid_snapshot(snapshot) || index >= field_count) {return false;}
    const Field &field = catalogue[index];
    const bool gas = field.storage == Storage::Cell;
    if(row >= (gas ? snapshot.gas_count : snapshot.count)) {return false;}
    const size_t stride = gas ? sizeof(gas_cell_data) : sizeof(particle_data);
    const auto *bytes = static_cast<const std::byte *>(gas ? snapshot.cells : snapshot.particles);
    hash = ml_fnv1a64_bytes(bytes + row * stride + field.offset, field.element_bytes * field.elements);
    return true;
}

bool captured_wakeup(const Snapshot &snapshot, size_t member, int &wakeup)
{
    if(!valid_snapshot(snapshot) || member >= snapshot.count) {return false;}
    const auto *row = static_cast<const std::byte *>(snapshot.particles) + member * sizeof(particle_data);
    wakeup = read_field<decltype(particle_data::wakeup)>(row, wakeup_offset);
    return true;
}

bool captured_timebin(const Snapshot &snapshot, size_t member, int &timebin)
{
    if(!valid_snapshot(snapshot) || member >= snapshot.count) {return false;}
    const auto *row = static_cast<const std::byte *>(snapshot.particles) + member * sizeof(particle_data);
    timebin = read_field<decltype(particle_data::TimeBin)>(row, timebin_offset);
    return true;
}

SelectionStatus PreparedRestore::reserve_selection(size_t selected_capacity)
{
    if(ready_) {return SelectionStatus::Busy;}
    // A valid selection cannot contain more than the actual compiled catalogue.
    // Reject an impossible request before value-initializing arbitrary memory.
    if(selected_capacity > field_count) {return SelectionStatus::Invalid;}
    const uint64_t schema = layout_identity();
    if(selection_epoch_ != std::numeric_limits<uint64_t>::max() &&
       selection_schema_ == schema && fields_.size() >= selected_capacity &&
       (selected_capacity == 0 || seen_fields_.size() == field_count)) {
        return SelectionStatus::Ready;
    }
    if(selected_capacity > std::numeric_limits<size_t>::max() / sizeof(size_t) ||
       field_count > std::numeric_limits<size_t>::max() / sizeof(uint64_t)) {
        return SelectionStatus::NeedsPreparation;
    }
    try {
        std::vector<size_t> indices(selected_capacity);
        std::vector<uint64_t> seen(selected_capacity ? field_count : 0, 0);
        fields_.swap(indices);
        seen_fields_.swap(seen);
    } catch(const std::bad_alloc &) {return SelectionStatus::NeedsPreparation;}
      catch(const std::length_error &) {return SelectionStatus::NeedsPreparation;}
    selection_schema_ = schema;
    selection_epoch_ = 0;
    return SelectionStatus::Ready;
}

bool PreparedRestore::prepare_selection(const RestoreFields &selection, size_t num_gas)
{
    selection_status_ = SelectionStatus::Invalid;
    if(selection.cells != CellRestore::Preserve && selection.cells != CellRestore::Physics) {return false;}
    if(selection.particle_mode == ParticleRestore::FullPhysics) {
        if(selection.particle_count || (num_gas && selection.cells != CellRestore::Physics)) {return false;}
        selection_status_ = SelectionStatus::Ready;
        return true;
    }
    if(selection.particle_mode != ParticleRestore::SelectedFields ||
       (selection.particle_count && !selection.particle_indices) ||
       selection.particle_count > field_count) {return false;}
    if(selection.particle_count && (selection_schema_ != layout_identity() ||
       fields_.size() < selection.particle_count || seen_fields_.size() != field_count)) {
        selection_status_ = SelectionStatus::NeedsPreparation;
        return false;
    }
    if(selection.particle_count && selection_epoch_ == std::numeric_limits<uint64_t>::max()) {
        selection_status_ = SelectionStatus::Exhausted;
        return false;
    }
    if(selection.particle_count) {++selection_epoch_;}
    bool restores_mass = false;
    for(size_t k = 0; k < selection.particle_count; ++k) {
        const size_t index = selection.particle_indices[k];
        if(index >= field_count || seen_fields_[index] == selection_epoch_) {return false;}
        const Field &field = catalogue[index];
        if(!selected_particle_writable[index]) {return false;}
        restores_mass |= field.offset == offsetof(particle_data, Mass);
        seen_fields_[index] = selection_epoch_;
        fields_[k] = index;
    }
    if(num_gas && restores_mass != (selection.cells == CellRestore::Physics)) {return false;}
    field_count_ = selection.particle_count;
    selection_status_ = SelectionStatus::Ready;
    return true;
}

bool prepare_restore(const OwnedArrays &arrays, const Members &members, const Snapshot &snapshot,
                     const RestoreFields &fields,
                     const ValidationWorkspace &workspace, PreparedRestore &prepared)
{
    prepared.clear();
    size_t num_gas = 0;
    if(!valid_snapshot(snapshot) || members.count != snapshot.count ||
       snapshot.owner_bound != (members.ownership != nullptr) ||
       !prepared.prepare_selection(fields, snapshot.gas_count) ||
       !validate_members(arrays, members, workspace, num_gas) ||
       num_gas != snapshot.gas_count) {
        return false;
    }

    const bool restore_cells = fields.cells == CellRestore::Physics;
    size_t required_cell_slots = 0;
    const auto *cursor = static_cast<const std::byte *>(snapshot.particles);
    for(size_t k = 0; k < members.count; ++k) {
        if(snapshot.owner_bound && snapshot.owner_tokens[k] != members.ownership->token(k)) {return false;}
        const particle_data &live_p = arrays.particles[members.rows[k]];
        const auto type = read_field<decltype(particle_data::Type)>(
            cursor, offsetof(particle_data, Type));
        if(type != live_p.Type || captured_key(cursor) != members.keys[k]) {
            return false;
        }
        const auto cap_mass = read_field<decltype(particle_data::Mass)>(
            cursor, offsetof(particle_data, Mass));
        /* Defense-in-depth: reject rows retired to zero/non-positive mass after capture. */
        if(cap_mass > 0 && live_p.Mass <= 0) {
            return false;
        }
        if(restore_cells && type == 0) {
            required_cell_slots = std::max(required_cell_slots, size_t(members.rows[k]) + 1);
        }
        cursor += sizeof(particle_data);
    }
    prepared.arrays_ = arrays;
    prepared.rows_ = members.rows;
    prepared.ownership_ = members.ownership;
    prepared.ownership_stamp_ = members.ownership ? members.ownership->stamp() : 0;
    prepared.required_cell_slots_ = required_cell_slots;
    prepared.snapshot_ = snapshot;
    prepared.particle_mode_ = fields.particle_mode;
    prepared.restore_cells_ = restore_cells;
    prepared.ready_ = true;
    return true;
}

void PreparedRestore::clear()
{
    ready_ = false;
    selection_status_ = SelectionStatus::Ready;
    arrays_ = {};
    rows_ = nullptr;
    ownership_ = nullptr;
    ownership_stamp_ = 0;
    required_cell_slots_ = 0;
    snapshot_ = {};
    field_count_ = 0;
    particle_mode_ = ParticleRestore::FullPhysics;
    restore_cells_ = false;
}

bool PreparedRestore::apply()
{
    if(!ready_) {return false;}
    if(ownership_ && (ownership_->stamp() != ownership_stamp_ ||
       !ownership_->valid_for_cell_slots(required_cell_slots_))) {
        clear();
        return false;
    }
    const auto *particle_bytes = static_cast<const std::byte *>(snapshot_.particles);
    const auto *cell_bytes = static_cast<const std::byte *>(snapshot_.cells);
    for(size_t k = 0; k < snapshot_.count; ++k) {
        const size_t row = ownership_ ? ownership_->row(k) : size_t(rows_[k]);
        auto &particle = arrays_.particles[row];
        auto *target = reinterpret_cast<std::byte *>(&particle);
        if(particle_mode_ == ParticleRestore::FullPhysics) {
            copy_restore_spans(target, particle_bytes, particle_restore_plan);
        } else {
            for(size_t f = 0; f < field_count_; ++f) {
                const Field &field = catalogue[fields_[f]];
                std::memcpy(target + field.offset, particle_bytes + field.offset,
                            field.element_bytes * field.elements);
            }
        }
        if(restore_cells_ && read_field<decltype(particle_data::Type)>(
                                  particle_bytes, offsetof(particle_data, Type)) == 0) {
            copy_restore_spans(reinterpret_cast<std::byte *>(&arrays_.cells[row]),
                               cell_bytes, cell_restore_plan);
            cell_bytes += sizeof(gas_cell_data);
        }
        particle_bytes += sizeof(particle_data);
    }
    clear();
    return true;
}

namespace {
using RegionExec = Kokkos::DefaultExecutionSpace;
using RegionMemory = RegionExec::memory_space;
template<class T> using RegionBuffer = Kokkos::View<T *, RegionMemory>;
using RegionStatus = Kokkos::View<DeviceRegionStatus, RegionMemory>;
using PinnedRegionStatus = Kokkos::View<DeviceRegionStatus, GIZMO_KOKKOS_PINNED_HOST_SPACE>;

constexpr uint64_t layout_word(uint64_t hash, uint64_t value)
{
    for(unsigned i = 0; i < 8; ++i) {hash = (hash ^ ((value >> (8 * i)) & 255)) * UINT64_C(1099511628211);}
    return hash;
}
constexpr uint64_t region_layout_fingerprint()
{
    uint64_t hash = UINT64_C(1469598103934665603);
    const size_t core[] = {sizeof(particle_data), alignof(particle_data), sizeof(gas_cell_data),
        alignof(gas_cell_data), offsetof(particle_data, Type), offsetof(particle_data, ID),
        offsetof(particle_data, ID_child_number), offsetof(particle_data, ID_generation),
        offsetof(particle_data, Mass), offsetof(particle_data, TimeBin), wakeup_offset,
        offsetof(gas_cell_data, Mass)};
    for(size_t value : core) {hash = layout_word(hash, value);}
    for(const auto &range : particle_exclusions) {hash = layout_word(layout_word(hash, range.begin), range.end);}
    for(const auto &range : cell_exclusions) {hash = layout_word(layout_word(hash, range.begin), range.end);}
    for(const auto &field : catalogue) {
        const size_t values[] = {size_t(field.storage), field.offset, field.element_bytes, field.elements,
            size_t(field.shape.scalar), size_t(field.shape.element), field.shape.scalar_bytes,
            field.shape.components, field.shape.rank};
        for(size_t value : values) {hash = layout_word(hash, value);}
        for(size_t axis = 0; axis < field.shape.rank; ++axis) {hash = layout_word(hash, field.shape.extents[axis]);}
    }
    return hash ? hash : 1;
}
struct RegionMetadata {
    std::vector<DeviceField> fields;
    std::vector<size_t> extents;
    RegionMetadata()
    {
        fields.reserve(field_count);
        for(const Field &field : catalogue) {
            fields.push_back({field.offset, field.element_bytes * field.elements, field.shape.scalar_bytes,
                field.shape.components, field.shape.rank, extents.size(), field.storage,
                field.shape.scalar, field.shape.element});
            for(size_t axis = 0; axis < field.shape.rank; ++axis) {extents.push_back(field.shape.extents[axis]);}
        }
    }
};
const RegionExec *region_execution(DeviceExecutionRef reference)
{
    if(!reference.instance || reference.type != &device_execution_type<RegionExec>) {return nullptr;}
    return static_cast<const RegionExec *>(reference.instance);
}
size_t region_hash_capacity(size_t count)
{
    if(count > size_t(-1) / 2) {return 0;}
    size_t capacity = 2;
    while(capacity < 2 * count) {if(capacity > size_t(-1) / 2) {return 0;} capacity *= 2;}
    return capacity;
}
struct RegionTag {
    NativeIdentityKind kind = NativeIdentityKind::Hash;
    uint32_t abi = 0;
    uint64_t store_incarnation = 0;
};
bool native_region_tag(const NativeIdentitySource &source, RegionTag &tag)
{
    // Validate raw Hash ABI/incarnation before deriving its canonical domain.
    if(!native_identity_domain_valid(source)) {return false;}
    tag = {source.kind, source.abi, source.store_incarnation};
    return true;
}
bool same_region_tag(const RegionTag &a, const RegionTag &b)
{return a.kind == b.kind && a.abi == b.abi && a.store_incarnation == b.store_incarnation;}
struct DeviceRegionImpl {
    RegionExec exec;
    DeviceNativeSource source{};
    DeviceLayoutWitness layout{};
    size_t capacity = 0, observations = 0, count = 0;
    bool inflight = false, poisoned = false, captured = false, leased = false, prepared = false;
    DeviceNativeView target{};
    RegionTag capture_tag{}, pending_capture_tag{};
    DeviceNativeControl capture_native{}, pending_capture_native{};
    DeviceRegionStatus last{}, capture_summary{};
    DeviceRegionCode host_failure = DeviceRegionCode::Ready;
    RegionBuffer<unsigned char> particle_image, cell_image, valid;
    DeviceRegionMemory memory{};
    RegionBuffer<size_t> prefix_a, prefix_b, scan_totals, scan_outputs, row_hash, token_hash, target_rows;
    RegionBuffer<ml_owner::Token> tokens;
    RegionBuffer<MlParticleKey> keys;
    RegionBuffer<DeviceSchedulerRow> scheduler;
    RegionBuffer<DeviceOwnerClaim> capture_claims, target_claims;
    RegionBuffer<DeviceField> fields;
    RegionBuffer<size_t> extents;
    RegionStatus status;
    PinnedRegionStatus host_status;
    Kokkos::View<unsigned int, RegionMemory> go;
    GizmoGpuEvent completion;
    bool event_created = false;
    explicit DeviceRegionImpl(const RegionExec &instance) : exec(instance) {}
    ~DeviceRegionImpl() {if(event_created) {completion.destroy();}}
    bool same_execution(DeviceExecutionRef reference) const
    {
        const auto *instance = region_execution(reference);
        return instance && instance->impl_instance_id() == exec.impl_instance_id();
    }
};
DeviceRegionCode authenticate(DeviceRegionImpl &region, DeviceNativeView &view)
{
    if(!region.source.read || !region.source.read(region.source.context, view) || !view.control) {return DeviceRegionCode::Stale;}
    const auto &native = view.expected;
    if((native.flags & (device_native_ready | device_native_readable)) != (device_native_ready | device_native_readable)) {
        return DeviceRegionCode::NeedsPreparation;
    }
    if(!native_identity_domain_valid(native.identity_source) ||
       !native.layout_epoch || !native.placement_epoch || !native.owner_epoch ||
       native.source_identity != region.layout.source_identity || native.schema != region.layout.schema ||
       native.layout_fingerprint != region.layout.fingerprint || native.particle_stride != sizeof(particle_data) ||
       native.cell_stride != sizeof(gas_cell_data) || (native.num_owned && !native.particles) ||
       (native.cell_slots && !native.cells)) {return DeviceRegionCode::Stale;}
    return DeviceRegionCode::Ready;
}
DeviceRegionCode finish_region(DeviceRegionImpl &region)
{
    region.inflight = true;
    region.host_failure = DeviceRegionCode::Ready;
    try {
        Kokkos::deep_copy(region.exec, region.host_status, region.status);
        if(region.completion.record(region.exec)) {
            region.poisoned = true;
            gizmo_fatal_hard_exit_reviewed(90009007,
                "REVIEWED_HARD_MID_PROTOCOL: registry completion record failed with live device storage",
                __FILE__, __LINE__, __func__);
        }
    } catch(const std::exception &) {
        region.poisoned = true;
        gizmo_fatal_hard_exit_reviewed(90009007,
            "REVIEWED_HARD_MID_PROTOCOL: registry status transfer failed with live device storage",
            __FILE__, __LINE__, __func__);
    }
    return DeviceRegionCode::Pending;
}
// Lifetime is marked BEFORE the first possible submission. Any exception after
// entering the queue is an integrity failure; never fence/free a partial queue.
template<class Function> DeviceRegionCode enqueue_region(DeviceRegionImpl &region, Function submit)
{
    region.inflight = true;
    region.host_failure = DeviceRegionCode::Ready;
    try {submit(); return finish_region(region);}
    catch(...) {
        region.poisoned = true;
        gizmo_fatal_hard_exit_reviewed(90009007,
            "REVIEWED_HARD_MID_PROTOCOL: registry partial enqueue has live device storage",
            __FILE__, __LINE__, __func__);
    }
    return DeviceRegionCode::IntegrityFault; // reviewed fatal is nonreturning
}
KOKKOS_INLINE_FUNCTION void region_fault(DeviceRegionStatus *status, uint64_t fault)
{Kokkos::atomic_fetch_or(&status->faults, fault);}
KOKKOS_INLINE_FUNCTION bool region_current(DeviceNativeView view)
{
    constexpr uint64_t compiled = region_layout_fingerprint();
    return view.expected.layout_fingerprint == compiled && view.expected.particle_stride == sizeof(particle_data) &&
           view.expected.cell_stride == sizeof(gas_cell_data) && device_native_current(view);
}
template<class T> KOKKOS_INLINE_FUNCTION T region_read(const unsigned char *row, size_t offset)
{
    T value;
    auto *destination = reinterpret_cast<unsigned char *>(&value);
    for(size_t i = 0; i < sizeof(T); ++i) {destination[i] = row[offset + i];}
    return value;
}
KOKKOS_INLINE_FUNCTION MlParticleKey region_key(const particle_data &particle)
{return {uint64_t(particle.ID), uint64_t(particle.ID_child_number), uint64_t(particle.ID_generation)};}
KOKKOS_INLINE_FUNCTION MlParticleKey region_key(const unsigned char *row)
{
    return {uint64_t(region_read<decltype(particle_data::ID)>(row, offsetof(particle_data, ID))),
        uint64_t(region_read<decltype(particle_data::ID_child_number)>(row, offsetof(particle_data, ID_child_number))),
        uint64_t(region_read<decltype(particle_data::ID_generation)>(row, offsetof(particle_data, ID_generation)))};
}
KOKKOS_INLINE_FUNCTION bool region_key_equal(MlParticleKey a, MlParticleKey b)
{return a.id == b.id && a.id_child == b.id_child && a.id_gen == b.id_gen;}
using RegionRange = Kokkos::RangePolicy<RegionExec, Kokkos::IndexType<size_t>>;
void begin_region(DeviceRegionImpl &region, DeviceRegionStage stage, uint64_t generation, size_t count, size_t gas = 0)
{
    const auto status = region.status;
    Kokkos::parallel_for("registry region status", RegionRange(region.exec, 0, 1), KOKKOS_LAMBDA(size_t) {
        status() = {generation, 0, count, gas, stage};
    });
}
void duplicate_regions(DeviceRegionImpl &region, size_t count, bool restoring)
{
    const size_t capacity = region_hash_capacity(count), mask = capacity - 1;
    const auto row_hash = region.row_hash, token_hash = region.token_hash;
    const auto valid = region.valid;
    const auto scheduler = region.scheduler;
    const auto tokens = region.tokens;
    const auto claims = region.target_claims;
    const auto rows = region.target_rows;
    const auto status = region.status;
    Kokkos::parallel_for("registry clear active duplicate tables", RegionRange(region.exec, 0, capacity), KOKKOS_LAMBDA(size_t i) {
        row_hash(i) = 0; token_hash(i) = 0;
    });
    Kokkos::parallel_for("registry full owner duplicate checks", RegionRange(region.exec, 0, count), KOKKOS_LAMBDA(size_t i) {
        if(!valid(i)) {return;}
        const size_t row = restoring ? rows(i) : scheduler(i).row;
        size_t slot = device_owner_hash(row) & mask;
        for(;;) {
            const size_t previous = Kokkos::atomic_compare_exchange(&row_hash(slot), size_t(0), i + 1);
            if(!previous) {break;}
            const size_t other = restoring ? rows(previous - 1) : scheduler(previous - 1).row;
            if(other == row) {region_fault(status.data(), DeviceDuplicateRow); break;}
            slot = (slot + 1) & mask;
        }
        const auto token = restoring ? claims(i).token : tokens(i);
        slot = (device_owner_hash(token.incarnation) ^ device_owner_hash(token.issuer + 1) ^ device_owner_hash(token.serial + 2)) & mask;
        for(;;) {
            const size_t previous = Kokkos::atomic_compare_exchange(&token_hash(slot), size_t(0), i + 1);
            if(!previous) {break;}
            const auto other = restoring ? claims(previous - 1).token : tokens(previous - 1);
            if(device_token_equal(other, token)) {region_fault(status.data(), DeviceDuplicateToken); break;}
            slot = (slot + 1) & mask;
        }
    });
}
// Segment only the backend's native league index; there is no region-size cap.
template<class Function> void region_teams(DeviceRegionImpl &region, const char *label, size_t count, Function function)
{
    using Policy = Kokkos::TeamPolicy<RegionExec>;
    const size_t league_limit = size_t(std::numeric_limits<int>::max());
    for(size_t first = 0; first < count;) {
        const size_t chunk = std::min(count - first, league_limit);
        Kokkos::parallel_for(label, Policy(region.exec, int(chunk), Kokkos::AUTO),
            KOKKOS_LAMBDA(const typename Policy::member_type &team) {function(team, first + size_t(team.league_rank()));});
        first += chunk;
    }
}
constexpr size_t region_scan_block = 256; // parallel primitive tile, never a region/schema limit
size_t region_scan_capacity(size_t count)
{
    size_t total = 0;
    while(count) {
        count = count / region_scan_block + (count % region_scan_block != 0);
        if(total > size_t(-1) - count) {return 0;}
        total += count;
        if(count == 1) {break;}
    }
    return total;
}
void region_prefix(DeviceRegionImpl &region, size_t count)
{
    // Work-efficient hierarchical team scan into explicitly reserved buffers.
    // Integer bit width bounds recursion depth; it does not bound member count.
    size_t counts[8 * sizeof(size_t)]{}, offsets[8 * sizeof(size_t)]{};
    size_t levels = 0, length = count, offset = 0;
    using Team = Kokkos::TeamPolicy<RegionExec>::member_type;
    for(;;) {
        const size_t blocks = length / region_scan_block + (length % region_scan_block != 0);
        counts[levels] = length; offsets[levels] = offset;
        const auto *input = levels ? region.scan_totals.data() + offsets[levels - 1] : region.prefix_a.data();
        auto *output = levels ? region.scan_outputs.data() + offsets[levels - 1] : region.prefix_b.data();
        auto *totals = region.scan_totals.data() + offset;
        region_teams(region, "registry prepared gas block scan", blocks, KOKKOS_LAMBDA(const Team &team, size_t block) {
            const size_t first = block * region_scan_block;
            const size_t size = length - first < region_scan_block ? length - first : region_scan_block;
            Kokkos::parallel_scan(Kokkos::TeamThreadRange(team, size), [&](size_t i, size_t &sum, bool final) {
                sum += input[first + i];
                if(final) {output[first + i] = sum; if(i + 1 == size) {totals[block] = sum;}}
            });
        });
        ++levels; offset += blocks;
        if(blocks == 1) {break;}
        length = blocks;
    }
    while(levels > 1) {
        --levels;
        const size_t lower = levels - 1;
        auto *output = lower ? region.scan_outputs.data() + offsets[lower - 1] : region.prefix_b.data();
        const auto *upper = region.scan_outputs.data() + offsets[lower];
        Kokkos::parallel_for("registry gas scan block offsets", RegionRange(region.exec, 0, counts[lower]), KOKKOS_LAMBDA(size_t i) {
            const size_t block = i / region_scan_block;
            if(block) {output[i] += upper[block - 1];}
        });
    }
    const auto input = region.prefix_b;
    const auto scheduler = region.scheduler;
    const auto status = region.status;
    Kokkos::parallel_for("registry gas subsequence mapping", RegionRange(region.exec, 0, count), KOKKOS_LAMBDA(size_t i) {
        scheduler(i).cell_index = scheduler(i).type == 0 ? input(i) - 1 : size_t(-1);
        if(i == count - 1) {status().gas_count = input(i);}
    });
}
template<bool Aligned = false, class Team> KOKKOS_INLINE_FUNCTION
void region_copy_words(const Team &team, unsigned char *destination, const unsigned char *source, size_t bytes)
{
    // memcpy into a local word is valid for arbitrary native span/row alignment
    // and object representation. No typed alias into native bytes is formed.
    const size_t words = bytes / sizeof(uint64_t);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, words), [&](size_t word) {
        uint64_t value;
        const void *read = source + word * sizeof(value);
        void *write = destination + word * sizeof(value);
        if constexpr(Aligned) {
            // Both byte pointers are checked for 8-byte alignment before entry;
            // no uint64_t alias of native memory is formed.
#if defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__) || defined(__HIP__)
            read = __builtin_assume_aligned(read, sizeof(uint64_t));
            write = __builtin_assume_aligned(write, sizeof(uint64_t));
#endif
        }
        memcpy(&value, read, sizeof(value));
        memcpy(write, &value, sizeof(value));
    });
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, bytes % sizeof(uint64_t)), [&](size_t tail) {
        const size_t byte = words * sizeof(uint64_t) + tail;
        destination[byte] = source[byte];
    });
}
template<class Row, class Team> KOKKOS_INLINE_FUNCTION
void region_copy_native_row(const Team &team, unsigned char *destination, const unsigned char *source)
{
    if constexpr(alignof(Row) >= sizeof(uint64_t) && sizeof(Row) % sizeof(uint64_t) == 0) {
        // Kokkos allocations are aligned, but check actual byte-image/native
        // bases too: a different backend allocation must remain a valid fallback.
        if((reinterpret_cast<uintptr_t>(destination) | reinterpret_cast<uintptr_t>(source)) % sizeof(uint64_t) == 0) {
            region_copy_words<true>(team, destination, source, sizeof(Row)); return;
        }
    }
    region_copy_words(team, destination, source, sizeof(Row));
}
template<bool Cell, size_t Index> constexpr RestoreSpan region_native_span()
{
    if constexpr(Cell) {return cell_restore_plan.spans[Index];}
    else {return particle_restore_plan.spans[Index];}
}
template<bool Cell, size_t Index, class Team> KOKKOS_INLINE_FUNCTION
void region_copy_native_span(const Team &team, unsigned char *destination, const unsigned char *source)
{
    constexpr RestoreSpan span = region_native_span<Cell, Index>();
    using Row = std::conditional_t<Cell, gas_cell_data, particle_data>;
    if constexpr(alignof(Row) >= sizeof(uint64_t) && sizeof(Row) % sizeof(uint64_t) == 0) {
        if((reinterpret_cast<uintptr_t>(destination) | reinterpret_cast<uintptr_t>(source)) % sizeof(uint64_t) == 0) {
            constexpr size_t padding = (sizeof(uint64_t) - span.offset % sizeof(uint64_t)) % sizeof(uint64_t);
            constexpr size_t head = span.bytes < padding ? span.bytes : padding;
            region_copy_words(team, destination + span.offset, source + span.offset, head);
            region_copy_words<true>(team, destination + span.offset + head, source + span.offset + head, span.bytes - head);
            return;
        }
    }
    region_copy_words(team, destination + span.offset, source + span.offset, span.bytes);
}
template<bool Cell, class Team, size_t... Index> KOKKOS_INLINE_FUNCTION
void region_copy_native_spans(const Team &team, unsigned char *destination, const unsigned char *source,
                              std::index_sequence<Index...>)
{(region_copy_native_span<Cell, Index>(team, destination, source), ...);}
template<bool Cell, size_t Index> KOKKOS_INLINE_FUNCTION
void region_copy_serial_span(unsigned char *destination, const unsigned char *source)
{
    constexpr RestoreSpan span = region_native_span<Cell, Index>();
    memcpy(destination + span.offset, source + span.offset, span.bytes);
}
template<bool Cell, size_t... Index> KOKKOS_INLINE_FUNCTION
void region_copy_serial_spans(unsigned char *destination, const unsigned char *source, std::index_sequence<Index...>)
{(region_copy_serial_span<Cell, Index>(destination, source), ...);}

void copy_region(DeviceRegionImpl &region, DeviceNativeView native, bool restoring)
{
    const auto particles = region.particle_image, cells = region.cell_image;
    const auto scheduler = region.scheduler;
    const auto rows = region.target_rows;
    const auto status = region.status;
    const auto go = region.go;
    if constexpr(std::is_same_v<RegionMemory, Kokkos::HostSpace>) {
        // CPU backends copy complete rows/spans directly, rather than spending
        // a nested team dispatch on each native byte.
        Kokkos::parallel_for("registry native row copies", RegionRange(region.exec, 0, region.count), KOKKOS_LAMBDA(size_t member) {
            if(restoring ? !go() : Kokkos::atomic_load(&status().faults) != 0) {return;}
            if(!restoring && !region_current(native)) {region_fault(status.data(), DeviceControlChanged); return;}
            const size_t row = restoring ? rows(member) : scheduler(member).row;
            auto *live = reinterpret_cast<unsigned char *>(native.expected.particles + row);
            auto *saved = particles.data() + member * sizeof(particle_data);
            if(restoring) {
                region_copy_serial_spans<false>(live, saved, std::make_index_sequence<particle_restore_plan.count>{});
            } else {memcpy(saved, live, sizeof(particle_data));}
            if(scheduler(member).type == 0) {
                live = reinterpret_cast<unsigned char *>(native.expected.cells + row);
                saved = cells.data() + scheduler(member).cell_index * sizeof(gas_cell_data);
                if(restoring) {
                    region_copy_serial_spans<true>(live, saved, std::make_index_sequence<cell_restore_plan.count>{});
                } else {memcpy(saved, live, sizeof(gas_cell_data));}
            }
        });
        return;
    }
    using Team = Kokkos::TeamPolicy<RegionExec>::member_type;
    region_teams(region, restoring ? "registry native restore spans" : "registry detached row capture", region.count,
        KOKKOS_LAMBDA(const Team &team, size_t member) {
            if(restoring ? !go() : Kokkos::atomic_load(&status().faults) != 0) {return;}
            if(!restoring && !region_current(native)) {if(team.team_rank() == 0) {region_fault(status.data(), DeviceControlChanged);} return;}
            const size_t row = restoring ? rows(member) : scheduler(member).row;
            auto *live_particle = reinterpret_cast<unsigned char *>(native.expected.particles + row);
            auto *saved_particle = particles.data() + member * sizeof(particle_data);
            if(restoring) {region_copy_native_spans<false>(team, live_particle, saved_particle,
                std::make_index_sequence<particle_restore_plan.count>{});}
            else {region_copy_native_row<particle_data>(team, saved_particle, live_particle);}
            if(scheduler(member).type == 0) {
                auto *live_cell = reinterpret_cast<unsigned char *>(native.expected.cells + row);
                auto *saved_cell = cells.data() + scheduler(member).cell_index * sizeof(gas_cell_data);
                if(restoring) {region_copy_native_spans<true>(team, live_cell, saved_cell,
                    std::make_index_sequence<cell_restore_plan.count>{});}
                else {region_copy_native_row<gas_cell_data>(team, saved_cell, live_cell);}
            }
        });
}
void validate_region_targets(DeviceRegionImpl &region, DeviceNativeView native, DeviceMemberRequest request, bool freeze)
{
    const auto rows = region.target_rows;
    const auto claims = region.target_claims;
    const auto captured_claims = region.capture_claims;
    const auto valid = region.valid;
    const auto tokens = region.tokens;
    const auto keys = region.keys;
    const auto scheduler = region.scheduler;
    const auto particles = region.particle_image;
    const auto status = region.status;
    Kokkos::parallel_for("registry authenticate restore owners", RegionRange(region.exec, 0, region.count), KOKKOS_LAMBDA(size_t i) {
        if(freeze) {valid(i) = 0; rows(i) = request.rows[i];}
        if(!region_current(native)) {region_fault(status.data(), DeviceControlChanged); return;}
        const size_t row = rows(i);
        if(row >= native.expected.num_owned) {region_fault(status.data(), DeviceBadRow); return;}
        DeviceOwnerClaim claim;
        if(!device_native_claim(native, row, claim) || !device_token_equal(claim.token, tokens(i)) ||
           claim.version != captured_claims(i).version) {
            region_fault(status.data(), DeviceOwnerChanged); return;
        }
        if(!freeze && (claim.handle != claims(i).handle || claim.version != claims(i).version)) {
            region_fault(status.data(), DeviceOwnerChanged); return;
        }
        const auto &live = native.expected.particles[row];
        const auto *captured = particles.data() + i * sizeof(particle_data);
        const auto type = region_read<decltype(particle_data::Type)>(captured, offsetof(particle_data, Type));
        const auto mass = region_read<decltype(particle_data::Mass)>(captured, offsetof(particle_data, Mass));
        if(type != live.Type || int64_t(type) != scheduler(i).type) {region_fault(status.data(), DeviceTypeChanged); return;}
        if(!region_key_equal(region_key(live), keys(i)) || !region_key_equal(region_key(captured), keys(i)) ||
           (freeze && request.keys && !region_key_equal(request.keys[i], keys(i)))) {
            region_fault(status.data(), DeviceKeyChanged); return;
        }
        if(mass > 0 && live.Mass <= 0) {region_fault(status.data(), DeviceRetired); return;}
        if(type == 0) {
            if(!native.expected.cells || row >= native.expected.cell_slots || scheduler(i).cell_index >= status().gas_count) {
                region_fault(status.data(), DeviceBadRow); return;
            }
        }
        if(freeze) {claims(i) = claim; valid(i) = 1;}
    });
}
} // namespace

DeviceLayoutWitness device_region_layout()
{
    static const RegionMetadata metadata;
    DeviceLayoutWitness witness;
    witness.particle_bytes = sizeof(particle_data);
    witness.particle_alignment = alignof(particle_data);
    witness.cell_bytes = sizeof(gas_cell_data);
    witness.cell_alignment = alignof(gas_cell_data);
    witness.fingerprint = region_layout_fingerprint();
    witness.schema = layout_identity();
    witness.source_identity = 0; // actual native producer supplies its bound source identity
    witness.fields = metadata.fields.data();
    witness.field_count = metadata.fields.size();
    witness.extents = metadata.extents.data();
    witness.extent_count = metadata.extents.size();
    return witness;
}

bool device_region_memory(size_t capacity, DeviceRegionMemory &out)
{
    out = {};
    DeviceRegionMemory next;
    next.capacity = capacity;
    next.hash_slots = region_hash_capacity(capacity);
    next.scan_slots = region_scan_capacity(capacity);
    if(!next.hash_slots) {return false;}
    const auto add = [](size_t &sum, size_t count, size_t bytes) {
        if(bytes && count > (size_t(-1) - sum) / bytes) {return false;}
        sum += count * bytes; return true;
    };
    const auto layout = device_region_layout();
    if(!add(next.images, capacity, sizeof(particle_data)) || !add(next.images, capacity, sizeof(gas_cell_data)) ||
       !add(next.members, capacity, sizeof(unsigned char)) || !add(next.members, capacity, 3 * sizeof(size_t)) ||
       !add(next.members, capacity, sizeof(ml_owner::Token)) || !add(next.members, capacity, sizeof(MlParticleKey)) ||
       !add(next.members, capacity, sizeof(DeviceSchedulerRow)) || !add(next.members, capacity, 2 * sizeof(DeviceOwnerClaim)) ||
       !add(next.hashes, next.hash_slots, 2 * sizeof(size_t)) ||
       !add(next.scans, next.scan_slots, 2 * sizeof(size_t)) ||
       !add(next.metadata, layout.field_count, sizeof(DeviceField)) ||
       !add(next.metadata, layout.extent_count, sizeof(size_t))) {return false;}
    for(size_t bytes : {next.images, next.members, next.hashes, next.scans, next.metadata,
                       sizeof(DeviceRegionStatus), sizeof(unsigned int)}) {
        if(!add(next.backend_bytes, 1, bytes)) {return false;}
    }
    next.pinned_bytes = sizeof(DeviceRegionStatus);
    next.host_control_bytes = sizeof(DeviceRegionImpl);
    // Mirrors remain alive through the explicit startup completion fence.
    if constexpr(!std::is_same_v<RegionMemory, Kokkos::HostSpace>) {next.staging_bytes = next.metadata;}
    out = next; return true;
}
DeviceRegionMemory DeviceRegionSnapshot::memory() const
{
    const auto *region = static_cast<const DeviceRegionImpl *>(impl_);
    return region ? region->memory : DeviceRegionMemory{};
}

DeviceRegionCode DeviceRegionSnapshot::reserve(DeviceExecutionRef execution, DeviceNativeSource source,
                                              size_t capacity, const DeviceLayoutWitness &witness)
{
    auto *old = static_cast<DeviceRegionImpl *>(impl_);
    if(old && (old->inflight || old->leased || old->observations)) {return DeviceRegionCode::Busy;}
    const auto *instance = region_execution(execution);
    if(!instance || !source.read) {return DeviceRegionCode::Invalid;}
    const auto expected = device_region_layout();
    if(!witness.source_identity || witness.particle_bytes != expected.particle_bytes ||
       witness.cell_bytes != expected.cell_bytes || witness.particle_alignment != expected.particle_alignment ||
       witness.cell_alignment != expected.cell_alignment || witness.fingerprint != expected.fingerprint ||
       witness.schema != expected.schema || witness.field_count != expected.field_count ||
       witness.extent_count != expected.extent_count || (witness.field_count && !witness.fields) ||
       (witness.extent_count && !witness.extents)) {return DeviceRegionCode::Invalid;}
    for(size_t i = 0; i < expected.field_count; ++i) {
        const auto &a = witness.fields[i], &b = expected.fields[i];
        if(a.offset != b.offset || a.bytes != b.bytes || a.scalar_bytes != b.scalar_bytes ||
           a.components != b.components || a.rank != b.rank || a.extent_start != b.extent_start ||
           a.storage != b.storage || a.scalar != b.scalar || a.element != b.element) {return DeviceRegionCode::Invalid;}
    }
    for(size_t i = 0; i < expected.extent_count; ++i) {if(witness.extents[i] != expected.extents[i]) {return DeviceRegionCode::Invalid;}}
    DeviceRegionMemory memory;
    if(!device_region_memory(capacity, memory)) {return DeviceRegionCode::NeedsPreparation;}
    const size_t hash_capacity = memory.hash_slots, scan_capacity = memory.scan_slots;
    size_t host_bytes = memory.host_control_bytes;
    const auto add_host = [&](size_t bytes) {
        if(bytes > size_t(-1) - host_bytes) {return false;}
        host_bytes += bytes; return true;
    };
    if(!add_host(memory.pinned_bytes) || !add_host(memory.staging_bytes)) {return DeviceRegionCode::NeedsPreparation;}
    size_t dev_bytes = memory.backend_bytes;
    if constexpr(std::is_same_v<RegionMemory, Kokkos::HostSpace>) {
        if(!add_host(memory.backend_bytes)) {return DeviceRegionCode::NeedsPreparation;}
        dev_bytes = 0;
    }
    // Old storage is still live and already reduces actual free headroom. This
    // rank-local native SSOT never trims classical caches or invokes MPI.
    if(!gizmo_tree_speculative_grow_fits(host_bytes, dev_bytes)) {return DeviceRegionCode::NeedsPreparation;}
    DeviceRegionImpl *next = nullptr;
    RegionBuffer<DeviceField>::HostMirror host_fields;
    RegionBuffer<size_t>::HostMirror host_extents;
    try {
        next = new DeviceRegionImpl(*instance);
        next->source = source; next->layout = expected; next->layout.source_identity = witness.source_identity;
        next->capacity = capacity;
        next->memory = memory;
        DeviceNativeView native;
        const auto auth = authenticate(*next, native);
        if(auth != DeviceRegionCode::Ready) {delete next; return auth;}
        const auto allocation = Kokkos::view_alloc(next->exec, Kokkos::WithoutInitializing, "registry prepared region");
        next->particle_image = RegionBuffer<unsigned char>(allocation, capacity * sizeof(particle_data));
        next->cell_image = RegionBuffer<unsigned char>(allocation, capacity * sizeof(gas_cell_data));
        next->valid = RegionBuffer<unsigned char>(allocation, capacity);
        next->prefix_a = RegionBuffer<size_t>(allocation, capacity);
        next->prefix_b = RegionBuffer<size_t>(allocation, capacity);
        next->scan_totals = RegionBuffer<size_t>(allocation, scan_capacity);
        next->scan_outputs = RegionBuffer<size_t>(allocation, scan_capacity);
        next->row_hash = RegionBuffer<size_t>(allocation, hash_capacity);
        next->token_hash = RegionBuffer<size_t>(allocation, hash_capacity);
        next->target_rows = RegionBuffer<size_t>(allocation, capacity);
        next->tokens = RegionBuffer<ml_owner::Token>(allocation, capacity);
        next->keys = RegionBuffer<MlParticleKey>(allocation, capacity);
        next->scheduler = RegionBuffer<DeviceSchedulerRow>(allocation, capacity);
        next->capture_claims = RegionBuffer<DeviceOwnerClaim>(allocation, capacity);
        next->target_claims = RegionBuffer<DeviceOwnerClaim>(allocation, capacity);
        next->fields = RegionBuffer<DeviceField>(allocation, expected.field_count);
        next->extents = RegionBuffer<size_t>(allocation, expected.extent_count);
        next->status = RegionStatus(allocation);
        next->go = Kokkos::View<unsigned int, RegionMemory>(allocation);
        next->host_status = PinnedRegionStatus(Kokkos::view_alloc(Kokkos::WithoutInitializing, "registry pinned region status"));
        host_fields = Kokkos::create_mirror_view(next->fields);
        host_extents = Kokkos::create_mirror_view(next->extents);
        for(size_t i = 0; i < expected.field_count; ++i) {host_fields(i) = expected.fields[i];}
        for(size_t i = 0; i < expected.extent_count; ++i) {host_extents(i) = expected.extents[i];}
        Kokkos::deep_copy(next->exec, next->fields, host_fields);
        Kokkos::deep_copy(next->exec, next->extents, host_extents);
        // Warm the actual team copy/scan policies on this retained instance,
        // using detached scratch only. Mirrors above survive through this fence
        // even when a later startup allocation throws.
        if(capacity) {
            const auto input = next->prefix_a;
            const auto sidecar = next->scheduler;
            Kokkos::parallel_for("registry prepare scan buffers", RegionRange(next->exec, 0, capacity), KOKKOS_LAMBDA(size_t i) {
                input(i) = 0; sidecar(i) = {}; sidecar(i).type = -1;
            });
            begin_region(*next, DeviceRegionStage::Empty, 0, capacity);
            region_prefix(*next, capacity);
            const auto status = next->status;
            Kokkos::parallel_for("registry prepare copy policy", RegionRange(next->exec, 0, 1), KOKKOS_LAMBDA(size_t) {
                status().faults = DeviceControlChanged;
            });
            next->count = capacity;
            copy_region(*next, {}, false); // status gate prevents every native read
            next->count = 0;
        }
        next->exec.fence("registry explicit idle storage preparation");
        if(next->completion.create()) {delete next; return DeviceRegionCode::IntegrityFault;}
        next->event_created = true;
    } catch(const std::bad_alloc &) {
        if(next) {next->exec.fence("registry failed idle preparation"); delete next;}
        return DeviceRegionCode::NeedsPreparation;
    } catch(const std::exception &) {
        if(next) {next->exec.fence("registry failed idle preparation"); delete next;}
        return DeviceRegionCode::NeedsPreparation;
    }
    impl_ = next;
    delete old;
    return DeviceRegionCode::Ready;
}
DeviceRegionSnapshot::~DeviceRegionSnapshot()
{if(release() == DeviceRegionCode::Busy) {std::terminate();}}
DeviceRegionCode DeviceRegionSnapshot::release()
{
    auto *region = static_cast<DeviceRegionImpl *>(impl_);
    if(region && (region->inflight || region->leased || region->observations)) {return DeviceRegionCode::Busy;}
    delete region; impl_ = nullptr;
    return DeviceRegionCode::Ready;
}
DeviceRegionCode DeviceRegionSnapshot::poll(DeviceRegionStatus &status)
{
    auto *region = static_cast<DeviceRegionImpl *>(impl_);
    status = {};
    if(!region) {return DeviceRegionCode::NeedsPreparation;}
    if(region->poisoned) {
        gizmo_fatal_hard_exit_reviewed(90009007,
            "REVIEWED_HARD_MID_PROTOCOL: poisoned registry storage has no safe completion",
            __FILE__, __LINE__, __func__);
    }
    if(region->inflight) {
        const int completion = region->completion.query();
        if(completion == GIZMO_GPU_EVENT_NOT_READY) {return DeviceRegionCode::Pending;}
        if(completion != GIZMO_GPU_EVENT_COMPLETE) {
            region->poisoned = true;
            gizmo_fatal_hard_exit_reviewed(90009007,
                "REVIEWED_HARD_MID_PROTOCOL: registry device completion query reported a failure",
                __FILE__, __LINE__, __func__);
        }
        region->last = region->host_status();
        region->inflight = false;
        if(region->last.stage == DeviceRegionStage::Capture) {
            region->captured = region->last.faults == 0;
            if(region->captured) {
                region->capture_summary = region->last;
                region->capture_tag = region->pending_capture_tag;
                region->capture_native = region->pending_capture_native;
            }
        } else if(region->last.stage == DeviceRegionStage::Prepare) {region->prepared = region->last.faults == 0;}
    }
    status = region->last;
    if(region->host_failure != DeviceRegionCode::Ready) {return region->host_failure;}
    if(!status.faults) {return DeviceRegionCode::Ready;}
    if(status.stage == DeviceRegionStage::Apply) {return DeviceRegionCode::IntegrityFault;}
    return (status.faults & (DeviceOwnerChanged | DeviceControlChanged)) ? DeviceRegionCode::Stale : DeviceRegionCode::Invalid;
}
DeviceRegionImage DeviceRegionSnapshot::image() const
{
    const auto *region = static_cast<const DeviceRegionImpl *>(impl_);
    if(!region || !region->captured || !region->observations) {return {};}
    return {region->particle_image.data(), region->cell_image.data(), region->tokens.data(), region->scheduler.data(),
        region->fields.data(), region->extents.data(), region->capture_summary.members, region->capture_summary.gas_count,
        region->layout.field_count, region->layout.extent_count, region->capture_summary.generation,
        region->layout.schema, region->layout.source_identity, region->capture_claims.data(),
        region->capture_native, region->capture_summary.members != 0};
}
DeviceRegionCode DeviceRegionSnapshot::retain_image()
{
    auto *region = static_cast<DeviceRegionImpl *>(impl_);
    if(!region || !region->captured) {return DeviceRegionCode::Invalid;}
    if(region->observations == size_t(-1)) {return DeviceRegionCode::Exhausted;}
    ++region->observations; return DeviceRegionCode::Ready;
}
DeviceRegionCode DeviceRegionSnapshot::release_image(const GizmoGpuEvent &completed)
{
    auto *region = static_cast<DeviceRegionImpl *>(impl_);
    if(!region || !region->observations) {return DeviceRegionCode::Invalid;}
    const int status = completed.query();
    if(status == GIZMO_GPU_EVENT_NOT_READY) {return DeviceRegionCode::Pending;}
    if(status != GIZMO_GPU_EVENT_COMPLETE) {return DeviceRegionCode::IntegrityFault;}
    --region->observations; return DeviceRegionCode::Ready;
}
DeviceRestorePlan::~DeviceRestorePlan()
{if(cancel() == DeviceRegionCode::Busy) {std::terminate();}}
DeviceRegionCode DeviceRestorePlan::cancel()
{
    if(snapshot_) {
        auto *region = static_cast<DeviceRegionImpl *>(snapshot_->impl_);
        if(region->inflight) {return DeviceRegionCode::Busy;}
        region->leased = false; region->prepared = false;
    }
    snapshot_ = nullptr; generation_ = 0;
    return DeviceRegionCode::Ready;
}
const size_t *DeviceRestorePlan::target_rows() const
{
    return snapshot_ ? static_cast<const DeviceRegionImpl *>(snapshot_->impl_)->target_rows.data() : nullptr;
}
DeviceRegionCode capture_device(DeviceExecutionRef execution, DeviceMemberRequest request, DeviceRegionSnapshot &snapshot)
{
    auto *region = static_cast<DeviceRegionImpl *>(snapshot.impl_);
    if(!region) {return DeviceRegionCode::NeedsPreparation;}
    if(region->inflight || region->leased || region->observations) {return DeviceRegionCode::Busy;}
    if(region->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(!region->same_execution(execution)) {return DeviceRegionCode::NeedsPreparation;}
    if(request.count > region->capacity) {return DeviceRegionCode::NeedsPreparation;}
    if(request.count && !request.rows) {return DeviceRegionCode::Invalid;}
    if(snapshot.capture_generation_ == UINT64_MAX) {return DeviceRegionCode::Exhausted;}
    const uint64_t generation = ++snapshot.capture_generation_;
    region->count = request.count; region->captured = false;
    region->capture_tag = {}; region->pending_capture_tag = {};
    region->capture_native = {}; region->pending_capture_native = {};
    region->last = {generation, 0, request.count, 0, DeviceRegionStage::Capture};
    region->host_failure = DeviceRegionCode::Ready;
    if(!request.count) {
        region->captured = true; region->capture_summary = region->last;
        return DeviceRegionCode::Ready; // logical empty: no stale device status is read
    }
    DeviceNativeView native;
    const auto auth = authenticate(*region, native);
    if(auth != DeviceRegionCode::Ready || !native_region_tag(native.expected.identity_source, region->pending_capture_tag)) {
        region->last.faults = DeviceControlChanged;
        region->host_failure = auth == DeviceRegionCode::Ready ? DeviceRegionCode::Stale : auth;
        return region->host_failure;
    }
    region->pending_capture_native = native.expected;
    return enqueue_region(*region, [&] {
    begin_region(*region, DeviceRegionStage::Capture, generation, request.count);
    const auto scheduler = region->scheduler;
    const auto valid = region->valid;
    const auto prefix = region->prefix_a;
    const auto tokens = region->tokens;
    const auto claims = region->capture_claims;
    const auto keys = region->keys;
    const auto status = region->status;
    Kokkos::parallel_for("registry gather native capture authority", RegionRange(region->exec, 0, request.count), KOKKOS_LAMBDA(size_t i) {
        valid(i) = 0; prefix(i) = 0; scheduler(i) = {}; scheduler(i).type = -1;
        const size_t row = request.rows[i]; scheduler(i).row = row;
        if(!region_current(native)) {region_fault(status.data(), DeviceControlChanged); return;}
        if(row >= native.expected.num_owned) {region_fault(status.data(), DeviceBadRow); return;}
        DeviceOwnerClaim claim;
        if(!device_native_claim(native, row, claim)) {region_fault(status.data(), DeviceOwnerChanged); return;}
        const auto &particle = native.expected.particles[row];
        const auto key = region_key(particle);
        if(request.keys && !region_key_equal(request.keys[i], key)) {region_fault(status.data(), DeviceKeyChanged); return;}
        if(particle.Type == 0 && (!native.expected.cells || row >= native.expected.cell_slots)) {
            region_fault(status.data(), DeviceBadRow); return;
        }
        DeviceSchedulerRow captured;
        captured.row = row; captured.type = particle.Type; captured.time_bin = particle.TimeBin;
        captured.wakeup = particle.wakeup; captured.ti_begstep = particle.Ti_begstep;
        captured.ti_current = particle.Ti_current; captured.dt_step = particle.dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
        captured.assigned_dilation = particle.TimestepDilationFactor;
#endif
        scheduler(i) = captured; tokens(i) = claim.token; claims(i) = claim; keys(i) = key;
        prefix(i) = particle.Type == 0 ? 1 : 0; valid(i) = 1;
    });
    duplicate_regions(*region, request.count, false);
    region_prefix(*region, request.count);
    copy_region(*region, native, false);
    const auto final_status = region->status;
    Kokkos::parallel_for("registry capture phase finish", RegionRange(region->exec, 0, 1), KOKKOS_LAMBDA(size_t) {
        if(!region_current(native)) {region_fault(final_status.data(), DeviceControlChanged);}
    });
    });
}
DeviceRegionCode prepare_restore_device(DeviceExecutionRef execution, DeviceMemberRequest request,
                                       DeviceRegionSnapshot &snapshot, DeviceRestorePlan &plan)
{
    auto *region = static_cast<DeviceRegionImpl *>(snapshot.impl_);
    if(!region) {return DeviceRegionCode::NeedsPreparation;}
    // Restore preparation changes only target claims/rows and private work
    // buffers. Detached capture readers may remain pinned through landing.
    if(region->inflight || region->leased || plan.snapshot_) {return DeviceRegionCode::Busy;}
    if(region->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(!region->same_execution(execution)) {return DeviceRegionCode::NeedsPreparation;}
    if(!region->captured || request.count != region->capture_summary.members || (request.count && !request.rows)) {
        return DeviceRegionCode::Invalid;
    }
    if(snapshot.plan_generation_ == UINT64_MAX) {return DeviceRegionCode::Exhausted;}
    DeviceNativeView native;
    if(request.count) {
        const auto auth = authenticate(*region, native);
        if(auth != DeviceRegionCode::Ready) {return auth;}
        RegionTag tag{};
        if(!native_region_tag(native.expected.identity_source, tag) || !same_region_tag(tag, region->capture_tag)) {
            return DeviceRegionCode::Stale;
        }
    }
    plan.snapshot_ = &snapshot; plan.generation_ = ++snapshot.plan_generation_;
    region->leased = true; region->prepared = false; region->target = native;
    region->last = {plan.generation_, 0, request.count, region->capture_summary.gas_count, DeviceRegionStage::Prepare};
    if(!request.count) {region->prepared = true; return DeviceRegionCode::Ready;}
    return enqueue_region(*region, [&] {
        begin_region(*region, DeviceRegionStage::Prepare, plan.generation_, request.count, region->capture_summary.gas_count);
        validate_region_targets(*region, native, request, true);
        duplicate_regions(*region, request.count, true);
    });
}
DeviceRegionCode restore_device(DeviceExecutionRef execution, DeviceRestorePlan &plan, uint64_t voted_generation, bool global_yes)
{
    if(!plan.snapshot_) {return DeviceRegionCode::Invalid;}
    auto *region = static_cast<DeviceRegionImpl *>(plan.snapshot_->impl_);
    if(region->inflight) {return DeviceRegionCode::Busy;}
    if(region->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(!region->same_execution(execution)) {return DeviceRegionCode::NeedsPreparation;}
    if(!global_yes || voted_generation != plan.generation_ || !region->prepared ||
       region->last.stage != DeviceRegionStage::Prepare || region->last.generation != voted_generation || region->last.faults) {
        return DeviceRegionCode::Invalid;
    }
    region->prepared = false;
    region->last = {plan.generation_, 0, region->count, region->capture_summary.gas_count, DeviceRegionStage::Apply};
    if(!region->count) {return DeviceRegionCode::Ready;}
    DeviceNativeView current;
    RegionTag current_tag{}, target_tag{};
    if(authenticate(*region, current) != DeviceRegionCode::Ready || current.control != region->target.control ||
       !native_region_tag(current.expected.identity_source, current_tag) ||
       !native_region_tag(region->target.expected.identity_source, target_tag) ||
       !same_region_tag(current_tag, region->capture_tag) || !same_region_tag(target_tag, region->capture_tag) ||
       !same_native_identity_source(current.expected.identity_source, region->target.expected.identity_source)) {
        region->last.faults = DeviceControlChanged; return DeviceRegionCode::IntegrityFault;
    }
    // Reuse the exact prepared publication; a new native epoch is never silently
    // substituted after the global vote. A post-vote broken pin is integrity.
    const auto native = region->target;
    return enqueue_region(*region, [&] {
    begin_region(*region, DeviceRegionStage::Apply, plan.generation_, region->count, region->capture_summary.gas_count);
    validate_region_targets(*region, native, {}, false);
    const auto go = region->go;
    const auto status = region->status;
    Kokkos::parallel_for("registry existing global yes gate", RegionRange(region->exec, 0, 1), KOKKOS_LAMBDA(size_t) {
        if(!region_current(native)) {region_fault(status.data(), DeviceControlChanged);}
        go() = status().faults == 0 ? 1 : 0;
    });
    copy_region(*region, native, true);
    Kokkos::parallel_for("registry native copy completion", RegionRange(region->exec, 0, 1), KOKKOS_LAMBDA(size_t) {
        // Ordered after ALL copy work on this instance. The phase pin remains
        // mandatory: any post-vote fault is joint integrity failure, not OOD.
        if(!region_current(native)) {region_fault(status.data(), DeviceControlChanged);}
        status().applied = go() != 0;
    });
    // Enqueue success is NOT apply success. Engine 2 must consume this pinned
    // final status after native completion and before its EXISTING outcome vote.
    });
}

namespace {
using SelectedControl = Kokkos::View<DeviceSelectedControl, RegionMemory>;
using SelectedStatus = Kokkos::View<DeviceSelectedStatus, RegionMemory>;
using SelectedPinnedStatus = Kokkos::View<DeviceSelectedStatus, GIZMO_KOKKOS_PINNED_HOST_SPACE>;
enum class SelectedWork { None, Build, Release };
struct SelectedImpl {
    RegionExec exec;
    RegionBuffer<size_t> token_index, row_index;
    SelectedControl control;
    SelectedStatus status;
    SelectedPinnedStatus host_status;
    DeviceSelectedMemory bytes{};
    DeviceSelectedControl expected{};
    DeviceSelectedStatus last{};
    DeviceRegionSnapshot *source = nullptr;
    size_t pins = 0;
    bool inflight = false, ready = false, poisoned = false, event_created = false;
    SelectedWork work = SelectedWork::None;
    GizmoGpuEvent completion;
    explicit SelectedImpl(const RegionExec &instance) : exec(instance) {}
    ~SelectedImpl() {if(event_created) {completion.destroy();}}
    bool same_execution(DeviceExecutionRef ref) const
    {const auto *instance = region_execution(ref); return instance && instance->impl_instance_id() == exec.impl_instance_id();}
};
bool selected_buckets(size_t count, size_t &out)
{
    out = count ? region_hash_capacity(count) : 0;
    return !count || out != 0;
}
auto selected_range(const RegionExec &exec, size_t count)
{
    return Kokkos::Experimental::require(RegionRange(exec, 0, count, Kokkos::ChunkSize(1)),
        Kokkos::Experimental::WorkItemProperty::HintLightWeight);
}
struct SelectedClear {
    SelectedControl control;
    SelectedStatus status;
    RegionBuffer<size_t> tokens, rows;
    DeviceSelectedControl image;
    DeviceNativeView empty_native{};
    KOKKOS_INLINE_FUNCTION void operator()(size_t i) const
    {
        if(i < image.buckets) {
            tokens(i) = 0;
            rows(i) = 0;
        }
        if(!i) {
            control() = {};
            status() = {image.generation, image.capture_generation, 0, image.members, false};
            if(!image.members && image.capture_native_valid) {
                const auto &native = empty_native.expected;
                constexpr uint64_t compiled = region_layout_fingerprint();
                if(!device_native_current(empty_native) || !native.layout_epoch || !native.placement_epoch ||
                   !native.owner_epoch || native.layout_fingerprint != compiled ||
                   native.particle_stride != sizeof(particle_data) || native.cell_stride != sizeof(gas_cell_data) ||
                   (native.num_owned && !native.particles) || (native.cell_slots && !native.cells)) {
                    status().faults = selected_bad_source;
                }
            }
        }
    }
};
struct SelectedBuild {
    SelectedStatus status;
    RegionBuffer<size_t> tokens, rows;
    DeviceSelectedControl image;
    KOKKOS_INLINE_FUNCTION void operator()(size_t i) const
    {
        if(i >= image.members) {return;}
        const auto &claim = image.capture_claims[i];
        const size_t row = image.scheduler[i].row;
        if(!claim.handle || !claim.version || !claim.token.incarnation || !claim.token.serial) {
            Kokkos::atomic_fetch_or(&status().faults, selected_bad_owner); return;
        }
        if(row >= image.capture_native.num_owned) {
            Kokkos::atomic_fetch_or(&status().faults, selected_bad_row); return;
        }
        size_t slot = selected_token_hash(claim.token) & (image.buckets - 1);
        bool token_done = false, row_done = false;
        for(size_t visited = 0; visited < image.buckets; ++visited) {
            const size_t prior = Kokkos::atomic_compare_exchange(&tokens(slot), size_t(0), i + 1);
            if(!prior) {token_done = true; break;}
            if(prior > image.members || device_token_equal(image.capture_claims[prior - 1].token, claim.token)) {
                Kokkos::atomic_fetch_or(&status().faults, selected_duplicate_token); token_done = true; break;
            }
            slot = (slot + 1) & (image.buckets - 1);
        }
        slot = device_owner_hash(row) & (image.buckets - 1);
        for(size_t visited = 0; visited < image.buckets; ++visited) {
            const size_t prior = Kokkos::atomic_compare_exchange(&rows(slot), size_t(0), i + 1);
            if(!prior) {row_done = true; break;}
            if(prior > image.members || image.scheduler[prior - 1].row == row) {
                Kokkos::atomic_fetch_or(&status().faults, selected_duplicate_row); row_done = true; break;
            }
            slot = (slot + 1) & (image.buckets - 1);
        }
        if(!token_done || !row_done) {Kokkos::atomic_fetch_or(&status().faults, selected_bad_owner);}
    }
};
struct SelectedFinish {
    SelectedControl control;
    SelectedStatus status;
    DeviceSelectedControl image;
    bool release = false;
    DeviceNativeView empty_native{};
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    {
        if(release) {
            control() = {};
            status() = {image.generation, image.capture_generation, 0, 0, true};
        } else {
            if(!image.members && image.capture_native_valid && !device_native_current(empty_native)) {
                status().faults |= selected_bad_source;
            }
            auto published = image;
            published.flags = status().faults ? 0 : 1;
            control() = published;
            status().complete = true;
        }
    }
};
[[noreturn]] void selected_integrity_failure(SelectedImpl &set, const char *reason)
{
    set.poisoned = true;
    // Same mid-protocol OWN-GPU failure policy as registry region operations.
    // No allocator or ordinary preparation failure is routed through this path.
    gizmo_fatal_hard_exit_reviewed(90009007, reason, __FILE__, __LINE__, __func__);
    std::terminate();
}
DeviceRegionCode selected_completion(SelectedImpl &set)
{
    try {
        Kokkos::deep_copy(set.exec, set.host_status, set.status);
        if(set.completion.record(set.exec)) {selected_integrity_failure(set, "registry selected-set own completion record failed");}
    } catch(...) {selected_integrity_failure(set, "registry selected-set own status transfer failed");}
    return DeviceRegionCode::Pending;
}
} // namespace

bool device_selected_memory(size_t capacity, DeviceSelectedMemory &out)
{
    out = {};
    DeviceSelectedMemory next{}; next.capacity = capacity;
    if(!selected_buckets(capacity, next.hash_slots) || next.hash_slots > size_t(-1) / (2 * sizeof(size_t))) {return false;}
    next.index_bytes = 2 * next.hash_slots * sizeof(size_t);
    if(next.index_bytes > size_t(-1) - sizeof(DeviceSelectedControl) - sizeof(DeviceSelectedStatus)) {return false;}
    next.backend_bytes = next.index_bytes + sizeof(DeviceSelectedControl) + sizeof(DeviceSelectedStatus);
    next.pinned_bytes = sizeof(DeviceSelectedStatus);
    next.host_control_bytes = sizeof(SelectedImpl);
    out = next; return true;
}
DeviceSelectedMemory DeviceSelectedSet::memory() const
{
    const auto *set = static_cast<const SelectedImpl *>(impl_);
    if(!set) {return {};}
    return set->bytes;
}
DeviceRegionCode DeviceSelectedSet::reserve(DeviceExecutionRef ref, size_t capacity)
{
    auto *old = static_cast<SelectedImpl *>(impl_);
    if(old && old->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(old && (old->source || old->inflight || old->pins)) {return DeviceRegionCode::Busy;}
    const auto *instance = region_execution(ref);
    if(!instance || !Kokkos::is_initialized() || Kokkos::is_finalized()) {return DeviceRegionCode::Invalid;}
    if(old && old->same_execution(ref) && capacity <= old->bytes.capacity) {return DeviceRegionCode::Ready;}
    DeviceSelectedMemory bytes{};
    if(!device_selected_memory(capacity, bytes)) {return DeviceRegionCode::NeedsPreparation;}
    size_t host = bytes.host_control_bytes;
    if(bytes.pinned_bytes > size_t(-1) - host) {return DeviceRegionCode::NeedsPreparation;}
    host += bytes.pinned_bytes;
    size_t device = bytes.backend_bytes;
    if constexpr(std::is_same_v<RegionMemory, Kokkos::HostSpace>) {
        if(device > size_t(-1) - host) {return DeviceRegionCode::NeedsPreparation;}
        host += device; device = 0;
    }
    // Old reservation remains live and already reduces actual free headroom.
    if(!gizmo_tree_speculative_grow_fits(host, device)) {return DeviceRegionCode::NeedsPreparation;}
    SelectedImpl *next = nullptr;
    bool submitted = false;
    try {
        next = new SelectedImpl(*instance); next->bytes = bytes;
        next->token_index = RegionBuffer<size_t>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlss_tokens"), bytes.hash_slots);
        next->row_index = RegionBuffer<size_t>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlss_rows"), bytes.hash_slots);
        next->control = SelectedControl(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlss_control"));
        next->status = SelectedStatus(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlss_status"));
        next->host_status = SelectedPinnedStatus(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mlss_host"));
        if(next->completion.create()) {delete next; return DeviceRegionCode::NeedsPreparation;}
        next->event_created = true;
        // Warm exact dispatch primitives on an empty detached descriptor. No
        // image/native data are read; the explicit startup/idle fence is charged.
        submitted = true;
        Kokkos::parallel_for("mlss_clear", selected_range(next->exec, 1), SelectedClear{next->control, next->status, next->token_index, next->row_index, {}});
        Kokkos::parallel_for("mlss_build", selected_range(next->exec, 1), SelectedBuild{next->status, next->token_index, next->row_index, {}});
        Kokkos::parallel_for("mlss_finish", selected_range(next->exec, 1), SelectedFinish{next->control, next->status, {}});
        if(next->completion.record(next->exec)) {throw std::runtime_error("selected preparation event record failed");}
        next->exec.fence("mlss_prep");
    } catch(...) {
        if(next) {
            if(submitted) {
                try {next->exec.fence("mlss_fail");}
                catch(...) {selected_integrity_failure(*next, "registry selected-set private idle preparation could not drain");}
            }
            delete next;
        }
        return DeviceRegionCode::NeedsPreparation;
    }
    next->last.complete = true;
    impl_ = next; delete old;
    return DeviceRegionCode::Ready;
}
DeviceRegionCode DeviceSelectedSet::build(DeviceExecutionRef ref, DeviceRegionSnapshot &source, DeviceNativeView empty_native)
{
    auto *set = static_cast<SelectedImpl *>(impl_);
    if(!set) {return DeviceRegionCode::NeedsPreparation;}
    if(set->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(set->source || set->inflight || set->pins) {return DeviceRegionCode::Busy;}
    if(!set->same_execution(ref)) {return DeviceRegionCode::Invalid;}
    if(generation_ == UINT64_MAX) {return DeviceRegionCode::Exhausted;}
    const auto retained = source.retain_image();
    if(retained != DeviceRegionCode::Ready) {return retained;}
    const auto image = source.image();
    size_t buckets = 0;
    DeviceRegionCode rejected = DeviceRegionCode::Ready;
    if(image.count > set->bytes.capacity || !selected_buckets(image.count, buckets)) {rejected = DeviceRegionCode::NeedsPreparation;}
    else if(!image.generation || (image.count && (!image.capture_claims || !image.scheduler ||
        !image.capture_native_valid || !native_identity_domain_valid(image.capture_native.identity_source) ||
        image.count > image.capture_native.num_owned || image.schema != image.capture_native.schema ||
        image.source_identity != image.capture_native.source_identity))) {rejected = DeviceRegionCode::Invalid;}
    else if(!image.count && empty_native.control &&
        (empty_native.expected.schema != image.schema || empty_native.expected.source_identity != image.source_identity)) {
        rejected = DeviceRegionCode::Invalid;
    }
    if(rejected != DeviceRegionCode::Ready) {
        // No payload reader escaped or device work was submitted. The retained
        // instance's last OBSERVED completion is sufficient for this empty use.
        const auto released = source.release_image(set->completion);
        if(released != DeviceRegionCode::Ready) {
            set->source = &source;
            selected_integrity_failure(*set, "registry selected-set retained idle completion was lost");
        }
        return rejected;
    }
    auto &expected = set->expected;
    expected = {image.capture_claims, image.scheduler, set->token_index.data(), set->row_index.data(),
        image.count, buckets, ++generation_, image.generation, image.capture_native, 1, image.capture_native_valid};
    if(!image.count && empty_native.control) {
        expected.capture_native = empty_native.expected;
        expected.capture_native_valid = true; // not exposed until GPU validation and OWN completion
    }
    set->source = &source; set->ready = false; set->work = SelectedWork::Build; set->inflight = true;
    set->last = {generation_, image.generation, 0, image.count, false};
    try {
        Kokkos::parallel_for("mlss_clear", selected_range(set->exec, std::max(size_t(1), buckets)), SelectedClear{set->control, set->status, set->token_index, set->row_index, expected, image.count ? DeviceNativeView{} : empty_native});
        Kokkos::parallel_for("mlss_build", selected_range(set->exec, std::max(size_t(1), image.count)), SelectedBuild{set->status, set->token_index, set->row_index, expected});
        Kokkos::parallel_for("mlss_finish", selected_range(set->exec, 1), SelectedFinish{set->control, set->status, expected, false, image.count ? DeviceNativeView{} : empty_native});
        return selected_completion(*set);
    } catch(...) {selected_integrity_failure(*set, "registry selected-set partial build enqueue failed");}
}
DeviceRegionCode DeviceSelectedSet::poll(DeviceSelectedStatus &out)
{
    out = {};
    auto *set = static_cast<SelectedImpl *>(impl_);
    if(!set) {return DeviceRegionCode::NeedsPreparation;}
    if(set->poisoned) {out = set->last; return DeviceRegionCode::IntegrityFault;}
    if(set->inflight) {
        const int event = set->completion.query();
        if(event == GIZMO_GPU_EVENT_NOT_READY) {return DeviceRegionCode::Pending;}
        if(event != GIZMO_GPU_EVENT_COMPLETE) {selected_integrity_failure(*set, "registry selected-set own completion query failed");}
        const auto status = set->host_status();
        if(!status.complete || status.generation != set->expected.generation ||
           status.capture_generation != set->expected.capture_generation ||
           status.members != (set->work == SelectedWork::Build ? set->expected.members : 0)) {
            selected_integrity_failure(*set, "registry selected-set own completion receipt mismatch");
        }
        set->last = status; set->inflight = false;
        if(set->work == SelectedWork::Build) {set->ready = !status.faults;}
        else {
            if(set->source->release_image(set->completion) != DeviceRegionCode::Ready) {
                selected_integrity_failure(*set, "registry selected-set source pin release lost own completion");
            }
            set->source = nullptr; set->expected = {}; set->ready = false;
        }
        set->work = SelectedWork::None;
    }
    out = set->last;
    return out.faults ? DeviceRegionCode::Invalid : DeviceRegionCode::Ready;
}
DeviceRegionCode DeviceSelectedSet::acquire(DeviceSelectedLease &lease)
{
    auto *set = static_cast<SelectedImpl *>(impl_);
    if(!set) {return DeviceRegionCode::NeedsPreparation;}
    if(set->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(set->inflight || lease.set_) {return DeviceRegionCode::Busy;}
    if(!set->ready || !set->source) {return DeviceRegionCode::NeedsPreparation;}
    if(set->pins == size_t(-1)) {return DeviceRegionCode::Exhausted;}
    ++set->pins; lease.set_ = this; lease.generation_ = set->expected.generation;
    return DeviceRegionCode::Ready;
}
DeviceSelectedView DeviceSelectedLease::view() const
{
    const auto *set = set_ ? static_cast<const SelectedImpl *>(set_->impl_) : nullptr;
    if(!set || set->poisoned || set->inflight || !set->ready || generation_ != set->expected.generation) {return {};}
    return {set->control.data(), set->expected};
}
DeviceRegionCode DeviceSelectedLease::release(const GizmoGpuEvent &completed)
{
    if(!set_) {return DeviceRegionCode::Ready;}
    auto *set = static_cast<SelectedImpl *>(set_->impl_);
    if(set->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(!set->pins || generation_ != set->expected.generation) {return DeviceRegionCode::Invalid;}
    const int event = completed.query();
    if(event == GIZMO_GPU_EVENT_NOT_READY) {return DeviceRegionCode::Pending;}
    if(event != GIZMO_GPU_EVENT_COMPLETE) {return DeviceRegionCode::IntegrityFault;} // caller event may be retried
    --set->pins; set_ = nullptr; generation_ = 0; return DeviceRegionCode::Ready;
}
DeviceSelectedLease::~DeviceSelectedLease()
{if(set_) {std::terminate();}}
DeviceRegionCode DeviceSelectedSet::release()
{
    auto *set = static_cast<SelectedImpl *>(impl_);
    if(!set) {return DeviceRegionCode::Ready;}
    if(set->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(set->pins) {return DeviceRegionCode::Busy;}
    if(set->inflight) {return DeviceRegionCode::Pending;}
    if(!set->source) {return DeviceRegionCode::Ready;}
    set->ready = false; set->work = SelectedWork::Release; set->inflight = true;
    try {
        Kokkos::parallel_for("mlss_close", selected_range(set->exec, 1), SelectedFinish{set->control, set->status, set->expected, true});
        return selected_completion(*set);
    } catch(...) {selected_integrity_failure(*set, "registry selected-set partial revoke enqueue failed");}
}
DeviceRegionCode DeviceSelectedSet::reclaim()
{
    auto *set = static_cast<SelectedImpl *>(impl_);
    if(!set) {return DeviceRegionCode::Ready;}
    if(set->poisoned) {return DeviceRegionCode::IntegrityFault;}
    if(set->source || set->inflight || set->pins) {return DeviceRegionCode::Busy;}
    if(!Kokkos::is_initialized() || Kokkos::is_finalized()) {return DeviceRegionCode::Invalid;}
    delete set; impl_ = nullptr; return DeviceRegionCode::Ready;
}
DeviceSelectedSet::~DeviceSelectedSet()
{
    if(reclaim() != DeviceRegionCode::Ready) {std::terminate();}
}

namespace {
using DirectoryEntries = RegionBuffer<DeviceDirectoryEntry>;
using DirectoryStaging = Kokkos::View<DeviceDirectoryEntry *, GIZMO_KOKKOS_PINNED_HOST_SPACE>;
using DirectoryRosterCopy = Kokkos::View<NativeDirectoryEntry *, Kokkos::HostSpace>;
using DirectoryControl = Kokkos::View<DeviceDirectoryControl, RegionMemory>;
using DirectoryStatus = Kokkos::View<DeviceDirectoryStatus, RegionMemory>;
using DirectoryPinnedStatus = Kokkos::View<DeviceDirectoryStatus, GIZMO_KOKKOS_PINNED_HOST_SPACE>;
enum class DirectoryWork { None, Build, Retire, Revoke };
struct DirectoryBank {
    DirectoryEntries entries;
    DirectoryStaging staging;
    DirectoryRosterCopy roster_copy;
    DeviceSelectedLease *selections = nullptr;
    NativeDirectoryRoster roster{};
    DeviceDirectoryControl expected{};
    size_t acquired = 0, readers = 0;
    uint64_t ticket = 0;
    bool escaped = false;
    ~DirectoryBank() {delete[] selections;}
};
struct DirectoryImpl {
    RegionExec exec;
    NativeDirectoryAuthority authority{};
    DirectoryBank banks[2];
    DirectoryControl control;
    DirectoryStatus status;
    DirectoryPinnedStatus host_status;
    DeviceDirectoryMemory bytes{};
    DeviceDirectoryStatus last{};
    GizmoGpuEvent completion;
    int active = -1, candidate = -1;
    DirectoryWork work = DirectoryWork::None;
    bool inflight = false, failed_candidate = false, event_created = false;
    explicit DirectoryImpl(const RegionExec &instance) : exec(instance) {}
    ~DirectoryImpl() {if(event_created) {completion.destroy();}}
    bool same_execution(DeviceExecutionRef ref) const
    {const auto *instance = region_execution(ref); return instance && instance->impl_instance_id() == exec.impl_instance_id();}
    bool readers() const {return banks[0].readers || banks[1].readers;}
};
bool directory_product(size_t a, size_t b, size_t &out)
{if(a && b > size_t(-1)/a) {return false;} out = a*b; return true;}
bool directory_add(size_t &a, size_t b)
{if(b > size_t(-1)-a) {return false;} a += b; return true;}
bool same_directory_authority(const NativeDirectoryAuthority &a, const NativeDirectoryAuthority &b)
{
    return a.context == b.context && a.source_identity == b.source_identity &&
        a.source_incarnation == b.source_incarnation && a.retain == b.retain && a.read == b.read && a.release == b.release;
}
bool same_directory_roster(const NativeDirectoryRoster &a, const NativeDirectoryRoster &b)
{
    return a.entries == b.entries && a.count == b.count && a.source_identity == b.source_identity &&
        a.source_incarnation == b.source_incarnation && a.generation == b.generation &&
        a.access_generation == b.access_generation && a.foreground_instance == b.foreground_instance &&
        same_row_binding(a.row_binding, b.row_binding);
}
bool same_directory_entry(const NativeDirectoryEntry &a, const NativeDirectoryEntry &b)
{
    return a.transaction == b.transaction && a.selection == b.selection &&
        a.selected_generation == b.selected_generation && a.capture_generation == b.capture_generation;
}
bool directory_roster_span(const NativeDirectoryRoster &roster)
{
    size_t bytes = 0;
    if(!directory_product(roster.count, sizeof(NativeDirectoryEntry), bytes)) {return false;}
    if(!bytes) {return true;}
    const auto address = reinterpret_cast<uintptr_t>(roster.entries);
    return address && !(address % alignof(NativeDirectoryEntry)) && bytes <= UINTPTR_MAX-address;
}
[[noreturn]] void directory_integrity_failure(const char *reason)
{
    // Same OWN-GPU mid-protocol integrity policy as region/SelectedSet work.
    gizmo_fatal_hard_exit_reviewed(90009007, reason, __FILE__, __LINE__, __func__);
    std::terminate();
}
void directory_drop_bank(DirectoryImpl &directory, int index)
{
    auto &bank = directory.banks[index];
    if(bank.readers) {directory_integrity_failure("registry directory retirement still has readers");}
    for(size_t i = 0; i < bank.acquired; ++i) {
        if(bank.selections[i].release(directory.completion) != DeviceRegionCode::Ready) {
            directory_integrity_failure("registry directory lost completed selected pin retirement");
        }
    }
    bank.acquired = 0;
    // Ticket keeps actual set objects alive until AFTER the independent pins.
    if(bank.ticket) {directory.authority.release(directory.authority.context, bank.ticket);}
    bank.ticket = 0; bank.roster = {}; bank.expected = {}; bank.escaped = false;
}
struct DirectoryInitialize {
    DirectoryStatus status;
    DeviceDirectoryControl image;
    DeviceNativeView native;
    bool preparation = false;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    {
        status() = {image.generation, image.roster_generation, 0, image.count, false, false};
        if(preparation) {return;}
        const auto &n = native.expected;
        constexpr uint64_t compiled = region_layout_fingerprint();
        if(!device_native_current(native) || !n.layout_epoch || !n.placement_epoch || !n.owner_epoch ||
           n.source_identity != image.source_identity || !n.schema || n.schema != image.schema ||
           !valid_row_binding(image.row_binding) || !same_row_binding(n.row_binding, image.row_binding) ||
           n.layout_fingerprint != compiled || n.layout_fingerprint != image.layout_fingerprint ||
           n.particle_stride != sizeof(particle_data) || n.cell_stride != sizeof(gas_cell_data) ||
           (n.num_owned && !n.particles) || (n.cell_slots && !n.cells)) {status().faults = 1;}
    }
};
struct DirectoryValidate {
    DirectoryStatus status;
    DeviceDirectoryControl image;
    KOKKOS_INLINE_FUNCTION void operator()(size_t i) const
    {
        if(i >= image.count) {return;}
        const auto &entry = image.entries[i];
        if(!directory_entry_current(entry, image)) {
            Kokkos::atomic_fetch_or(&status().faults, uint64_t(2));
        }
    }
};
struct DirectoryFinish {
    DirectoryControl control;
    DirectoryStatus status;
    DeviceDirectoryControl image;
    DeviceNativeView native;
    bool revoke = false, preparation = false;
    KOKKOS_INLINE_FUNCTION void operator()(size_t) const
    {
        if(revoke || preparation) {
            control() = {};
            status() = {image.generation, image.roster_generation, 0, 0, true, false};
            return;
        }
        if(!device_native_current(native)) {status().faults |= uint64_t(1);}
        // Failed candidates do not overwrite the existing active publication.
        if(!status().faults) {control() = image; status().published = true;}
        status().complete = true;
    }
};
DeviceRegionCode directory_completion(DirectoryImpl &directory)
{
    try {
        Kokkos::deep_copy(directory.exec, directory.host_status, directory.status);
        if(directory.completion.record(directory.exec)) {
            directory_integrity_failure("registry directory own completion record failed");
        }
    } catch(...) {directory_integrity_failure("registry directory own status transfer failed");}
    return DeviceRegionCode::Pending;
}
DeviceRegionCode directory_retire_candidate(DirectoryImpl &directory)
{
    const int index = directory.candidate;
    if(index < 0 || !directory.failed_candidate) {return DeviceRegionCode::Ready;}
    auto &bank = directory.banks[index];
    if(bank.readers) {return DeviceRegionCode::Busy;}
    if(!bank.escaped) {
        directory_drop_bank(directory, index); directory.candidate = -1; directory.failed_candidate = false;
        return DeviceRegionCode::Ready;
    }
    // BUILD predates escaped candidate consumers. Their observed last-access
    // events precede this NEW own retirement event on the retained instance.
    directory.work = DirectoryWork::Retire; directory.inflight = true;
    if(directory.completion.record(directory.exec)) {
        directory_integrity_failure("registry directory candidate retirement record failed");
    }
    return DeviceRegionCode::Pending;
}
} // namespace

bool device_directory_memory(size_t capacity, DeviceDirectoryMemory &out)
{
    out = {};
    DeviceDirectoryMemory bytes{}; bytes.capacity = capacity;
    size_t roster_bytes = 0;
    if(!directory_product(capacity, 2*sizeof(DeviceDirectoryEntry), bytes.entry_bytes) ||
       !directory_product(capacity, 2*sizeof(DeviceSelectedLease), bytes.lease_bytes) ||
       !directory_product(capacity, 2*sizeof(NativeDirectoryEntry), roster_bytes)) {return false;}
    bytes.backend_bytes = bytes.entry_bytes;
    bytes.pinned_bytes = bytes.entry_bytes;
    bytes.host_control_bytes = sizeof(DirectoryImpl);
    if(!directory_add(bytes.backend_bytes, sizeof(DeviceDirectoryControl)) ||
       !directory_add(bytes.backend_bytes, sizeof(DeviceDirectoryStatus)) ||
       !directory_add(bytes.pinned_bytes, sizeof(DeviceDirectoryStatus)) ||
       !directory_add(bytes.host_control_bytes, bytes.lease_bytes) ||
       !directory_add(bytes.host_control_bytes, roster_bytes)) {return false;}
    // Requested element bytes only; allocator/event runtime overhead is extra.
    out = bytes; return true;
}
DeviceDirectoryMemory DeviceSelectedDirectory::memory() const
{
    const auto *directory = static_cast<const DirectoryImpl *>(impl_);
    return directory ? directory->bytes : DeviceDirectoryMemory{};
}
DeviceRegionCode DeviceSelectedDirectory::reserve(DeviceExecutionRef ref, NativeDirectoryAuthority authority, size_t capacity)
{
    auto *old = static_cast<DirectoryImpl *>(impl_);
    if(old && (old->inflight || old->readers() || old->active >= 0 || old->candidate >= 0)) {return DeviceRegionCode::Busy;}
    const auto *instance = region_execution(ref);
    if(!instance || !Kokkos::is_initialized() || Kokkos::is_finalized() || !authority.source_identity ||
       !authority.source_incarnation || !authority.retain || !authority.read || !authority.release) {
        return DeviceRegionCode::Invalid;
    }
    if(old && old->same_execution(ref) && same_directory_authority(old->authority, authority) &&
       capacity <= old->bytes.capacity) {return DeviceRegionCode::Ready;}
    DeviceDirectoryMemory bytes{};
    if(!device_directory_memory(capacity, bytes)) {return DeviceRegionCode::NeedsPreparation;}
    size_t host = bytes.host_control_bytes, device = bytes.backend_bytes;
    if(!directory_add(host, bytes.pinned_bytes)) {return DeviceRegionCode::NeedsPreparation;}
    if constexpr(std::is_same_v<RegionMemory, Kokkos::HostSpace>) {
        if(!directory_add(host, device)) {return DeviceRegionCode::NeedsPreparation;} device = 0;
    }
    if(!gizmo_tree_speculative_grow_fits(host, device)) {return DeviceRegionCode::NeedsPreparation;}
    DirectoryImpl *next = nullptr;
    bool submitted = false;
    try {
        next = new DirectoryImpl(*instance); next->authority = authority; next->bytes = bytes;
        for(auto &bank : next->banks) {
            bank.entries = DirectoryEntries(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mld_entries"), capacity);
            bank.staging = DirectoryStaging(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mld_stage"), capacity);
            bank.roster_copy = DirectoryRosterCopy(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mld_roster"), capacity);
            bank.selections = new DeviceSelectedLease[capacity];
        }
        next->control = DirectoryControl(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mld_control"));
        next->status = DirectoryStatus(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mld_status"));
        next->host_status = DirectoryPinnedStatus(Kokkos::view_alloc(Kokkos::WithoutInitializing, "mld_host"));
        if(next->completion.create()) {delete next; return DeviceRegionCode::NeedsPreparation;}
        next->event_created = true; submitted = true;
        if(capacity) {
            for(auto &bank : next->banks) {
                bank.staging(0) = {};
                Kokkos::deep_copy(next->exec,
                    Kokkos::subview(bank.entries, std::make_pair(size_t(0), size_t(1))),
                    Kokkos::subview(bank.staging, std::make_pair(size_t(0), size_t(1))));
            }
        }
        Kokkos::parallel_for("mld_init", selected_range(next->exec, 1), DirectoryInitialize{next->status, {}, {}, true});
        Kokkos::parallel_for("mld_check", selected_range(next->exec, 1), DirectoryValidate{next->status, {}});
        Kokkos::parallel_for("mld_finish", selected_range(next->exec, 1), DirectoryFinish{next->control, next->status, {}, {}, false, true});
        Kokkos::deep_copy(next->exec, next->host_status, next->status);
        if(next->completion.record(next->exec)) {throw std::runtime_error("directory preparation event record failed");}
        next->exec.fence("mld_prep");
    } catch(...) {
        if(next) {
            if(submitted) {
                try {next->exec.fence("mld_fail");}
                catch(...) {directory_integrity_failure("registry directory private idle preparation could not drain");}
            }
            delete next;
        }
        return DeviceRegionCode::NeedsPreparation;
    }
    next->last.complete = true; impl_ = next; delete old;
    return DeviceRegionCode::Ready;
}
DeviceRegionCode DeviceSelectedDirectory::build(DeviceExecutionRef ref, DeviceNativeView current)
{
    auto *directory = static_cast<DirectoryImpl *>(impl_);
    if(!directory) {return DeviceRegionCode::NeedsPreparation;}
    if(!directory->same_execution(ref)) {return DeviceRegionCode::Invalid;}
    if(directory->inflight || directory->readers() || directory->candidate >= 0) {return DeviceRegionCode::Busy;}
    if(generation_ == UINT64_MAX) {return DeviceRegionCode::Exhausted;}
    if(!current.control || current.expected.source_identity != directory->authority.source_identity ||
       !current.expected.schema || current.expected.layout_fingerprint != region_layout_fingerprint()) {return DeviceRegionCode::Invalid;}
    const int index = directory->active == 0 ? 1 : 0;
    auto &bank = directory->banks[index];
    uint64_t ticket = 0;
    auto code = directory->authority.retain(directory->authority.context, ticket);
    if(code != DeviceRegionCode::Ready) {return code;} // non-Ready owns no ticket
    if(!ticket) {return DeviceRegionCode::Invalid;}
    bank.ticket = ticket;
    auto reject = [&](DeviceRegionCode reason) {
        directory_drop_bank(*directory, index); return reason;
    };
    if(!directory->authority.read(directory->authority.context, ticket, bank.roster)) {return reject(DeviceRegionCode::Stale);}
    const auto &roster = bank.roster;
    if(roster.count > directory->bytes.capacity) {return reject(DeviceRegionCode::NeedsPreparation);}
    if(!directory_roster_span(roster) || !roster.generation || !roster.access_generation ||
       roster.source_identity != directory->authority.source_identity ||
       roster.source_incarnation != directory->authority.source_incarnation ||
       roster.foreground_instance != directory->exec.impl_instance_id() ||
       !valid_row_binding(roster.row_binding) ||
       !same_row_binding(roster.row_binding, current.expected.row_binding)) {return reject(DeviceRegionCode::Invalid);}
    for(size_t i = 0; i < roster.count; ++i) {
        const auto entry = roster.entries[i];
        bank.roster_copy(i) = entry;
        if(!entry.transaction || !entry.selection || !entry.selected_generation || !entry.capture_generation) {return reject(DeviceRegionCode::Invalid);}
        for(size_t j = 0; j < i; ++j) {
            const auto &prior = bank.roster_copy(j);
            if(entry.transaction == prior.transaction || entry.selection == prior.selection) {return reject(DeviceRegionCode::Invalid);}
        }
        code = entry.selection->acquire(bank.selections[i]);
        if(code != DeviceRegionCode::Ready) {return reject(code);}
        ++bank.acquired;
        const auto selected = bank.selections[i].view();
        const auto &s = selected.expected;
        if(!selected.control || s.flags != 1 || s.generation != entry.selected_generation ||
           s.capture_generation != entry.capture_generation || !s.capture_native_valid ||
           s.capture_native.schema != current.expected.schema ||
           s.capture_native.layout_fingerprint != current.expected.layout_fingerprint) {return reject(DeviceRegionCode::Stale);}
        bank.staging(i) = {entry.transaction, selected};
    }
    NativeDirectoryRoster reread{};
    if(!directory->authority.read(directory->authority.context, ticket, reread) ||
       !same_directory_roster(roster, reread)) {return reject(DeviceRegionCode::Stale);}
    for(size_t i = 0; i < roster.count; ++i) {
        if(!same_directory_entry(bank.roster_copy(i), reread.entries[i])) {return reject(DeviceRegionCode::Stale);}
    }
    bank.expected = {bank.entries.data(), roster.count, ++generation_, roster.source_identity, roster.source_incarnation,
        roster.generation, roster.access_generation, current.expected.schema, current.expected.layout_fingerprint, 1,
        roster.row_binding};
    bank.escaped = false;
    directory->candidate = index; directory->failed_candidate = false;
    directory->work = DirectoryWork::Build; directory->inflight = true;
    directory->last = {generation_, roster.generation, 0, roster.count, false, false};
    try {
        if(roster.count) {
            Kokkos::deep_copy(directory->exec,
                Kokkos::subview(bank.entries, std::make_pair(size_t(0), roster.count)),
                Kokkos::subview(bank.staging, std::make_pair(size_t(0), roster.count)));
        }
        Kokkos::parallel_for("mld_init", selected_range(directory->exec, 1), DirectoryInitialize{directory->status, bank.expected, current});
        Kokkos::parallel_for("mld_check", selected_range(directory->exec, std::max(size_t(1), roster.count)), DirectoryValidate{directory->status, bank.expected});
        Kokkos::parallel_for("mld_finish", selected_range(directory->exec, 1), DirectoryFinish{directory->control, directory->status, bank.expected, current});
        return directory_completion(*directory);
    } catch(...) {directory_integrity_failure("registry directory partial build enqueue failed");}
}
DeviceRegionCode DeviceSelectedDirectory::poll(DeviceDirectoryStatus &out)
{
    out = {};
    auto *directory = static_cast<DirectoryImpl *>(impl_);
    if(!directory) {return DeviceRegionCode::NeedsPreparation;}
    if(directory->inflight) {
        const int event = directory->completion.query();
        if(event == GIZMO_GPU_EVENT_NOT_READY) {out = directory->last; return DeviceRegionCode::Pending;}
        if(event != GIZMO_GPU_EVENT_COMPLETE) {directory_integrity_failure("registry directory own completion query failed");}
        const auto work = directory->work;
        directory->inflight = false; directory->work = DirectoryWork::None;
        if(work == DirectoryWork::Retire) {
            directory_drop_bank(*directory, directory->candidate);
            directory->candidate = -1; directory->failed_candidate = false;
        } else {
            const auto status = directory->host_status();
            const int index = work == DirectoryWork::Build ? directory->candidate : directory->active;
            if(index < 0) {directory_integrity_failure("registry directory lost completion bank");}
            const auto &expected = directory->banks[index].expected;
            if(!status.complete || status.generation != expected.generation || status.roster_generation != expected.roster_generation ||
               status.entries != (work == DirectoryWork::Build ? expected.count : 0) ||
               (work == DirectoryWork::Build && status.published != !status.faults) ||
               (work == DirectoryWork::Revoke && (status.faults || status.published))) {
                directory_integrity_failure("registry directory own completion receipt mismatch");
            }
            directory->last = status;
            if(work == DirectoryWork::Build && status.published) {
                if(directory->active >= 0) {directory_drop_bank(*directory, directory->active);}
                directory->active = index; directory->candidate = -1;
            } else if(work == DirectoryWork::Build) {directory->failed_candidate = true;}
            else {directory_drop_bank(*directory, index); directory->active = -1;}
        }
    }
    if(directory->failed_candidate) {
        const auto cleanup = directory_retire_candidate(*directory);
        if(cleanup == DeviceRegionCode::Pending) {out = directory->last; return cleanup;}
    }
    out = directory->last;
    return out.faults ? DeviceRegionCode::Invalid : DeviceRegionCode::Ready;
}
DeviceRegionCode DeviceSelectedDirectory::acquire(DeviceExecutionRef ref, DeviceDirectoryLease &lease)
{
    auto *directory = static_cast<DirectoryImpl *>(impl_);
    if(!directory) {return DeviceRegionCode::NeedsPreparation;}
    if(!directory->same_execution(ref)) {return DeviceRegionCode::Invalid;}
    if(lease.directory_) {return DeviceRegionCode::Busy;}
    const bool pending = directory->inflight && directory->work == DirectoryWork::Build;
    if(directory->inflight && !pending) {return DeviceRegionCode::Busy;}
    const int index = pending ? directory->candidate : directory->active;
    if(index < 0) {return DeviceRegionCode::NeedsPreparation;}
    auto &bank = directory->banks[index];
    if(bank.readers == size_t(-1)) {return DeviceRegionCode::Exhausted;}
    ++bank.readers; bank.escaped = true;
    lease.directory_ = this; lease.bank_ = size_t(index); lease.generation_ = bank.expected.generation;
    return DeviceRegionCode::Ready;
}
DeviceDirectoryView DeviceDirectoryLease::view() const
{
    const auto *directory = directory_ ? static_cast<const DirectoryImpl *>(directory_->impl_) : nullptr;
    if(!directory || bank_ > 1) {return {};}
    const auto &bank = directory->banks[bank_];
    if(!bank.readers || generation_ != bank.expected.generation) {return {};}
    return {directory->control.data(), bank.expected};
}
DeviceRegionCode DeviceDirectoryLease::release(const GizmoGpuEvent &completed)
{
    if(!directory_) {return DeviceRegionCode::Ready;}
    auto *directory = static_cast<DirectoryImpl *>(directory_->impl_);
    if(!directory || bank_ > 1) {return DeviceRegionCode::Invalid;}
    auto &bank = directory->banks[bank_];
    if(!bank.readers || generation_ != bank.expected.generation) {return DeviceRegionCode::Invalid;}
    const int event = completed.query();
    if(event == GIZMO_GPU_EVENT_NOT_READY) {return DeviceRegionCode::Pending;}
    if(event != GIZMO_GPU_EVENT_COMPLETE) {return DeviceRegionCode::IntegrityFault;} // caller event can be retried
    --bank.readers; directory_ = nullptr; generation_ = 0; bank_ = 0;
    return DeviceRegionCode::Ready;
}
DeviceDirectoryLease::~DeviceDirectoryLease()
{if(directory_) {std::terminate();}}
DeviceRegionCode DeviceSelectedDirectory::release()
{
    auto *directory = static_cast<DirectoryImpl *>(impl_);
    if(!directory) {return DeviceRegionCode::Ready;}
    if(directory->readers()) {return DeviceRegionCode::Busy;}
    if(directory->inflight) {return DeviceRegionCode::Pending;}
    if(directory->failed_candidate) {
        const auto cleanup = directory_retire_candidate(*directory);
        if(cleanup != DeviceRegionCode::Ready) {return cleanup;}
    }
    if(directory->active < 0) {return DeviceRegionCode::Ready;}
    directory->work = DirectoryWork::Revoke; directory->inflight = true;
    try {
        Kokkos::parallel_for("mld_close", selected_range(directory->exec, 1),
            DirectoryFinish{directory->control, directory->status, directory->banks[directory->active].expected, {}, true});
        return directory_completion(*directory);
    } catch(...) {directory_integrity_failure("registry directory partial revoke enqueue failed");}
}
DeviceRegionCode DeviceSelectedDirectory::reclaim()
{
    auto *directory = static_cast<DirectoryImpl *>(impl_);
    if(!directory) {return DeviceRegionCode::Ready;}
    if(directory->inflight || directory->readers() || directory->active >= 0 || directory->candidate >= 0) {return DeviceRegionCode::Busy;}
    if(!Kokkos::is_initialized() || Kokkos::is_finalized()) {return DeviceRegionCode::Invalid;}
    delete directory; impl_ = nullptr; return DeviceRegionCode::Ready;
}
DeviceSelectedDirectory::~DeviceSelectedDirectory()
{if(reclaim() != DeviceRegionCode::Ready) {std::terminate();}}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int ok = 1;

    size_t n_cat = 0;
    const Field *cat = fields(n_cat);
    if(!cat || n_cat == 0 || !find_field("Pos", Storage::Particle) ||
       !find_field("InternalEnergy", Storage::Cell) ||
       !find_field("ConditionNumber", Storage::Cell) ||
       !find_field("FaceClosureError", Storage::Cell) ||
       !find_field("NV_T", Storage::Cell) ||
       !find_field("NumNgb", Storage::Particle) ||
       !find_field("DrkernNgbFactor", Storage::Particle)) {
        ok = 0;
    }
    if(!is_native_work_counter("GravWork", Storage::Particle) ||
       !is_native_work_counter("HydroWorkEstimate", Storage::Cell) ||
       is_native_work_counter("GravWork", Storage::Cell) ||
       is_native_work_counter("dp", Storage::Particle) ||
       is_native_work_counter("InternalEnergy", Storage::Cell) ||
       is_native_work_counter(nullptr, Storage::Particle)) {
        ok = 0;
    }

    /* Full-row capture + restore verifying:
     *  (1) Physics fields in P[] and CellP[] restore bit-identically.
     *  (2) Excluded native fields (TimeBin, wakeup, GravWork, MinGravWorkBin,
     *      HydroWorkEstimate, MinHydroWorkBin, SwallowID, MetalExchangeNumPairs) are preserved.
     *  (3) Defense-in-depth live zero-mass retirement veto rejects prepare_restore(). */
    std::vector<particle_data> p_live(3);
    std::vector<gas_cell_data> c_live(3);
    std::memset(p_live.data(), 0, p_live.size() * sizeof(particle_data));
    std::memset(c_live.data(), 0, c_live.size() * sizeof(gas_cell_data));

    for(int i = 0; i < 3; ++i) {
        p_live[(size_t)i].ID = (MyIDType)(1000 + rank * 10 + i);
        p_live[(size_t)i].ID_child_number = 0;
        p_live[(size_t)i].ID_generation = 0;
        p_live[(size_t)i].Type = (i < 2) ? 0 : 4;
        p_live[(size_t)i].TimeBin = 10 + i;
        p_live[(size_t)i].Mass = 1.5 + 0.25 * i;
        p_live[(size_t)i].Pos[0] = 0.1 * (i + 1);
        p_live[(size_t)i].Vel[1] = -2.0 * (i + 1);
        p_live[(size_t)i].dp[0]  = 0.5 * (i + 1);
        p_live[(size_t)i].vel_of_nearest_special[0] = 0.75 * (i + 1); /* uncatalogued physics field */
        p_live[(size_t)i].GravWork = 7.0f + (float)i;
        p_live[(size_t)i].MinGravWorkBin = 12;
        p_live[(size_t)i].wakeup = 0;
        if(i < 2) {
            c_live[(size_t)i].Mass = p_live[(size_t)i].Mass;
            c_live[(size_t)i].InternalEnergy = 0.42 + 0.1 * i;
            c_live[(size_t)i].Density = 3.14;
            c_live[(size_t)i].HydroWorkEstimate = 11.0f + (float)i;
            c_live[(size_t)i].MinHydroWorkBin = 9;
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
            c_live[(size_t)i].MetalExchangeNumPairs = 4;
#endif
        }
    }

    MlParticleKey keys[2] = {
        {uint64_t(p_live[0].ID), 0, 0},
        {uint64_t(p_live[2].ID), 0, 0}
    };
    int rows[2] = {0, 2};
    OwnedArrays owned{p_live.data(), p_live.size(), c_live.data(), c_live.size()};
    Members mem{keys, rows, 2};
    ByteCounts bc{};
    if(!required_bytes(2, 1, bc)) {ok = 0;}
    std::vector<std::byte> p_buf(bc.particles), c_buf(bc.cells);
    std::vector<size_t> ws_buf(bc.validation_entries);
    CaptureBuffers cbuf{p_buf.data(), p_buf.size(), c_buf.data(), c_buf.size()};
    ValidationWorkspace ws{ws_buf.data(), ws_buf.size()};
    Snapshot snap{};
    // Native partial accretion can publish these distinct positive fields.
    c_live[0].Mass = 0.5 * p_live[0].Mass;
    if(!capture(owned, mem, cbuf, ws, snap) || snap.count != 2 || snap.gas_count != 1) {ok = 0;}
    const auto orig_c0_mass = c_live[0].Mass;

    const auto orig_p0_pos0 = p_live[0].Pos[0];
    const auto orig_p0_vel1 = p_live[0].Vel[1];
    const auto orig_p2_pos0 = p_live[2].Pos[0];
    const auto orig_p0_vns0 = p_live[0].vel_of_nearest_special[0];
    const auto orig_c0_u    = c_live[0].InternalEnergy;
    const auto orig_c0_rho  = c_live[0].Density;

    /* Mutate both physics fields (incl. uncatalogued vel_of_nearest_special) and excluded native fields. */
    p_live[0].Pos[0] = 99.0;
    p_live[0].Vel[1] = 88.0;
    p_live[0].dp[0]  = 123.0;
    p_live[0].vel_of_nearest_special[0] = -99.0;
    p_live[0].TimeBin = 22;
    p_live[0].wakeup = 1;
    p_live[0].GravWork = 55.0f;
    p_live[0].MinGravWorkBin = 5;
    c_live[0].InternalEnergy = 77.0;
    c_live[0].HydroWorkEstimate = 99.0f;
    c_live[0].MinHydroWorkBin = 4;
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    c_live[0].MetalExchangeNumPairs = 17;
#endif
    p_live[2].Pos[0] = -42.0;

    /* Negative control 1: FullPhysics + CellRestore::Preserve with gas present MUST fail. */
    {
        RestoreFields rf_bad{};
        rf_bad.particle_mode = ParticleRestore::FullPhysics;
        rf_bad.cells = CellRestore::Preserve;
        PreparedRestore prep_bad{};
        if(prepare_restore(owned, mem, snap, rf_bad, ws, prep_bad)) {ok = 0;}
    }

    /* Negative control 2: duplicate member key MUST fail capture(). */
    {
        MlParticleKey dup_k[2] = {keys[0], keys[0]};
        int dup_r[2] = {0, 0};
        Members dup_m{dup_k, dup_r, 2};
        Snapshot dup_s{};
        if(capture(owned, dup_m, cbuf, ws, dup_s)) {ok = 0;}
    }

    /* Negative control 3: live mass dropped to zero -> prepare_restore MUST fail. */
    const auto saved_m0 = p_live[0].Mass;
    p_live[0].Mass = 0.0;
    RestoreFields rf{};
    rf.particle_mode = ParticleRestore::FullPhysics;
    rf.cells = CellRestore::Physics;
    PreparedRestore prep{};
    if(prepare_restore(owned, mem, snap, rf, ws, prep)) {ok = 0;}
    p_live[0].Mass = saved_m0;

    /* Restore each native mass independently, never repair their difference. */
    c_live[0].Mass = 0.75 * saved_m0;
    if(!prepare_restore(owned, mem, snap, rf, ws, prep) || !prep.apply()) {ok = 0;}
    if(p_live[0].Pos[0] != orig_p0_pos0 || p_live[0].Vel[1] != orig_p0_vel1 || p_live[2].Pos[0] != orig_p2_pos0 ||
       p_live[0].vel_of_nearest_special[0] != orig_p0_vns0 ||
       c_live[0].InternalEnergy != orig_c0_u || c_live[0].Density != orig_c0_rho ||
       c_live[0].Mass != orig_c0_mass || p_live[0].Mass != saved_m0) {ok = 0;}
    if(p_live[0].dp[0] != 123.0 ||
       p_live[0].TimeBin != 22 || p_live[0].wakeup != 1 || p_live[0].GravWork != 55.0f ||
       p_live[0].MinGravWorkBin != 5 || c_live[0].HydroWorkEstimate != 99.0f ||
       c_live[0].MinHydroWorkBin != 4) {ok = 0;}
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    if(c_live[0].MetalExchangeNumPairs != 17) {ok = 0;}
#endif
    /* One-shot guard: second apply() must fail. */
    if(prep.apply()) {ok = 0;}

    /* SelectedFields mode test (restore Pos only on non-gas/gas while Preserve keeps CellP). */
    const Field *f_pos = find_field("Pos", Storage::Particle);
    if(!f_pos) {ok = 0;}
    else {
        const size_t pos_idx = (size_t)(f_pos - cat);
        p_live[0].Pos[0] = 777.0;
        p_live[0].Vel[1] = 888.0;
        RestoreFields rf_sel{};
        rf_sel.particle_mode = ParticleRestore::SelectedFields;
        rf_sel.particle_indices = &pos_idx;
        rf_sel.particle_count = 1;
        rf_sel.cells = CellRestore::Preserve;
        PreparedRestore prep_sel{};
        if(prep_sel.reserve_selection(n_cat) != SelectionStatus::Ready) {ok = 0;}
        if(!prepare_restore(owned, mem, snap, rf_sel, ws, prep_sel) || !prep_sel.apply() ||
           p_live[0].Pos[0] != orig_p0_pos0 || p_live[0].Vel[1] != 888.0) {ok = 0;}
    }

    // Distinct prepared selections retain private lists until their one-shot apply.
    const Field *f_vel = find_field("Vel", Storage::Particle);
    const Field *f_dp = find_field("dp", Storage::Particle);
    if(!f_pos || !f_vel || !f_dp) {ok = 0;}
    else {
        size_t pos_idx = size_t(f_pos - cat), vel_idx = size_t(f_vel - cat);
        const size_t dp_idx = size_t(f_dp - cat);
        PreparedRestore pos_plan, vel_plan, small_plan;
        if(pos_plan.reserve_selection(n_cat) != SelectionStatus::Ready ||
           vel_plan.reserve_selection(n_cat) != SelectionStatus::Ready ||
           small_plan.reserve_selection(1) != SelectionStatus::Ready) {ok = 0;}
        RestoreFields pos_fields{ParticleRestore::SelectedFields, &pos_idx, 1, CellRestore::Preserve};
        RestoreFields vel_fields{ParticleRestore::SelectedFields, &vel_idx, 1, CellRestore::Preserve};
        p_live[0].Pos[0] = 111.0; p_live[0].Vel[1] = 222.0;
        if(!prepare_restore(owned, mem, snap, pos_fields, ws, pos_plan) ||
           !prepare_restore(owned, mem, snap, vel_fields, ws, vel_plan)) {ok = 0;}
        pos_idx = n_cat; vel_idx = dp_idx;
        if(pos_plan.reserve_selection(std::numeric_limits<size_t>::max()) != SelectionStatus::Busy ||
           !pos_plan.apply() || p_live[0].Pos[0] != orig_p0_pos0 || p_live[0].Vel[1] != 222.0 ||
           !vel_plan.apply() || p_live[0].Vel[1] != orig_p0_vel1) {ok = 0;}
        size_t two_fields[] = {size_t(f_pos - cat), size_t(f_vel - cat)};
        RestoreFields pair{ParticleRestore::SelectedFields, two_fields, 2, CellRestore::Preserve};
        if(prepare_restore(owned, mem, snap, pair, ws, small_plan) ||
           small_plan.selection_status() != SelectionStatus::NeedsPreparation || small_plan.apply()) {ok = 0;}
        two_fields[1] = two_fields[0];
        if(prepare_restore(owned, mem, snap, pair, ws, pos_plan) ||
           pos_plan.selection_status() != SelectionStatus::Invalid || pos_plan.apply()) {ok = 0;}
        RestoreFields native_field{ParticleRestore::SelectedFields, &dp_idx, 1, CellRestore::Preserve};
        if(prepare_restore(owned, mem, snap, native_field, ws, pos_plan) || pos_plan.apply() ||
           p_live[0].dp[0] != 123.0) {ok = 0;}
        pos_idx = size_t(f_pos - cat);
        if(!prepare_restore(owned, mem, snap, pos_fields, ws, pos_plan)) {ok = 0;}
        pos_plan.cancel();
        if(pos_plan.apply() || !prepare_restore(owned, mem, snap, pos_fields, ws, pos_plan) ||
           !pos_plan.apply()) {ok = 0;}
    }

    int cap_tb = -1, cap_wk = -1;
    if(!captured_timebin(snap, 0, cap_tb) || cap_tb != 10 ||
       !captured_wakeup(snap, 0, cap_wk) || cap_wk != 0) {ok = 0;}

    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {
        std::printf("ML_STATE_REGISTRY_UNIT ok=%d fields=%zu\n", all_ok, n_cat);
        std::fflush(stdout);
    }
    return all_ok == 1;
}
#endif /* ML_ENGINE_ENABLE_SELF_TESTS */

} // namespace ml_state

#endif /* ML_NEURAL_POTENTIAL */
