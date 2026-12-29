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
#include <type_traits>
#include <utility>
#include <vector>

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
                      const ValidationWorkspace &workspace, size_t &num_gas,
                      bool require_mass_coherence)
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
            if(require_mass_coherence && particle.Mass != arrays.cells[row].Mass) {return false;}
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
    if(!validate_members(arrays, members, workspace, num_gas, true) ||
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
       !validate_members(arrays, members, workspace, num_gas, false) ||
       num_gas != snapshot.gas_count) {
        return false;
    }

    const bool restore_cells = fields.cells == CellRestore::Physics;
    size_t required_cell_slots = 0;
    const auto *cursor = static_cast<const std::byte *>(snapshot.particles);
    const auto *cell = static_cast<const std::byte *>(snapshot.cells);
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
            const auto gas_mass = read_field<decltype(gas_cell_data::Mass)>(
                cell, offsetof(gas_cell_data, Mass));
            if(cap_mass != gas_mass) {return false;}
            cell += sizeof(gas_cell_data);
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
    c_live[0].Mass = 0.5 * p_live[0].Mass;
    if(capture(owned, mem, cbuf, ws, snap) || snap.layout != 0 ||
       std::any_of(p_buf.begin(), p_buf.end(), [](std::byte b) {return b != std::byte{0};}) ||
       std::any_of(c_buf.begin(), c_buf.end(), [](std::byte b) {return b != std::byte{0};})) {ok = 0;}
    c_live[0].Mass = p_live[0].Mass;
    if(!capture(owned, mem, cbuf, ws, snap) || snap.count != 2 || snap.gas_count != 1) {ok = 0;}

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

    /* Restore the coherent image even if the live gas mirror now differs. */
    c_live[0].Mass = 0.5 * saved_m0;
    if(!prepare_restore(owned, mem, snap, rf, ws, prep) || !prep.apply()) {ok = 0;}
    if(p_live[0].Pos[0] != orig_p0_pos0 || p_live[0].Vel[1] != orig_p0_vel1 || p_live[2].Pos[0] != orig_p2_pos0 ||
       p_live[0].vel_of_nearest_special[0] != orig_p0_vns0 ||
       c_live[0].InternalEnergy != orig_c0_u || c_live[0].Density != orig_c0_rho ||
       c_live[0].Mass != saved_m0 || p_live[0].Mass != saved_m0) {ok = 0;}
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
