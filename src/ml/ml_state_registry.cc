#include "ml_state_registry.h"
#include "../declarations/allvars.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_deploy_engine.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

namespace ml_state {
namespace {

template<class T>
constexpr size_t element_count = sizeof(T) / sizeof(std::remove_all_extents_t<T>);

#define STATE_FIELD(type, column, member, units, category, scale, clock)                       \
    {#member, units, Storage::column, Role::category, Scaling::scale, clock,                   \
     offsetof(type, member), sizeof(std::remove_all_extents_t<decltype(type::member)>),         \
     element_count<decltype(type::member)>}
#define P_FIELD(...) STATE_FIELD(particle_data, Particle, __VA_ARGS__)
#define C_FIELD(...) STATE_FIELD(gas_cell_data, Cell, __VA_ARGS__)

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
    // For gas this is the native mirror of the authoritative Cell mass.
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
#ifdef METALS
    P_FIELD(Metallicity, "native composition fractions and passive scalars", Primary, Intensive, "current composition"),
#endif
#ifdef GALSF
    P_FIELD(StellarAge, "simulation time or scale factor", Primary, Intensive, "formation event"),
#endif
#ifdef SINK_PARTICLES
    P_FIELD(SwallowID, "identifier", Pending, Discrete, "pending sink event"),
    P_FIELD(Sink_Mass, "mass", Primary, Extensive, "current sink state"),
    P_FIELD(Sink_Formation_Mass, "mass", Primary, Extensive, "formation event"),
    P_FIELD(Sink_Mdot, "mass per time", Rebuildable, Extensive, "last sink evaluation"),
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
#endif
    C_FIELD(Mass, "mass", Primary, Extensive, "current gas state"),
    C_FIELD(Density, "native density", Rebuildable, Intensive, "density evaluation or drift"),
    C_FIELD(Pressure, "native pressure", Rebuildable, Intensive, "equation-of-state evaluation"),
    C_FIELD(InternalEnergy, "energy per mass", Primary, Intensive, "last thermal update"),
    C_FIELD(InternalEnergyPred, "energy per mass", Predicted, Intensive, "prediction time"),
    C_FIELD(DtInternalEnergy, "energy per mass per time", Pending, Intensive, "hydro source interval"),
    C_FIELD(VelPred, "native velocity", Predicted, Intensive, "prediction time"),
    C_FIELD(HydroAccel, "acceleration", Rebuildable, Intensive, "last hydro force evaluation"),
    C_FIELD(MaxSignalVel, "velocity", Clock, Intensive, "retained signal speed after hydro or active feedback"),
    C_FIELD(ConditionNumber, "dimensionless", Rebuildable, Intensive, "density evaluation"),
    C_FIELD(FaceClosureError, "native closure measure", Rebuildable, Intensive, "last hydro force evaluation"),
    C_FIELD(NV_T, "native moment matrix", Rebuildable, Intensive, "density evaluation"),
    C_FIELD(NV_T_face_weights, "native face weights", Rebuildable, Intensive, "geometry evaluation"),
#ifdef HYDRO_VOLUME_CORRECTIONS
    C_FIELD(Volume_0, "native volume", Rebuildable, Extensive, "volume correction"),
    C_FIELD(Volume_1, "native volume", Rebuildable, Extensive, "volume correction"),
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    C_FIELD(MassTrue, "mass", Primary, Extensive, "last mass kick"),
    C_FIELD(dMass, "mass", Pending, Extensive, "pending hydrodynamic transfer"),
    C_FIELD(DtMass, "mass per time", Pending, Extensive, "hydro source interval"),
#endif
#if defined(TURB_DIFF_METALS) || (defined(METALS) && defined(HYDRO_MESHLESS_FINITE_VOLUME))
    C_FIELD(Dyield, "extensive species exchange by slot", Pending, Extensive, "pending composition update"),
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
#if defined(COOLING) && defined(EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS)
    C_FIELD(u_anchor, "energy per mass", Primary, Intensive, "thermal anchor"),
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    C_FIELD(MolecularMassFraction, "mass fraction", Primary, Intensive, "chemistry update"),
#endif
#if defined(RT_INFRARED) && defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    C_FIELD(InternalEnergy_FromIR_Pending, "energy per mass", Pending, Intensive, "pending IR heating"),
#endif
#ifdef MAGNETIC
    C_FIELD(B, "native magnetic field times cell volume", Primary, Extensive, "last magnetic update"),
    C_FIELD(BPred, "native magnetic field times cell volume", Predicted, Extensive, "prediction time"),
    C_FIELD(DtB, "native magnetic volume integral per time", Pending, Extensive, "hydro source interval"),
#endif
#ifdef COSMIC_RAY_FLUID
    C_FIELD(CosmicRayEnergy, "energy per bin", Primary, Extensive, "last transport update"),
    C_FIELD(CosmicRayEnergyPred, "energy per bin", Predicted, Extensive, "prediction time"),
    C_FIELD(DtCosmicRayEnergy, "energy per bin per time", Pending, Extensive, "transport source interval"),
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
    // Both the transport and gravity estimates store flux density integrated over the cell volume.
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
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
#ifdef COOLING
    C_FIELD(Rad_Flux_UV, "code incident flux or shielded Habing flux", Rebuildable, Intensive, "tree, shielding and optional local HII updates"),
    C_FIELD(Rad_Flux_EUV, "code incident flux or shielded Habing flux", Rebuildable, Intensive, "tree, shielding and optional local HII updates"),
#else
    C_FIELD(Rad_Flux_UV, "code tree flux with optional local HII increment", Rebuildable, Intensive, "tree and optional local HII updates"),
    C_FIELD(Rad_Flux_EUV, "code tree flux with optional local HII increment", Rebuildable, Intensive, "tree and optional local HII updates"),
#endif
#endif
#ifdef SINK_COMPTON_HEATING
    C_FIELD(Rad_Flux_AGN, "code incident energy flux", Rebuildable, Intensive, "last gravity tree evaluation"),
#endif
#ifdef SINK_PARTICLES
#if defined(SINK_SWALLOWGAS) && !defined(SINK_GRAVCAPTURE_GAS)
    P_FIELD(Sink_AccretionDeficit, "mass", Pending, Extensive, "continuous inflow minus discrete catch-up"),
#endif
#ifdef SINK_FOLLOW_ACCRETED_ANGMOM
    P_FIELD(Sink_Specific_AngMom, "sink angular momentum per mass or initialized unit direction", Primary, Intensive, "current sink or stellar state"),
#endif
#endif
#ifdef MAGNETIC
    C_FIELD(BField_prerefinement, "native magnetic field", Pending, Intensive, "before volume remap"),
#ifdef DIVBCLEANING_DEDNER
    C_FIELD(Phi, "mass-weighted cleaning scalar", Primary, Extensive, "last cleaning kick"),
    C_FIELD(PhiPred, "mass-weighted cleaning scalar", Predicted, Extensive, "prediction time"),
    C_FIELD(DtPhi, "mass-weighted cleaning scalar per time", Pending, Extensive, "hydro source interval"),
    C_FIELD(DtB_PhiCorr, "native magnetic volume integral per time", Rebuildable, Extensive, "raw correction folded into DtB at finalization"),
#endif
#endif
    C_FIELD(recent_refinement_flag, "refinement status", Pending, Discrete, "awaiting density finalization"),
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    C_FIELD(CoolingIsOperatorSplitThisTimestep, "cooling integration mode", Primary, Discrete, "persistent mode used by kicks and cooling"),
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    C_FIELD(MolecularMassFraction_perNeutralH, "fraction of neutral hydrogen in molecules", Primary, Intensive, "last explicit molecular chemistry update"),
#endif
#if defined(RADTRANSFER) && defined(RT_INFRARED)
    C_FIELD(Dust_Temperature, "kelvin", Primary, Intensive, "last accepted dust equilibrium"),
#if defined(COOLING)
    C_FIELD(Radiation_Temperature_CoolingWeighted, "kelvin", Rebuildable, Intensive, "computed and consumed in the cooling call"),
#endif
#elif defined(GALSF_ISMDUSTCHEM_MODEL) && !defined(RADTRANSFER) && !defined(RT_INFRARED) && (defined(OUTPUT_DUST_TEMPERATURE) && (GALSF_FB_FIRE_STELLAREVOLUTION > 2))
    C_FIELD(Dust_Temperature, "kelvin", Rebuildable, Intensive, "diagnostic dust equilibrium evaluation"),
#endif
#if defined(RADTRANSFER) && (defined(COOLING) || defined(RT_INFRARED))
    C_FIELD(Lambda_RadiativeCooling_toRHDBins, "erg cm^3 per second by radiation bin", Rebuildable, Intensive, "computed and consumed in the cooling call"),
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    C_FIELD(GravWorkTerm, "native length per time", Pending, Intensive, "mass-flux gravity work coefficient from the last hydro force evaluation"),
    C_FIELD(ParticleVel, "native mesh velocity", Primary, Intensive, "mesh motion updated by density, gradients and kicks"),
#endif
#if defined(EVALPOTENTIAL) || defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL)
    P_FIELD(Potential, "native specific gravitational potential", Rebuildable, Intensive, "last gravity evaluation and subsequent updates"),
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
};

#undef C_FIELD
#undef P_FIELD
#undef STATE_FIELD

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

uint64_t layout_identity()
{
    static const uint64_t id = [] {
        const size_t sizes[] = {sizeof(particle_data), sizeof(gas_cell_data), wakeup_offset};
        uint64_t h = ml_fnv1a64_bytes(sizes, sizeof(sizes));
        for(const Field &field : catalogue) {
            h = ml_fnv1a64_bytes(field.name, std::strlen(field.name) + 1, h);
            const size_t extent[] = {
                static_cast<size_t>(field.storage), field.offset, field.element_bytes, field.elements};
            h = ml_fnv1a64_bytes(extent, sizeof(extent), h);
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

/* Confirm full-key uniqueness when the bounded hash table clusters. The
 * workspace already holds two indices per member. Sorting each of the 24
 * fixed-width digits keeps this validation linear and independent of particle
 * array size, without touching any snapshot or live particle storage. */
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
    if(members.count == 0) {return true;}
    ByteCounts bytes;
    if(!required_bytes(members.count, 0, bytes) || !arrays.particles || !members.keys ||
       !members.rows || !workspace.entries || workspace.capacity < bytes.validation_entries) {
        return false;
    }

    const size_t slots = bytes.validation_entries;
    std::fill_n(workspace.entries, slots, size_t{0});
    bool hash_clustered = false;
    for(size_t k = 0; k < members.count; ++k) {
        const int row = members.rows[k];
        if(row < 0 || size_t(row) >= arrays.num_owned) {return false;}
        const particle_data &particle = arrays.particles[row];
        const MlParticleKey &key = members.keys[k];
        if(live_key(particle) != key) {return false;}
        if(particle.Type == 0) {
            if(!arrays.cells || size_t(row) >= arrays.cell_slots) {return false;}
            ++num_gas;
        }
        if(hash_clustered) {continue;}
        /* Reuse Engine 2's key mixer and probe bound for the usual path. A
         * cluster is not a duplicate; validate all keys before range writes. */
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
           (bytes.particles == 0 || snapshot.particles) && (bytes.cells == 0 || snapshot.cells);
}

bool valid_selection(const RestoreFields &selection, size_t num_gas)
{
    if((selection.particle_count && !selection.particle_indices) ||
       selection.particle_count > field_count) {return false;}
    bool seen[field_count]{};
    bool restores_mass = false;
    for(size_t k = 0; k < selection.particle_count; ++k) {
        const size_t index = selection.particle_indices[k];
        if(index >= field_count || seen[index]) {return false;}
        const Field &field = catalogue[index];
        if(field.storage != Storage::Particle || field.role == Role::Identity ||
           field.offset == wakeup_offset || field.offset == timebin_offset) {return false;}
        restores_mass |= field.offset == offsetof(particle_data, Mass);
        seen[index] = true;
    }
    return num_gas == 0 || restores_mass == (selection.cells == CellRestore::Physics);
}

void restore_cell(gas_cell_data &cell, const std::byte *source)
{
    // These counters track live work for domain decomposition.
    constexpr size_t work_begin = offsetof(gas_cell_data, HydroWorkEstimate);
    constexpr size_t work_end = offsetof(gas_cell_data, MinHydroWorkBin) +
                                sizeof(gas_cell_data::MinHydroWorkBin);
    static_assert(work_begin + sizeof(gas_cell_data::HydroWorkEstimate) ==
                  offsetof(gas_cell_data, MinHydroWorkBin));
    auto *target = reinterpret_cast<std::byte *>(&cell);
    std::memcpy(target, source, work_begin);
    std::memcpy(target + work_end, source + work_end, sizeof(cell) - work_end);
}

} // namespace

const Field *fields(size_t &count)
{
    count = field_count;
    return catalogue;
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
       (bytes.particles && !buffers.particles) || (bytes.cells && !buffers.cells)) {
        return false;
    }

    auto *particle_bytes = static_cast<std::byte *>(buffers.particles);
    auto *cell_bytes = static_cast<std::byte *>(buffers.cells);
    for(size_t k = 0; k < members.count; ++k) {
        const int row = members.rows[k];
        const particle_data &p = arrays.particles[row];
        std::memcpy(particle_bytes, &p, sizeof(p));
        particle_bytes += sizeof(p);
        if(p.Type == 0) {
            std::memcpy(cell_bytes, arrays.cells + row, sizeof(gas_cell_data));
            cell_bytes += sizeof(gas_cell_data);
        }
    }
    snapshot = {buffers.particles, buffers.cells, bytes, members.count, num_gas, layout_identity()};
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

bool prepare_restore(const OwnedArrays &arrays, const Members &members, const Snapshot &snapshot,
                     const RestoreFields &fields,
                     const ValidationWorkspace &workspace, PreparedRestore &prepared)
{
    prepared.clear();
    static_assert(field_count <= PreparedRestore::max_fields);
    size_t num_gas = 0;
    if(!valid_snapshot(snapshot) || members.count != snapshot.count ||
       !validate_members(arrays, members, workspace, num_gas) ||
       num_gas != snapshot.gas_count || !valid_selection(fields, num_gas)) {
        return false;
    }

    const bool restore_cells = fields.cells == CellRestore::Physics;
    const auto *cursor = static_cast<const std::byte *>(snapshot.particles);
    const auto *cell = static_cast<const std::byte *>(snapshot.cells);
    for(size_t k = 0; k < members.count; ++k) {
        const auto type = read_field<decltype(particle_data::Type)>(
            cursor, offsetof(particle_data, Type));
        if(type != arrays.particles[members.rows[k]].Type || captured_key(cursor) != members.keys[k]) {
            return false;
        }
        if(restore_cells && type == 0) {
            const auto mass = read_field<decltype(particle_data::Mass)>(cursor, offsetof(particle_data, Mass));
            const auto gas_mass = read_field<decltype(gas_cell_data::Mass)>(cell, offsetof(gas_cell_data, Mass));
            if(mass != gas_mass) {return false;}
            cell += sizeof(gas_cell_data);
        }
        cursor += sizeof(particle_data);
    }
    prepared.arrays_ = arrays;
    prepared.rows_ = members.rows;
    prepared.snapshot_ = snapshot;
    for(size_t f = 0; f < fields.particle_count; ++f) {
        prepared.fields_[f] = static_cast<uint8_t>(fields.particle_indices[f]);
    }
    prepared.field_count_ = fields.particle_count;
    prepared.restore_cells_ = restore_cells;
    prepared.ready_ = true;
    return true;
}

void PreparedRestore::clear()
{
    ready_ = false;
    arrays_ = {};
    rows_ = nullptr;
    snapshot_ = {};
    field_count_ = 0;
    restore_cells_ = false;
}

bool PreparedRestore::apply()
{
    if(!ready_) {return false;}
    const auto *particle_bytes = static_cast<const std::byte *>(snapshot_.particles);
    const auto *cell_bytes = static_cast<const std::byte *>(snapshot_.cells);
    for(size_t k = 0; k < snapshot_.count; ++k) {
        const int row = rows_[k];
        auto &particle = arrays_.particles[row];
        auto *target = reinterpret_cast<std::byte *>(&particle);
        for(size_t f = 0; f < field_count_; ++f) {
            const Field &field = catalogue[fields_[f]];
            std::memcpy(target + field.offset, particle_bytes + field.offset, field.element_bytes * field.elements);
        }
        if(restore_cells_ && read_field<decltype(particle_data::Type)>(
                                  particle_bytes, offsetof(particle_data, Type)) == 0) {
            restore_cell(arrays_.cells[row], cell_bytes);
            cell_bytes += sizeof(gas_cell_data);
        }
        particle_bytes += sizeof(particle);
    }
    clear();
    return true;
}

} // namespace ml_state

#endif
