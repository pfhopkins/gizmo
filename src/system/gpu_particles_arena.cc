/* gpu_particles_arena.cc
 *
 * See gpu_particles_arena.h for design notes.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstddef>
#include <exception>
#include <new>
#include <string>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>   /* particle placement and non-pooled MPI wire allocations */
#elif defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>      /* cudaMemAdvise, for the particle-storage placement policy below */
#endif

/* GPU All mirror: must precede allvars.h so nvc++ sees `All` (=All_dev) when it
 * eagerly parses templates in declarations/allvars.h that reference it. Matches
 * the include order in hydro/density_gpu.cc and other GPU TUs. */
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../declarations/lifecycle_counters.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../declarations/gpu_error_check.h"
#include "gpu_particles_arena.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../gravity/forcetree.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../mesh/ghost_writeback.h"
#ifdef TRANSPORT_SUBCYCLE
#include "../core/transport_subcycle.h"
#endif


#include <memory>

namespace particle_arena {
namespace {

struct Member {
    FieldGroup group;
    Record record;
    size_t offset, bytes;
};

#define MEMBER(group, record, type, member) {group, Record::record, offsetof(type, member), sizeof(type::member)}
#define PMEMBER(group, member) MEMBER(group, Particle, particle_data, member)
#define CMEMBER(group, member) MEMBER(group, Cell, gas_cell_data, member)
constexpr Member members[] = {
    PMEMBER(FG_GEOM, Pos), PMEMBER(FG_GEOM, Vel), PMEMBER(FG_GEOM, Mass),
    PMEMBER(FG_GEOM, ID), PMEMBER(FG_GEOM, ID_child_number), PMEMBER(FG_GEOM, ID_generation),
    PMEMBER(FG_GEOM, Type), PMEMBER(FG_GEOM, KernelRadius),
    PMEMBER(FG_GEOM, ForceSoftening), PMEMBER(FG_GEOM, OldAcc), PMEMBER(FG_GEOM, OldAcc_LatestWalk),
    PMEMBER(FG_GEOM, Particle_DivVel), PMEMBER(FG_GEOM, GravAccel), PMEMBER(FG_GEOM, dp),
    PMEMBER(FG_GEOM, acc_of_nearest_special),
#ifdef STELLAR_DILATION_LOCAL_FRAME
    PMEMBER(FG_GEOM, StellarDilationCandidate), PMEMBER(FG_GEOM, StellarDilationRadius),
    PMEMBER(FG_GEOM, StellarDilationCharAccel), PMEMBER(FG_GEOM, StellarDilationBoundWeight),
#endif
    CMEMBER(FG_GEOM, Mass), CMEMBER(FG_GEOM, VelPred),
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && (HYDRO_FIX_MESH_MOTION >= 5)
    CMEMBER(FG_GEOM, ParticleVel),
#endif
#ifdef PMGRID
    PMEMBER(FG_GEOM, GravPM),
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
    PMEMBER(FG_GEOM, AGS_KernelRadius),
#endif
#if defined(TIDAL_TIMESTEP_CRITERION) || defined(ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION)
    PMEMBER(FG_TIDAL, tidal_tensorps),
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    PMEMBER(FG_TIDAL, tidal_zeta), PMEMBER(FG_TIDAL, tidal_tensor_mag_prev),
    PMEMBER(FG_TIDAL, tidal_tensor_frac_change), PMEMBER(FG_TIDAL, tidal_tensorps_prevstep),
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    PMEMBER(FG_TIDAL, tdyn_step_for_treeforce), PMEMBER(FG_TIDAL, time_since_last_treeforce),
#endif
    PMEMBER(FG_TIMEBIN, TimeBin), PMEMBER(FG_TIMEBIN, Ti_current),
    PMEMBER(FG_TIMEBIN, Ti_begstep), PMEMBER(FG_TIMEBIN, dt_step), PMEMBER(FG_TIMEBIN, wakeup),
    PMEMBER(FG_TIMEBIN, GravWork), PMEMBER(FG_TIMEBIN, MinGravWorkBin),
    CMEMBER(FG_TIMEBIN, HydroWorkEstimate), CMEMBER(FG_TIMEBIN, MinHydroWorkBin),
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    PMEMBER(FG_TIMEBIN, TimestepDilationFactor),
#endif
#ifdef TRANSPORT_SUBCYCLE
    CMEMBER(FG_TIMEBIN, Transport_Dt_Subcycle),
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    CMEMBER(FG_TIMEBIN, LastSubcycleWork),
#ifdef RT_INFRARED
    CMEMBER(FG_TIMEBIN, KickStiffnessHint),
#endif
#endif
#ifdef SUPER_TIMESTEP_DIFFUSION
    CMEMBER(FG_TIMEBIN, Super_Timestep_j), CMEMBER(FG_TIMEBIN, Super_Timestep_Dt_Explicit),
#endif
#if (SINGLE_STAR_TIMESTEPPING > 0)
    PMEMBER(FG_TIMEBIN, SuperTimestepFlag),
#endif
#ifdef SPECIAL_POINT_MOTION
    PMEMBER(FG_TIMEBIN, Acc_Total_PrevStep),
#endif
#if defined(GALSF) && !defined(CHIMES)
    PMEMBER(FG_TIMEBIN, ExtraWorkEstimate), PMEMBER(FG_TIMEBIN, MinExtraWorkBin),
#endif
    PMEMBER(FG_HYDRO_PRIM, NumNgb), PMEMBER(FG_HYDRO_PRIM, DrkernNgbFactor),
#ifdef RT_SOURCE_INJECTION
    PMEMBER(FG_HYDRO_PRIM, KernelSum_Around_RT_Source),
#endif
    CMEMBER(FG_HYDRO_PRIM, Density), CMEMBER(FG_HYDRO_PRIM, Pressure),
    CMEMBER(FG_HYDRO_PRIM, NV_T), CMEMBER(FG_HYDRO_PRIM, NV_T_face_weights),
    CMEMBER(FG_HYDRO_PRIM, recent_refinement_flag), CMEMBER(FG_HYDRO_PRIM, FaceClosureError),
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
    PMEMBER(FG_HYDRO_PRIM, AGS_zeta),
#endif
    CMEMBER(FG_HYDRO_PRIM, ConditionNumber), CMEMBER(FG_HYDRO_PRIM, Gamma),
    CMEMBER(FG_HYDRO_PRIM, MeanMolecularWeight),
#ifdef EOS_GENERAL
    CMEMBER(FG_HYDRO_PRIM, SoundSpeed),
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    CMEMBER(FG_HYDRO_PRIM, CompositionType),
#endif
#endif
#ifdef HYDRO_VOLUME_CORRECTIONS
    CMEMBER(FG_HYDRO_PRIM, Volume_0), CMEMBER(FG_HYDRO_PRIM, Volume_1),
#endif
    CMEMBER(FG_GRAD, Gradients),
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    PMEMBER(FG_GRAD, DensityAroundParticle),
#endif
#if defined(DO_DENSITY_AROUND_NONGAS_PARTICLES) || defined(COOLING)
    PMEMBER(FG_GRAD, GradRho),
#endif
#ifdef MAGNETIC
    CMEMBER(FG_GRAD, Face_Area),
#endif
#ifdef MHD_CONSTRAINED_GRADIENT
    CMEMBER(FG_GRAD, FlagForConstrainedGradients),
#endif
#ifdef MHD_MODIFIED_GRADIENT
    CMEMBER(FG_GRAD, MG_cgcoeff), CMEMBER(FG_GRAD, MG_piece_token), CMEMBER(FG_GRAD, MG_envelope),
#endif
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) && defined(CBE_INTEGRATOR_WITHGRADIENTS)
    CMEMBER(FG_GRAD, Gradients_CBE_prev_rho), CMEMBER(FG_GRAD, Gradients_CBE_basis_moments),
#endif
#ifdef CONDUCTION
    CMEMBER(FG_GRAD, Kappa_Conduction),
#endif
#ifdef VISCOSITY
    CMEMBER(FG_GRAD, Eta_ShearViscosity), CMEMBER(FG_GRAD, Zeta_BulkViscosity),
#endif
#ifdef TURB_DIFFUSION
    CMEMBER(FG_GRAD, TD_DiffCoeff),
#endif
    CMEMBER(FG_HYDRO_ACCUM, HydroAccel), CMEMBER(FG_HYDRO_ACCUM, DtInternalEnergy),
    CMEMBER(FG_HYDRO_ACCUM, MaxSignalVel),
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CMEMBER(FG_GEOM, MassTrue), CMEMBER(FG_HYDRO_ACCUM, dMass), CMEMBER(FG_HYDRO_ACCUM, DtMass),
#endif
#ifdef MAGNETIC
    CMEMBER(FG_HYDRO_PRIM, B), CMEMBER(FG_HYDRO_PRIM, BPred), CMEMBER(FG_HYDRO_ACCUM, DtB),
#ifdef DIVBCLEANING_DEDNER
    CMEMBER(FG_HYDRO_PRIM, Phi), CMEMBER(FG_HYDRO_PRIM, PhiPred), CMEMBER(FG_HYDRO_ACCUM, DtPhi),
#endif
#endif
    CMEMBER(FG_THERM_COOL, InternalEnergy), CMEMBER(FG_THERM_COOL, InternalEnergyPred),
    CMEMBER(FG_THERM_COOL, Temperature), CMEMBER(FG_THERM_COOL, CoolingEvalBucket),
#if defined(COOLING) || defined(RT_CHEM_PHOTOION)
    CMEMBER(FG_THERM_COOL, Ne), CMEMBER(FG_THERM_COOL, HI),
#endif
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    CMEMBER(FG_THERM_COOL, CoolingIsOperatorSplitThisTimestep),
#endif
#ifdef GALSF
    CMEMBER(FG_THERM_COOL, Sfr),
#endif
#ifdef METALS
    PMEMBER(FG_THERM_COOL, Metallicity),
#endif
#ifdef GALSF_FB_TURNOFF_COOLING
    CMEMBER(FG_THERM_COOL, DelayTimeCoolingSNe),
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    CMEMBER(FG_THERM_COOL, DelayTimeHII),
#endif
#ifdef SINK_PARTICLES
    PMEMBER(FG_SINK, Sink_Mass), PMEMBER(FG_SINK, Sink_Formation_Mass), PMEMBER(FG_SINK, Sink_Mdot),
    PMEMBER(FG_SINK, SwallowID), PMEMBER(FG_SINK, IndexMapToTempStruc), PMEMBER(FG_TIMEBIN, Sink_TimeBinGasNeighbor),
#ifdef SINGLE_STAR_TIMESTEPPING
    PMEMBER(FG_TIMEBIN, Sink_dr_to_NearestGasNeighbor),
#endif
#ifdef SINK_WIND_SPAWN
    PMEMBER(FG_SINK, unspawned_wind_mass),
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
    PMEMBER(FG_SINK, unspawned_snia_mass),
#endif
#ifdef SINGLE_STAR_FB_JETS
    PMEMBER(FG_SINK, unspawned_jet_mass),
#endif
#endif
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
    PMEMBER(FG_SINK, Sink_Mdot_ROI), PMEMBER(FG_SINK, Sink_ROI),
#endif
#ifdef SINK_ALPHADISK_ACCRETION
    PMEMBER(FG_SINK, Sink_Mass_Reservoir),
#endif
#ifdef SINK_FOLLOW_ACCRETED_ANGMOM
    PMEMBER(FG_SINK, Sink_Specific_AngMom),
#endif
#ifdef SINGLE_STAR_SINK_DYNAMICS
    PMEMBER(FG_SINK, SwallowTime),
#endif
#if (SINGLE_STAR_SINK_FORMATION & 8)
    PMEMBER(FG_SINK, Sink_Ngb_Flag),
#endif
#if defined(SINK_INTERACT_ON_GAS_TIMESTEP)
    PMEMBER(FG_TIMEBIN, do_gas_search_this_timestep), PMEMBER(FG_SINK, dt_since_last_gas_search),
#endif
#endif
#ifdef GALSF
    PMEMBER(FG_STELLAR, StellarAge),
#endif
#ifdef GALSF_SFR_IMF_SAMPLING
    PMEMBER(FG_STELLAR, IMF_NumMassiveStars),
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
    PMEMBER(FG_STELLAR, TimeDistribOfStarFormation),
    PMEMBER(FG_STELLAR, IMF_WeightedMeanStellarFormationTime),
#endif
#endif
#ifdef GALSF_SFR_IMF_VARIATION
    PMEMBER(FG_STELLAR, IMF_Mturnover),
#endif
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
    PMEMBER(FG_STELLAR, SNe_ThisTimeStep),
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
    PMEMBER(FG_STELLAR, MassReturn_ThisTimeStep),
#ifdef GALSF_FB_FIRE_RPROCESS
    PMEMBER(FG_STELLAR, RProcessEvent_ThisTimeStep),
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    PMEMBER(FG_STELLAR, AgeDeposition_ThisTimeStep),
#endif
#endif
#endif
#ifdef GALSF_FB_MECHANICAL
    PMEMBER(FG_STELLAR, Area_weighted_sum),
#endif
#if defined(RADTRANSFER) || defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    CMEMBER(FG_RT, Rad_E_gamma),
#endif
#ifdef RADTRANSFER
    CMEMBER(FG_RT, Rad_Kappa), CMEMBER(FG_RT, Rad_Je), CMEMBER(FG_RT, ET),
#ifdef RT_EVOLVE_ENERGY
    CMEMBER(FG_RT, Rad_E_gamma_Pred), CMEMBER(FG_RT, Dt_Rad_E_gamma),
#endif
#ifdef RT_FLUXLIMITER
    CMEMBER(FG_RT, Rad_Flux_Limiter),
#endif
#ifdef RT_EVOLVE_INTENSITIES
    CMEMBER(FG_RT, Rad_Intensity),
    CMEMBER(FG_RT, Rad_Intensity_Pred),
#endif
#ifdef RT_INFRARED
    CMEMBER(FG_RT, Radiation_Temperature),
    CMEMBER(FG_RT, Dust_Temperature),
#endif
#endif
#if defined(RT_EVOLVE_FLUX) || defined(RT_USE_GRAVTREE_SAVE_RAD_FLUX)
    CMEMBER(FG_RT, Rad_Flux),
#ifdef RT_EVOLVE_FLUX
    CMEMBER(FG_RT, Rad_Flux_Pred),
#endif
#endif
#ifdef COSMIC_RAY_FLUID
    CMEMBER(FG_RT, CosmicRayEnergy),
    CMEMBER(FG_RT, CosmicRayEnergyPred),
    CMEMBER(FG_RT, CosmicRayFlux),
    CMEMBER(FG_RT, CosmicRayFluxPred),
    CMEMBER(FG_RT, CosmicRayDiffusionCoeff),
#ifdef CRFLUID_EVOLVE_SPECTRUM
    CMEMBER(FG_RT, CosmicRay_Number_in_Bin),
    CMEMBER(FG_RT, Flux_Number_to_Energy_Correction_Factor),
#endif
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
    CMEMBER(FG_RT, CosmicRayAlfvenEnergy),
    CMEMBER(FG_RT, CosmicRayAlfvenEnergyPred),
#endif
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    CMEMBER(FG_RT, Rad_Flux_UV),
    CMEMBER(FG_RT, Rad_Flux_EUV),
#endif
    {FG_COLD_ALL, Record::Particle, 0, sizeof(particle_data)},
    {FG_COLD_ALL, Record::Cell, 0, sizeof(gas_cell_data)}
};
#undef CMEMBER
#undef PMEMBER
#undef MEMBER

struct PackedMember {
    Member member;
    size_t offset;
    bool edited;
};

using Exec = Kokkos::DefaultExecutionSpace;
template<class T> using HostBuffer = Kokkos::View<T *, GIZMO_KOKKOS_PINNED_HOST_SPACE>;
template<class T> using DeviceBuffer = Kokkos::View<T *, GIZMO_KOKKOS_DEVICE_SPACE>;

struct Lease {
    FieldGroup group;
    Access access;
    HostUse use;
#ifdef OTH_P0_SCOREBOARD
    int site_index = -1;
#endif
    int count = 0, gas_prefix = 0, unique_rows = 0, cell_rows = 0;
    int pool_slot = -1;
    std::size_t stride = 1;
    bool device = false;
    bool ids_on_device = false;  // device_ids was filled from the caller's device selection
    bool whole_rows = false;     // edit() was used: every leased row is published
    HostBuffer<int> ids;
    HostBuffer<unsigned char> values;
    HostBuffer<PackedMember> columns;
    DeviceBuffer<int> device_ids;
    DeviceBuffer<unsigned char> device_values;
    DeviceBuffer<PackedMember> device_columns;
    std::vector<unsigned char> row_edited;  // rows edited through edit_row()
    std::vector<int> edited_rows;           // the same rows, in first-edit order
};

struct GroupState {
    int host_readers = 0, device_readers = 0;
    bool host_writer = false, device_writer = false;
    Residency residency = Residency::DeviceCanonical;
    std::uint64_t write_seq = 0;
    std::uint64_t pub_serial = 0;
};

constexpr int arena_event_ring_size = 16;
struct ProducerEventRing {
    GizmoGpuEvent events[arena_event_ring_size];
    bool created[arena_event_ring_size] = {};
    std::uint64_t slot_seq[arena_event_ring_size] = {};
    std::uint64_t next_seq = 0;
    std::uint64_t retired_seq = 0;
    bool sync_required = false;
};
ProducerEventRing producer_ring;
std::vector<std::pair<std::uint64_t, std::unique_ptr<Lease>>> pending_transient_leases;

constexpr int arena_lease_pool_slots = 2;
constexpr std::size_t arena_lease_pool_max_slot_bytes = std::size_t(32) << 20;  // 32 MiB/slot (64 MiB combined cap)
struct ArenaLeasePoolSlot {
    bool in_use = false;
    std::uint64_t publish_seq = 0;
    HostBuffer<int> ids;
    HostBuffer<unsigned char> values;
    HostBuffer<PackedMember> columns;
    DeviceBuffer<int> device_ids;
    DeviceBuffer<unsigned char> device_values;
    DeviceBuffer<PackedMember> device_columns;

    void reset_buffers() {
        ids = {};
        values = {};
        columns = {};
        device_ids = {};
        device_values = {};
        device_columns = {};
        publish_seq = 0;
    }
    bool has_buffers() const {
        return ids.extent(0) > 0 || values.extent(0) > 0 || columns.extent(0) > 0 ||
               device_ids.extent(0) > 0 || device_values.extent(0) > 0 || device_columns.extent(0) > 0;
    }
};
ArenaLeasePoolSlot arena_lease_pool[arena_lease_pool_slots];
std::vector<std::uint32_t> arena_unique_stamp;
std::uint32_t arena_unique_epoch = 0;

bool is_discrete_device()
{
    return !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent();
}

void prune_retired_transient_leases()
{
    if(pending_transient_leases.empty()) {return;}
    size_t keep = 0;
    for(size_t k = 0; k < pending_transient_leases.size(); ++k) {
        if(pending_transient_leases[k].first > producer_ring.retired_seq) {
            if(keep != k) {pending_transient_leases[keep] = std::move(pending_transient_leases[k]);}
            ++keep;
        }
    }
    pending_transient_leases.resize(keep);
}

void poll_retired_events()
{
    if(producer_ring.sync_required || producer_ring.retired_seq >= producer_ring.next_seq) {return;}
    if(producer_ring.next_seq - producer_ring.retired_seq > arena_event_ring_size) {return;}
    while(producer_ring.retired_seq < producer_ring.next_seq) {
        const std::uint64_t probe = producer_ring.retired_seq + 1;
        const size_t s = size_t(probe) & (arena_event_ring_size - 1);
        if(!producer_ring.created[s] || producer_ring.slot_seq[s] != probe) {break;}
        const int rc = producer_ring.events[s].query();
        if(rc == GIZMO_GPU_EVENT_COMPLETE) {
            producer_ring.retired_seq = probe;
        } else {
            if(rc == GIZMO_GPU_EVENT_ERROR) {producer_ring.sync_required = true;}
            break;
        }
    }
    prune_retired_transient_leases();
}

std::uint64_t record_device_write(const Exec &exec)
{
    const std::uint64_t seq = ++producer_ring.next_seq;
    const size_t s = size_t(seq) & (arena_event_ring_size - 1);
    if(!producer_ring.created[s]) {
        if(producer_ring.events[s].create() != 0) {
            producer_ring.sync_required = true;
            return seq;
        }
        producer_ring.created[s] = true;
    }
    if(producer_ring.events[s].record(exec) != 0) {
        producer_ring.sync_required = true;
        return seq;
    }
    producer_ring.slot_seq[s] = seq;
    return seq;
}

#ifdef OTH_P0_SCOREBOARD
/* Per-rank lease sites. Module leases are checked against the rank's active count: a module's host
   rows are a subset of its scheduled sources, so a lease larger than the active set, or one covering
   every owned particle or every gas cell, is a rank-wide acquire. */
enum SiteValue {
    SITE_CALLS, SITE_ROWS, SITE_BYTES, SITE_DMA_BYTES, SITE_PUBLISHED_ROWS, SITE_PUBLISHED_BYTES,
    SITE_MAX_ROWS, SITE_BEYOND_ACTIVE, SITE_WHOLE_OWNED, SITE_WHOLE_GAS, SITE_SCANS, SITE_SCAN_ROWS,
    SITE_VALUES
};
struct LeaseSite {
    std::string site;
    FieldGroup group;
    HostUse use;
    double value[SITE_VALUES] = {};
};
std::vector<LeaseSite> lease_sites;
int module_violation_prints = 0;
const char *const group_names[] = {"geom", "timebin", "hydro_prim", "grad", "hydro_accum", "therm_cool", "rt",
                                   "sink", "stellar", "tidal", "cold_all"};
const char *const use_names[] = {"legacy", "module", "cold"};
static_assert(sizeof(group_names) / sizeof(group_names[0]) == FG_COLD_ALL + 1, "one name per field group");

LeaseSite *lease_site(const char *site_name, FieldGroup group, HostUse use, int *index)
{
    const char *site = site_name ? site_name : "(unspecified)";
    try {
        auto match = [&](const LeaseSite &entry) {
            return entry.group == group && entry.use == use && entry.site == site;
        };
        auto entry = std::find_if(lease_sites.begin(), lease_sites.end(), match);
        if(entry == lease_sites.end()) {
            lease_sites.push_back({site, group, use});
            entry = lease_sites.end() - 1;
        }
        if(index) {*index = int(entry - lease_sites.begin());}
        return &*entry;
    } catch(const std::bad_alloc &) {
        // The MPI-reduced totals do not depend on the optional per-site breakdown.
        return nullptr;
    }
}

void note_module_violation(const char *site, const char *what, double rows, double bound)
{
    if(module_violation_prints >= 8) {return;}
    ++module_violation_prints;
    printf("..oth_module_violation rank=%d site=%s kind=%s rows=%.0f bound=%.0f\n",
           ThisTask, site ? site : "(unspecified)", what, rows, bound);
}

void record_lease_site(Lease &lease, const char *site_name, double bytes, double dma_bytes,
                       int nlocal, int gas_cells)
{
    LeaseSite *entry = lease_site(site_name, lease.group, lease.use, &lease.site_index);
    double beyond_active = 0., whole_owned = 0., whole_gas = 0.;
    if(lease.use == HostUse::Module) {
        const int active = int(ActiveParticleList.size());
        beyond_active = lease.unique_rows > active;
        whole_owned = nlocal > active && lease.unique_rows >= nlocal;
        whole_gas = gas_cells > active && lease.cell_rows >= gas_cells;
        if(beyond_active) {note_module_violation(site_name, "beyond_active", lease.unique_rows, active);}
        if(whole_owned) {note_module_violation(site_name, "whole_owned", lease.unique_rows, nlocal);}
        if(whole_gas) {note_module_violation(site_name, "whole_gas", lease.cell_rows, gas_cells);}
    }
    if(!entry) {return;}
    double *value = entry->value;
    ++value[SITE_CALLS];
    value[SITE_ROWS] += lease.unique_rows;
    value[SITE_BYTES] += bytes;
    value[SITE_DMA_BYTES] += dma_bytes;
    value[SITE_MAX_ROWS] = std::max(value[SITE_MAX_ROWS], double(lease.unique_rows));
    value[SITE_BEYOND_ACTIVE] += beyond_active;
    value[SITE_WHOLE_OWNED] += whole_owned;
    value[SITE_WHOLE_GAS] += whole_gas;
}
#endif

constexpr FieldMask all_groups = fields(FG_COLD_ALL) - 1;
GroupState group_state[FG_COLD_ALL];
std::uint64_t next_pub_serial = 0;
LayoutStamp current_layout{1};

FieldMask expand(FieldMask mask)
{
    return (mask & fields(FG_COLD_ALL)) ? all_groups : mask;
}

void require(bool condition, const char *message)
{
    if(!condition) {gizmo_fatal_fast_exit(7726, message);}
}

template<class F> void for_groups(FieldMask mask, F apply)
{
    for(unsigned g = 0; g < FG_COLD_ALL; ++g) {
        if(mask & (FieldMask{1} << g)) {apply(group_state[g]);}
    }
}

void release_lease(const Lease &lease)
{
    for_groups(expand(fields(lease.group)), [&](GroupState &state) {
        if(lease.access == Access::Read) {--state.host_readers;}
        else {state.host_writer = false;}
        if(!state.host_readers && !state.host_writer) {state.residency = Residency::DeviceCanonical;}
    });
}

void wait_for_seq(std::uint64_t need_seq, bool record_control_site, bool force_fence = false)
{
    if(!force_fence && !producer_ring.sync_required && need_seq <= producer_ring.retired_seq) {
        prune_retired_transient_leases();
        return;
    }
    if(!force_fence) {
        poll_retired_events();
        if(!producer_ring.sync_required && need_seq <= producer_ring.retired_seq) {return;}
    }
    if(record_control_site) {OTH_CONTROL_SITE(ArenaHostAcquireWait);}
    if(!force_fence && !producer_ring.sync_required && need_seq > 0 &&
       producer_ring.next_seq >= need_seq && (producer_ring.next_seq - need_seq) < arena_event_ring_size) {
        const size_t s = size_t(need_seq) & (arena_event_ring_size - 1);
        if(producer_ring.created[s] && producer_ring.slot_seq[s] == need_seq &&
           producer_ring.events[s].synchronize() == 0) {
            if(need_seq > producer_ring.retired_seq) {producer_ring.retired_seq = need_seq;}
            prune_retired_transient_leases();
            return;
        }
    }
    Kokkos::fence("particle_arena_host");
    producer_ring.retired_seq = producer_ring.next_seq;
    producer_ring.sync_required = false;
    pending_transient_leases.clear();
}

void wait_for_groups(FieldMask mask, bool record_control_site)
{
    std::uint64_t need_seq = 0;
    for_groups(expand(mask), [&](const GroupState &state) {
        if(state.write_seq > need_seq) {need_seq = state.write_seq;}
    });
    wait_for_seq(need_seq, record_control_site, false);
}

void wait_for_producers()
{
    wait_for_seq(producer_ring.next_seq, false, true);
}

void arena_events_destroy()
{
    for(int s = 0; s < arena_event_ring_size; ++s) {
        if(producer_ring.created[s]) {
            producer_ring.events[s].destroy();
            producer_ring.created[s] = false;
            producer_ring.slot_seq[s] = 0;
        }
    }
    producer_ring.sync_required = false;
    producer_ring.retired_seq = producer_ring.next_seq;
}

std::uint32_t next_unique_epoch(int nlocal)
{
    if(arena_unique_stamp.size() < size_t(nlocal)) {
        arena_unique_stamp.assign(size_t(nlocal), 0u);
        arena_unique_epoch = 0u;
    }
    if(++arena_unique_epoch == 0u) {
        std::fill(arena_unique_stamp.begin(), arena_unique_stamp.end(), 0u);
        arena_unique_epoch = 1u;
    }
    return arena_unique_epoch;
}

KOKKOS_INLINE_FUNCTION
void transfer_row(int row, const int *ids, int gas_prefix, particle_data *p, gas_cell_data *cell,
                  unsigned char *values, size_t stride, const PackedMember *columns, int ncols, bool publish)
{
    const int i = ids[row];
    unsigned char *packed = values + size_t(row) * stride;
    if(!publish) {packed[0] = i < gas_prefix && p[i].Type == 0;}
    for(int c = 0; c < ncols; ++c) {
        const PackedMember &col = columns[c];
        if(publish && !col.edited) {continue;}
        if(col.member.record == Record::Cell && !packed[0]) {
            if(!publish) {
                for(size_t b = 0; b < col.member.bytes; ++b) {packed[col.offset + b] = 0;}
            }
            continue;
        }
        unsigned char *canonical = col.member.record == Record::Particle
            ? reinterpret_cast<unsigned char *>(p + i) : reinterpret_cast<unsigned char *>(cell + i);
        canonical += col.member.offset;
        unsigned char *value = packed + col.offset;
        if(publish) {
            for(size_t b = 0; b < col.member.bytes; ++b) {
                if(canonical[b] != value[b]) {canonical[b] = value[b];}
            }
        } else {
            for(size_t b = 0; b < col.member.bytes; ++b) {value[b] = canonical[b];}
        }
    }
}

/* Run transfer_row over rows [0, count) of (ids, values) on the device. */
void transfer_device(const Exec &exec, const char *label, int count, const int *ids, int gas_prefix,
                     unsigned char *values, size_t stride, const PackedMember *cols, int ncols, bool publish)
{
    auto *p = P;
    auto *cell = CellP;
    Kokkos::parallel_for(label, Kokkos::RangePolicy<Exec>(exec, 0, count), KOKKOS_LAMBDA(int row) {
        transfer_row(row, ids, gas_prefix, p, cell, values, stride, cols, ncols, publish);
    });
}

void gather(Lease &lease)
{
    const int gas_prefix = lease.gas_prefix, ncols = lease.columns.extent_int(0);
    const size_t stride = lease.stride;
    if(!lease.device) {
        for(int row = 0; row < lease.count; ++row) {
            transfer_row(row, lease.ids.data(), gas_prefix, P, CellP, lease.values.data(),
                         stride, lease.columns.data(), ncols, false);
        }
        return;
    }
    const Exec exec;
    Kokkos::deep_copy(exec, lease.device_columns, lease.columns);
    if(!lease.ids_on_device) {Kokkos::deep_copy(exec, lease.device_ids, lease.ids);}
    transfer_device(exec, "particle_fields_gather", lease.count, lease.device_ids.data(), gas_prefix,
                    lease.device_values.data(), stride, lease.device_columns.data(), ncols, false);
    Kokkos::deep_copy(exec, lease.values, lease.device_values);
    exec.fence("particle_fields_gather");
}

/* Write the edited members of the published rows back to the canonical arrays and return how many
   rows (and how many of them with a cell) were published, plus the bytes moved to the device. */
void publish_rows(Lease &lease, int &rows, int &cell_rows, double &dma_bytes)
{
    const int gas_prefix = lease.gas_prefix, ncols = lease.columns.extent_int(0);
    const size_t stride = lease.stride;
    const bool all = lease.whole_rows;
    rows = all ? lease.count : int(lease.edited_rows.size());
    cell_rows = 0;
    dma_bytes = 0.;
    for(int k = 0; k < rows; ++k) {
        const int row = all ? k : lease.edited_rows[k];
        cell_rows += lease.values(size_t(row) * stride) != 0;
    }
    if(rows == 0) {return;}
    if(!lease.device) {
        for(int k = 0; k < rows; ++k) {
            const int row = all ? k : lease.edited_rows[k];
            transfer_row(row, lease.ids.data(), gas_prefix, P, CellP, lease.values.data(),
                         stride, lease.columns.data(), ncols, true);
        }
        return;
    }
    const Exec exec;
    Kokkos::deep_copy(exec, lease.device_columns, lease.columns);
    dma_bytes = double(ncols) * sizeof(PackedMember);
    /* The edited rows travel compacted inside the lease's own admitted buffers: their values, then
       their row numbers, in the leading bytes of `values`; the device maps each row number to its
       slot through device_ids, so the selection never crosses back. When the compact form would
       not fit, every leased row is published from the same buffers instead. */
    const size_t compact_bytes = size_t(rows) * (stride + sizeof(int));
    if(all || compact_bytes > size_t(lease.count) * stride) {
        Kokkos::deep_copy(exec, lease.device_values, lease.values);
        transfer_device(exec, "particle_fields_publish", lease.count, lease.device_ids.data(), gas_prefix,
                        lease.device_values.data(), stride, lease.device_columns.data(), ncols, true);
        dma_bytes += double(lease.count) * stride;
        return;
    }
    /* Ascending order lets each edited row move down onto a position that no later row still needs. */
    std::sort(lease.edited_rows.begin(), lease.edited_rows.end());
    unsigned char *host = lease.values.data();
    for(int k = 0; k < rows; ++k) {
        const int row = lease.edited_rows[k];
        if(row != k) {memcpy(host + size_t(k) * stride, host + size_t(row) * stride, stride);}
    }
    memcpy(host + size_t(rows) * stride, lease.edited_rows.data(), size_t(rows) * sizeof(int));
    using Bytes = Kokkos::View<unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DeviceBytes = Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    Kokkos::deep_copy(exec, DeviceBytes(lease.device_values.data(), compact_bytes), Bytes(host, compact_bytes));
    auto *p = P;
    auto *cell = CellP;
    unsigned char *values = lease.device_values.data();
    const int *row_of = reinterpret_cast<const int *>(values + size_t(rows) * stride);
    const int *ids = lease.device_ids.data();
    const PackedMember *cols = lease.device_columns.data();
    Kokkos::parallel_for("particle_fields_publish_rows", Kokkos::RangePolicy<Exec>(exec, 0, rows), KOKKOS_LAMBDA(int k) {
        const int slot = ids[row_of[k]];
        transfer_row(0, &slot, gas_prefix, p, cell, values + size_t(k) * stride, stride, cols, ncols, true);
    });
    dma_bytes += double(compact_bytes);
}

PackedMember *find_member(Lease *lease, Record record, size_t offset)
{
    if(!lease) {return nullptr;}
    for(unsigned c = 0; c < lease->columns.extent(0); ++c) {
        auto &col = lease->columns(c);
        if(col.member.record == record && col.member.offset == offset) {return &col;}
    }
    return nullptr;
}

/* Raw record access for cold streaming. */
size_t record_bytes(Record record)
{
    return record == Record::Particle ? sizeof(particle_data) : sizeof(gas_cell_data);
}

unsigned char *record_base(Record record)
{
    return record == Record::Particle ? reinterpret_cast<unsigned char *>(P) : reinterpret_cast<unsigned char *>(CellP);
}

long long record_capacity(Record record)
{
    return record == Record::Particle ? (long long) All.MaxPart : (long long) All.MaxPartGas;
}

void cold_copy_bytes(const Exec &exec, unsigned char *dst, const unsigned char *src, size_t bytes)
{
    using Index = Kokkos::IndexType<std::int64_t>;
    if(bytes % sizeof(std::uint64_t) == 0 && reinterpret_cast<std::uintptr_t>(dst) % alignof(std::uint64_t) == 0
       && reinterpret_cast<std::uintptr_t>(src) % alignof(std::uint64_t) == 0) {
        /* Word-sized moves through memcpy: the records hold members of every type, so they are
           never accessed through a uint64_t lvalue, only copied as their object representation. */
        Kokkos::parallel_for("particle_arena_cold_copy", Kokkos::RangePolicy<Exec, Index>(exec, 0, std::int64_t(bytes / 8)),
                             KOKKOS_LAMBDA(std::int64_t w) {
            std::uint64_t word;
            memcpy(&word, src + w * 8, sizeof(word));
            memcpy(dst + w * 8, &word, sizeof(word));
        });
    } else {
        Kokkos::parallel_for("particle_arena_cold_copy", Kokkos::RangePolicy<Exec, Index>(exec, 0, std::int64_t(bytes)),
                             KOKKOS_LAMBDA(std::int64_t b) {dst[b] = src[b];});
    }
}

/* Staging kept between streams: a snapshot runs one stream per block and type, and a cell stream inside
   each of its particle chunks, so buffers allocated per stream would cost more than the rows they move.
   One set per nesting depth (a stream run from another's callback takes the next free set; deeper ones
   allocate their own), with one cold_chunk_bytes buffer on either side per chunk in flight, allocated
   only when a stream has that many chunks (a stream of one chunk is single-buffered): at most
   2 levels x 2 chunks x 8 MiB x (device + pinned host) = 64 MiB, held until cold_staging_release(). */
struct ColdStaging {
    HostBuffer<unsigned char> host[cold_chunks_in_flight];
    DeviceBuffer<unsigned char> staged[cold_chunks_in_flight];
    int slots = 0;  // buffers allocated, each cold_chunk_bytes on either side
    bool busy = false;
};
ColdStaging cold_staging[2];

/* Stream rows [first, first + count) of a canonical array that only the device reads at full speed:
   each chunk moves between the canonical array and a device staging buffer by a device copy, and
   between the staging buffer and pinned host memory by DMA, with at most two chunks in flight. */
ColdResult cold_stream_device(unsigned char *base, size_t rec, int first, int count, int rows_per_chunk, bool restore,
                              ColdConsume consume, ColdProduce produce, void *context, double &dma_bytes)
{
    const int nchunks = int((count + (long long) rows_per_chunk - 1) / rows_per_chunk);
    const int slots = std::min(nchunks, cold_chunks_in_flight);
    const size_t chunk = size_t(rows_per_chunk) * rec;
    ColdStaging transient;
    ColdStaging *set = &transient;
    for(ColdStaging &pooled : cold_staging) {if(!pooled.busy) {set = &pooled; break;}}
    if(chunk > cold_chunk_bytes) {return ColdResult::NoStaging;}  // a record wider than a chunk: never staged
    if(set->slots < slots && !gizmo_device_has_room(size_t(slots - set->slots) * cold_chunk_bytes, 0.5)) {return ColdResult::NoStaging;}
    set->busy = true;
    auto &host = set->host;
    auto &staged = set->staged;
    GizmoGpuEvent done[cold_chunks_in_flight];
    int events = 0;
    bool ok = true, staged_ready = false;
    const Exec exec;
    auto rows_of = [&](int k, int &r0, int &n) {
        r0 = first + k * rows_per_chunk;
        n = std::min(rows_per_chunk, first + count - r0);
    };
    try {
        using Kokkos::view_alloc;
        using Kokkos::WithoutInitializing;
        for(; set->slots < slots; ++set->slots) {
            const int s = set->slots;
            host[s] = HostBuffer<unsigned char>(view_alloc(WithoutInitializing, "particle_arena_cold_host"), cold_chunk_bytes);
            staged[s] = DeviceBuffer<unsigned char>(view_alloc(WithoutInitializing, "particle_arena_cold_device"), cold_chunk_bytes);
        }
        for(int s = 0; s < slots && ok; ++s) {
            if(done[s].create()) {ok = false;} else {++events;}
        }
        staged_ready = ok;  // nothing has moved and no callback has run before this point
        auto span = [](auto &view, size_t bytes) {return Kokkos::subview(view, std::make_pair(size_t(0), bytes));};
        if(!restore) {
            auto issue = [&](int k) {
                int r0, n;
                rows_of(k, r0, n);
                const int s = k % slots;
                const size_t bytes = size_t(n) * rec;
                cold_copy_bytes(exec, staged[s].data(), base + size_t(r0) * rec, bytes);
                Kokkos::deep_copy(exec, span(host[s], bytes), span(staged[s], bytes));
                if(done[s].record(exec)) {ok = false;}
            };
            for(int k = 0; k < slots && ok; ++k) {issue(k);}
            for(int k = 0; k < nchunks && ok; ++k) {
                const int s = k % slots;
                if(done[s].synchronize()) {ok = false; break;}
                int r0, n;
                rows_of(k, r0, n);
                dma_bytes += double(n) * rec;
                ok = consume(context, reinterpret_cast<const std::byte *>(host[s].data()), r0, n);
                if(ok && k + slots < nchunks) {issue(k + slots);}
            }
        } else {
            for(int k = 0; k < nchunks && ok; ++k) {
                const int s = k % slots;
                if(k >= slots && done[s].synchronize()) {ok = false; break;}
                int r0, n;
                rows_of(k, r0, n);
                const size_t bytes = size_t(n) * rec;
                ok = produce(context, reinterpret_cast<std::byte *>(host[s].data()), r0, n);
                if(!ok) {break;}
                Kokkos::deep_copy(exec, span(staged[s], bytes), span(host[s], bytes));
                cold_copy_bytes(exec, base + size_t(r0) * rec, staged[s].data(), bytes);
                if(done[s].record(exec)) {ok = false;}
                dma_bytes += double(bytes);
            }
        }
        exec.fence("particle_arena_cold_stream");
    } catch(const std::exception &) {
        Kokkos::fence("particle_arena_cold_stream_failed");
        ok = false;
    }
    for(int s = 0; s < events; ++s) {done[s].destroy();}
    set->busy = false;
    return ok ? ColdResult::Streamed : staged_ready ? ColdResult::Failed : ColdResult::NoStaging;
}

/* A cold access holds every group for its duration; false (nothing held) on a conflicting lease or phase. */
bool cold_begin(Access access)
{
    bool conflict = false;
    for_groups(all_groups, [&](GroupState &state) {
        conflict |= state.host_writer || state.device_writer ||
                    (access == Access::ReadWrite && (state.host_readers || state.device_readers));
    });
    if(conflict) {return false;}
    wait_for_producers();
    for_groups(all_groups, [&](GroupState &state) {
        if(access == Access::Read) {++state.host_readers;}
        else {state.host_writer = true;}
    });
    return true;
}

void cold_end(Access access)
{
    for_groups(all_groups, [&](GroupState &state) {
        if(access == Access::Read) {--state.host_readers;}
        else {state.host_writer = false;}
    });
}

/* Releases a held cold access on every exit from its scope, including a throwing callback or recovery fence. */
class ColdLease {
    const Access access_;
public:
    explicit ColdLease(Access access) : access_(access) {}
    ColdLease(const ColdLease &) = delete;
    ColdLease &operator=(const ColdLease &) = delete;
    ~ColdLease() {cold_end(access_);}
};

#ifdef OTH_P0_SCOREBOARD
void record_cold_site(const char *site, int count, double bytes, double dma_bytes, bool published)
{
    OTH_HOST_ACQ_IF(true);
    --oth_host_acq_hot;
    const int index = static_cast<int>(HostUse::Cold);
    ++oth_host_lease[index][0];
    oth_host_lease[index][1] += count;
    oth_host_lease[index][2] += bytes;
    if(LeaseSite *entry = lease_site(site, FG_COLD_ALL, HostUse::Cold, nullptr)) {
        double *value = entry->value;
        ++value[SITE_CALLS];
        value[SITE_ROWS] += count;
        value[SITE_BYTES] += bytes;
        value[SITE_DMA_BYTES] += dma_bytes;
        value[SITE_MAX_ROWS] = std::max(value[SITE_MAX_ROWS], double(count));
        if(published) {
            value[SITE_PUBLISHED_ROWS] += count;
            value[SITE_PUBLISHED_BYTES] += bytes;
        }
    }
}
#endif

/* Rows of each particle type, counted on the device where the records lie: only the Type member is read. */
struct TypeCount
{
    using value_type = long long[];
    const unsigned value_count = 6;
    const particle_data *p;
    int first;
    KOKKOS_INLINE_FUNCTION void operator()(const int k, value_type n) const
    {
        const int type = p[first + k].Type;
        if(type >= 0 && type < 6) {n[type] += 1;}
    }
    KOKKOS_INLINE_FUNCTION void join(value_type dst, const value_type src) const
    {
        for(int t = 0; t < 6; t++) {dst[t] += src[t];}
    }
    KOKKOS_INLINE_FUNCTION void init(value_type n) const {for(int t = 0; t < 6; t++) {n[t] = 0;}}
};

ColdResult cold_stream(Record record, int first, int count, const char *site, bool restore,
                       ColdConsume consume, ColdProduce produce, void *context)
{
    if(first < 0 || count < 0 || (restore ? !produce : !consume)) {return ColdResult::Rejected;}
    if(count == 0) {return ColdResult::Streamed;}
    unsigned char *base = record_base(record);
    if(!base || (long long) first + count > record_capacity(record)) {return ColdResult::Rejected;}
    const Access access = restore ? Access::ReadWrite : Access::Read;
    if(!cold_begin(access)) {return ColdResult::Rejected;}
    const ColdLease lease(access);
    const size_t rec = record_bytes(record);
    const int rows_per_chunk = int(std::max<size_t>(1, std::min<size_t>(cold_chunk_bytes / rec, size_t(INT_MAX))));
    const bool device = !gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent();
    double dma_bytes = 0.;
    ColdResult result = ColdResult::Streamed;
    if(device) {
        result = cold_stream_device(base, rec, first, count, rows_per_chunk, restore, consume, produce, context, dma_bytes);
    } else {
        for(int r0 = first; r0 < first + count && result == ColdResult::Streamed; r0 += rows_per_chunk) {
            const int n = std::min(rows_per_chunk, first + count - r0);
            auto *rows = reinterpret_cast<std::byte *>(base + size_t(r0) * rec);
            if(!(restore ? produce(context, rows, r0, n) : consume(context, rows, r0, n))) {result = ColdResult::Failed;}
        }
    }
    const bool ok = result == ColdResult::Streamed;
    if(restore && (result == ColdResult::Streamed || result == ColdResult::Failed)) {
        const std::uint64_t s = ++next_pub_serial;
        for_groups(all_groups, [s](GroupState &state) {state.pub_serial = s;});
    }
#ifdef OTH_P0_SCOREBOARD
    record_cold_site(site, count, double(count) * rec, dma_bytes, restore && ok);
#else
    (void)site;
    (void)dma_bytes;
    (void)ok;
#endif
    return result;
}

} // namespace

LayoutStamp layout_stamp() {return current_layout;}

FieldPublicationStamp field_publication_stamp(FieldMask requested)
{
    std::uint64_t max_serial = 0;
    for_groups(expand(requested), [&](const GroupState &state) {
        if(state.pub_serial > max_serial) {max_serial = state.pub_serial;}
    });
    return {current_layout, max_serial};
}

Residency group_residency(FieldGroup group)
{
    if(group >= FG_COLD_ALL) {
        for(unsigned g = 0; g < FG_COLD_ALL; ++g) {
            if(group_state[g].residency == Residency::HostLeased) {return Residency::HostLeased;}
        }
        return Residency::DeviceCanonical;
    }
    return group_state[group].residency;
}

int arena_lease_pool_trim_if_idle()
{
    poll_retired_events();
    int trimmed = 0;
    for(int s = 0; s < arena_lease_pool_slots; ++s) {
        auto &slot = arena_lease_pool[s];
        if(!slot.in_use && slot.publish_seq <= producer_ring.retired_seq && slot.has_buffers()) {
            slot.reset_buffers();
            trimmed = 1;
        }
    }
    if(arena_unique_stamp.capacity() > 65536u) {
        std::vector<std::uint32_t>().swap(arena_unique_stamp);
        arena_unique_epoch = 0u;
        trimmed = 1;
    }
    return trimmed;
}

void arena_lease_pool_release()
{
    if(Kokkos::is_initialized()) {wait_for_producers();}
    pending_transient_leases.clear();
    for(int s = 0; s < arena_lease_pool_slots; ++s) {
        arena_lease_pool[s].in_use = false;
        arena_lease_pool[s].reset_buffers();
    }
    std::vector<std::uint32_t>().swap(arena_unique_stamp);
    arena_unique_epoch = 0u;
    arena_events_destroy();
}

DevicePhase device_begin(FieldMask reads, FieldMask writes, const char *site)
{
    (void)site;
    writes = expand(writes);
    reads = expand(reads) & ~writes;
    for_groups(writes, [](GroupState &state) {
        require(!state.host_readers && !state.host_writer && !state.device_readers && !state.device_writer,
                "conflicting particle arena writer");
        state.device_writer = true;
        state.residency = Residency::DeviceCanonical;
    });
    for_groups(reads, [](GroupState &state) {
        require(!state.host_writer && !state.device_writer, "conflicting particle arena reader");
        ++state.device_readers;
    });
    return {P, CellP, current_layout, writes, reads};
}

void device_end(DevicePhase &phase)
{
    require(phase.layout.generation == current_layout.generation, "stale particle arena device phase");
    std::uint64_t seq = 0;
    if(phase.writes && !gizmo_gpu_default_space_is_host()) {
        const Exec exec;
        seq = record_device_write(exec);
    }
    const std::uint64_t pub = phase.writes ? ++next_pub_serial : 0;
    for_groups(phase.writes, [&](GroupState &state) {
        state.device_writer = false;
        if(seq) {state.write_seq = seq;}
        if(pub) {state.pub_serial = pub;}
    });
    for_groups(phase.reads, [](GroupState &state) {--state.device_readers;});
    phase = {};
}

void device_cancel(DevicePhase &phase)
{
    require(phase.layout.generation == current_layout.generation, "stale particle arena device phase");
    for_groups(phase.writes, [](GroupState &state) {state.device_writer = false;});
    for_groups(phase.reads, [](GroupState &state) {--state.device_readers;});
    phase = {};
}

void note_host_write(FieldMask writes)
{
    const FieldMask expanded = expand(writes);
    if(!expanded) {return;}
    const std::uint64_t pub = ++next_pub_serial;
    for_groups(expanded, [pub](GroupState &state) {state.pub_serial = pub;});
}

bool host_acquire(FieldGroup group, Slots slots, Side index_side,
                  Access access, HostUse use, const char *site, HostFields &out)
{
    if(out.lease_ || group > FG_COLD_ALL || slots.count < 0 ||
       slots.layout.generation != current_layout.generation) {return false;}
    if(slots.count == 0) {return true;}
    const int nlocal = ghost_get_num_local();
    if(!slots.ids && (slots.first < 0 || slots.first > nlocal || slots.count > nlocal - slots.first)) {return false;}
    bool conflict = false;
    for_groups(expand(fields(group)), [&](GroupState &state) {
        conflict |= state.host_writer || state.device_writer ||
                    (access == Access::ReadWrite && (state.host_readers || state.device_readers));
    });
    if(conflict) {return false;}

    wait_for_groups(fields(group), true);
    auto lease = std::unique_ptr<Lease>(new (std::nothrow) Lease{});
    if(!lease) {return false;}
    lease->group = group;
    lease->access = access;
    lease->use = use;
    lease->count = slots.count;
    lease->gas_prefix = N_gas;
    lease->device = is_discrete_device();
    double dma_bytes = 0.;
    int acquired_pool_slot = -1;
    auto release_pool_on_error = [&]() {
        if(acquired_pool_slot >= 0) {
            arena_lease_pool[acquired_pool_slot].in_use = false;
            acquired_pool_slot = -1;
        }
    };
    try {
        using Kokkos::view_alloc;
        using Kokkos::WithoutInitializing;
        using DeviceIDs = Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        int ncols = 0;
        for(const auto &member : members) {ncols += member.group == group;}
        constexpr size_t alignment = alignof(particle_data) > alignof(gas_cell_data)
            ? alignof(particle_data) : alignof(gas_cell_data);
        size_t stride = 1;
        for(const auto &member : members) {
            if(member.group != group) {continue;}
            stride = (stride + alignment - 1) & ~(alignment - 1);
            stride += member.bytes;
        }
        stride = (stride + alignment - 1) & ~(alignment - 1);
        lease->stride = stride;
        const size_t bytes = size_t(slots.count) * stride;
        const size_t id_bytes = size_t(slots.count) * sizeof(int);
        const size_t col_bytes = size_t(ncols) * sizeof(PackedMember);

        /* Borrow a persistent pooled slot when the request fits within the per-slot cap,
         * waiting on any in-flight publish from that slot before touching its backing storage. */
        int chosen_slot = -1;
        if(bytes + id_bytes + col_bytes <= arena_lease_pool_max_slot_bytes) {
            poll_retired_events();
            for(int s = 0; s < arena_lease_pool_slots; ++s) {
                if(!arena_lease_pool[s].in_use) {
                    if(chosen_slot < 0 || arena_lease_pool[s].publish_seq <= producer_ring.retired_seq) {
                        chosen_slot = s;
                        if(arena_lease_pool[s].publish_seq <= producer_ring.retired_seq) {break;}
                    }
                }
            }
        }
        if(chosen_slot >= 0) {
            auto &slot = arena_lease_pool[chosen_slot];
            if(slot.publish_seq > producer_ring.retired_seq) {
                wait_for_seq(slot.publish_seq, true, false);
            }
            const bool need_h_ids = slot.ids.extent(0) < size_t(slots.count);
            const bool need_h_val = slot.values.extent(0) < bytes;
            const bool need_h_col = slot.columns.extent(0) < size_t(ncols);
            const bool need_d_ids = lease->device && slot.device_ids.extent(0) < size_t(slots.count);
            const bool need_d_val = lease->device && slot.device_values.extent(0) < bytes;
            const bool need_d_col = lease->device && slot.device_columns.extent(0) < size_t(ncols);
            if(need_d_ids || need_d_val || need_d_col) {
                const size_t grow_dev_bytes =
                    (need_d_val ? bytes : 0) + (need_d_ids ? id_bytes : 0) + (need_d_col ? col_bytes : 0);
                if(!gizmo_device_has_room(grow_dev_bytes, 0.5)) {return false;}
            }
            if(need_h_ids) {slot.ids = HostBuffer<int>(view_alloc(WithoutInitializing, "particle_fields_ids"), slots.count);}
            if(need_h_val) {slot.values = HostBuffer<unsigned char>(view_alloc(WithoutInitializing, "particle_fields_values"), bytes);}
            if(need_h_col) {slot.columns = HostBuffer<PackedMember>(view_alloc(WithoutInitializing, "particle_fields_columns"), ncols);}
            if(need_d_ids) {slot.device_ids = DeviceBuffer<int>(view_alloc(WithoutInitializing, "particle_fields_ids_device"), slots.count);}
            if(need_d_val) {slot.device_values = DeviceBuffer<unsigned char>(view_alloc(WithoutInitializing, "particle_fields_values_device"), bytes);}
            if(need_d_col) {slot.device_columns = DeviceBuffer<PackedMember>(view_alloc(WithoutInitializing, "particle_fields_columns_device"), ncols);}
            slot.in_use = true;
            acquired_pool_slot = chosen_slot;
            lease->pool_slot = chosen_slot;
            lease->ids = Kokkos::subview(slot.ids, std::make_pair(size_t(0), size_t(slots.count)));
            lease->values = Kokkos::subview(slot.values, std::make_pair(size_t(0), bytes));
            lease->columns = Kokkos::subview(slot.columns, std::make_pair(size_t(0), size_t(ncols)));
            if(lease->device) {
                lease->device_ids = Kokkos::subview(slot.device_ids, std::make_pair(size_t(0), size_t(slots.count)));
                lease->device_values = Kokkos::subview(slot.device_values, std::make_pair(size_t(0), bytes));
                lease->device_columns = Kokkos::subview(slot.device_columns, std::make_pair(size_t(0), size_t(ncols)));
                dma_bytes = double(bytes) + double(col_bytes);
            }
        } else {
            lease->columns = HostBuffer<PackedMember>(view_alloc(WithoutInitializing, "particle_fields_columns"), ncols);
            lease->ids = HostBuffer<int>(view_alloc(WithoutInitializing, "particle_fields_ids"), slots.count);
            lease->values = HostBuffer<unsigned char>(view_alloc(WithoutInitializing, "particle_fields_values"), bytes);
            if(lease->device) {
                if(!gizmo_device_has_room(bytes + id_bytes + col_bytes, 0.5)) {return false;}
                lease->device_values = DeviceBuffer<unsigned char>(view_alloc(WithoutInitializing, "particle_fields_values_device"), bytes);
                lease->device_ids = DeviceBuffer<int>(view_alloc(WithoutInitializing, "particle_fields_ids_device"), slots.count);
                lease->device_columns = DeviceBuffer<PackedMember>(view_alloc(WithoutInitializing, "particle_fields_columns_device"), ncols);
                dma_bytes = double(bytes) + double(col_bytes);
            }
        }
        int c = 0;
        size_t col_off = 1;
        for(const auto &member : members) {
            if(member.group != group) {continue;}
            col_off = (col_off + alignment - 1) & ~(alignment - 1);
            lease->columns(c++) = {member, col_off, false};
            col_off += member.bytes;
        }
        if(!slots.ids) {
            for(int row = 0; row < slots.count; ++row) {lease->ids(row) = slots.first + row;}
            dma_bytes += lease->device ? double(id_bytes) : 0.;
        } else if(index_side == Side::Device) {
            /* A device selection is gathered from where it lies; only the host copy crosses. */
            DeviceIDs selected(slots.ids, slots.count);
            if(lease->device) {
                Kokkos::deep_copy(lease->device_ids, selected);
                lease->ids_on_device = true;
            }
            Kokkos::deep_copy(lease->ids, selected);
            dma_bytes += double(id_bytes);
        } else {
            memcpy(lease->ids.data(), slots.ids, id_bytes);
            dma_bytes += lease->device ? double(id_bytes) : 0.;
        }
        if(!slots.ids) {
            lease->unique_rows = slots.count;
            gather(*lease);
            for(int row = 0; row < slots.count; ++row) {
                if(lease->values(size_t(row) * lease->stride)) {++lease->cell_rows;}
            }
        } else {
            /* Small-slot O(k log k) fast path avoids resizing/zeroing O(nlocal) arena_unique_stamp
             * on tiny steps after arena_lease_pool_trim_if_idle() releases stamps above 65536. */
            const bool small_slot_dedup = (slots.count <= 4096)
                                          && (size_t(slots.count) * 16u < size_t(nlocal));
            if(small_slot_dedup) {
                struct SlotRow { int id; int row; };
                SlotRow stack_sr[64];
                std::vector<SlotRow> heap_sr;
                SlotRow *sr = stack_sr;
                if(slots.count > 64) {
                    heap_sr.resize(size_t(slots.count));
                    sr = heap_sr.data();
                }
                for(int row = 0; row < slots.count; ++row) {
                    const int i = lease->ids(row);
                    if(i < 0 || i >= nlocal) {release_pool_on_error(); return false;}
                    sr[row] = {i, row};
                }
                std::sort(sr, sr + slots.count, [](const SlotRow &a, const SlotRow &b) {
                    return (a.id < b.id) || (a.id == b.id && a.row < b.row);
                });
                int unique_count = 0;
                for(int k = 0; k < slots.count; ++k) {
                    if(k > 0 && sr[k].id == sr[k - 1].id) {
                        if(access == Access::ReadWrite) {release_pool_on_error(); return false;}
                    } else {
                        ++unique_count;
                    }
                }
                lease->unique_rows = unique_count;
                gather(*lease);
                for(int k = 0; k < slots.count; ++k) {
                    if(k > 0 && sr[k].id == sr[k - 1].id) {continue;}
                    if(lease->values(size_t(sr[k].row) * lease->stride)) {++lease->cell_rows;}
                }
            } else {
                const std::uint32_t epoch = next_unique_epoch(nlocal);
                int unique_count = 0;
                for(int row = 0; row < slots.count; ++row) {
                    const int i = lease->ids(row);
                    if(i < 0 || i >= nlocal) {release_pool_on_error(); return false;}
                    if(arena_unique_stamp[size_t(i)] == epoch) {
                        if(access == Access::ReadWrite) {release_pool_on_error(); return false;}
                    } else {
                        arena_unique_stamp[size_t(i)] = epoch;
                        ++unique_count;
                    }
                }
                lease->unique_rows = unique_count;
                gather(*lease);
                const std::uint32_t cell_epoch = next_unique_epoch(nlocal);
                for(int row = 0; row < slots.count; ++row) {
                    const int i = lease->ids(row);
                    if(lease->values(size_t(row) * lease->stride) && arena_unique_stamp[size_t(i)] != cell_epoch) {
                        arena_unique_stamp[size_t(i)] = cell_epoch;
                        ++lease->cell_rows;
                    }
                }
            }
        }
    } catch(const std::exception &) {
        release_pool_on_error();
        wait_for_producers();
        return false;
    }
    for_groups(expand(fields(group)), [&](GroupState &state) {
        if(access == Access::Read) {++state.host_readers;}
        else {state.host_writer = true;}
        state.residency = Residency::HostLeased;
    });
#ifdef OTH_P0_SCOREBOARD
    OTH_HOST_ACQ_IF(true);
    const int index = static_cast<int>(use);
    if(use != HostUse::Legacy) {--oth_host_acq_hot;}
    OTH_HOT_DEP_IF(use == HostUse::Legacy && lease->device);
    ++oth_host_lease[index][0];
    oth_host_lease[index][1] += lease->unique_rows;
    double bytes = 0.;
    for(unsigned c = 0; c < lease->columns.extent(0); ++c) {
        const Member &member = lease->columns(c).member;
        bytes += double(member.bytes) * (member.record == Record::Cell ? lease->cell_rows : lease->unique_rows);
    }
    oth_host_lease[index][2] += bytes;
    record_lease_site(*lease, site, bytes, dma_bytes, nlocal, N_gas);
#else
    (void)site;
    (void)dma_bytes;
#endif
    out.lease_ = lease.release();
    return true;
}

HostFields::~HostFields()
{
#ifndef NDEBUG
    if(auto *lease = static_cast<Lease *>(lease_)) {
        for(unsigned c = 0; c < lease->columns.extent(0); ++c) {
            require(!lease->columns(c).edited, "unpublished particle arena edit");
        }
    }
#endif
    discard();
}

const int *HostFields::slots() const
{
    const auto *lease = static_cast<Lease *>(lease_);
    return lease ? lease->ids.data() : nullptr;
}

int HostFields::size() const
{
    const auto *lease = static_cast<Lease *>(lease_);
    return lease ? lease->count : 0;
}

bool HostFields::has_cell(int row) const
{
    const auto *lease = static_cast<Lease *>(lease_);
    return lease && row >= 0 && row < lease->count && lease->values(size_t(row) * lease->stride);
}

ConstColumn HostFields::read(Record record, size_t member_offset) const
{
    auto *lease = static_cast<Lease *>(lease_);
    const auto *col = find_member(lease, record, member_offset);
    return col ? ConstColumn{reinterpret_cast<const std::byte *>(lease->values.data() + col->offset), lease->stride}
               : ConstColumn{};
}

Column HostFields::edit(Record record, size_t member_offset)
{
    auto *lease = static_cast<Lease *>(lease_);
    auto *col = find_member(lease, record, member_offset);
    if(!col || lease->access != Access::ReadWrite) {return {};}
    col->edited = true;
    lease->whole_rows = true;
    return {reinterpret_cast<std::byte *>(lease->values.data() + col->offset), lease->stride};
}

std::byte *HostFields::edit_row(Record record, size_t member_offset, int row)
{
    auto *lease = static_cast<Lease *>(lease_);
    if(!lease || lease->access != Access::ReadWrite || row < 0 || row >= lease->count) {return nullptr;}
    const size_t packed = size_t(row) * lease->stride;
    if(record == Record::Cell && !lease->values(packed)) {return nullptr;}
    auto *col = find_member(lease, record, member_offset);
    if(!col) {return nullptr;}
    col->edited = true;
    if(!lease->whole_rows) {
        try {
            if(lease->row_edited.empty()) {lease->row_edited.assign(size_t(lease->count), 0);}
            if(!lease->row_edited[size_t(row)]) {
                lease->edited_rows.push_back(row);
                lease->row_edited[size_t(row)] = 1;
            }
        } catch(const std::bad_alloc &) {
            lease->whole_rows = true;  // publish every leased row instead: more bytes, same result
        }
    }
    return reinterpret_cast<std::byte *>(lease->values.data() + packed + col->offset);
}

void HostFields::discard()
{
    std::unique_ptr<Lease> lease(static_cast<Lease *>(lease_));
    lease_ = nullptr;
    if(lease) {
        if(lease->pool_slot >= 0) {arena_lease_pool[lease->pool_slot].in_use = false;}
        release_lease(*lease);
    }
}

void HostFields::publish()
{
    std::unique_ptr<Lease> lease(static_cast<Lease *>(lease_));
    lease_ = nullptr;
    if(!lease) {return;}
    release_lease(*lease);
    bool edited = false;
    for(unsigned c = 0; c < lease->columns.extent(0); ++c) {edited |= lease->columns(c).edited;}
    if(!edited) {
        if(lease->pool_slot >= 0) {arena_lease_pool[lease->pool_slot].in_use = false;}
        return;
    }
    int rows = 0, cell_rows = 0;
    double dma_bytes = 0.;
    try {
        publish_rows(*lease, rows, cell_rows, dma_bytes);
    } catch(const std::exception &) {
        if(rows > 0) {
            const std::uint64_t pub = ++next_pub_serial;
            for_groups(expand(fields(lease->group)), [pub](GroupState &state) {state.pub_serial = pub;});
        }
        wait_for_producers();
        if(lease->pool_slot >= 0) {arena_lease_pool[lease->pool_slot].in_use = false;}
        gizmo_request_controlled_stop(7726, "particle arena scatter failed", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(rows > 0) {
        const std::uint64_t pub = ++next_pub_serial;
        for_groups(expand(fields(lease->group)), [pub](GroupState &state) {state.pub_serial = pub;});
    }
#ifdef OTH_P0_SCOREBOARD
    double bytes = 0.;
    for(unsigned c = 0; c < lease->columns.extent(0); ++c) {
        const auto &column = lease->columns(c);
        if(column.edited) {bytes += double(column.member.record == Record::Cell ? cell_rows : rows) * column.member.bytes;}
    }
    oth_host_publish[0] += rows;
    oth_host_publish[1] += bytes;
    if(lease->site_index >= 0 && lease->site_index < int(lease_sites.size())) {
        double *value = lease_sites[lease->site_index].value;
        value[SITE_PUBLISHED_ROWS] += rows;
        value[SITE_PUBLISHED_BYTES] += bytes;
        value[SITE_DMA_BYTES] += dma_bytes;
    }
#else
    (void)cell_rows;
    (void)dma_bytes;
#endif
    if(lease->device && rows > 0) {
        const Exec exec;
        const std::uint64_t seq = record_device_write(exec);
        for_groups(expand(fields(lease->group)), [&](GroupState &state) {state.write_seq = seq;});
        if(lease->pool_slot >= 0) {
            auto &slot = arena_lease_pool[lease->pool_slot];
            slot.publish_seq = seq;
            slot.in_use = false;
        } else {
            try {
                pending_transient_leases.emplace_back(seq, std::move(lease));
            } catch(const std::bad_alloc &) {
                wait_for_producers();
            }
        }
    } else if(lease->pool_slot >= 0) {
        arena_lease_pool[lease->pool_slot].in_use = false;
    }
}

void note_module_scan(const char *site, long long rows)
{
#ifdef OTH_P0_SCOREBOARD
    if(LeaseSite *entry = lease_site(site, FG_COLD_ALL, HostUse::Module, nullptr)) {
        ++entry->value[SITE_SCANS];
        entry->value[SITE_SCAN_ROWS] += double(rows);
    }
    note_module_violation(site, "scan", double(rows), double(ActiveParticleList.size()));
#else
    (void)site;
    (void)rows;
#endif
}

ColdResult cold_read(Record record, int first, int count, const char *site, ColdConsume consume, void *context)
{
    return cold_stream(record, first, count, site, false, consume, nullptr, context);
}

ColdResult cold_restore(Record record, int first, int count, const char *site, ColdProduce produce, void *context)
{
    return cold_stream(record, first, count, site, true, nullptr, produce, context);
}

/* cold_count_types' bounded-staging fallback: each streamed row's Type is copied out of its bytes. */
static bool cold_count_streamed_types(void *context, const std::byte *rows, int first_row, int nrows)
{
    (void)first_row;
    auto *counts = static_cast<long long *>(context);
    for(int n = 0; n < nrows; n++) {
        decltype(particle_data::Type) type;
        memcpy(&type, rows + (size_t)n * sizeof(particle_data) + offsetof(particle_data, Type), sizeof(type));
        if(type >= 0 && type < 6) {counts[type]++;}
    }
    return true;
}

ColdResult cold_count_types(int first, int count, const char *site, long long counts[6])
{
    for(int t = 0; t < 6; t++) {counts[t] = 0;}
    if(first < 0 || count < 0) {return ColdResult::Rejected;}
    if(count == 0) {return ColdResult::Streamed;}
    if(!P || (long long) first + count > record_capacity(Record::Particle)) {return ColdResult::Rejected;}
    if(!cold_begin(Access::Read)) {return ColdResult::Rejected;}
    ColdResult result = ColdResult::Streamed;
    bool stage = false;  // a recoverable device failure (an allocation) with the queue drained: stream instead
    {
        const ColdLease lease(Access::Read);
        if(!gizmo_gpu_default_space_is_host() && !gizmo_gpu_memory_is_host_coherent()) {
            TypeCount f;
            f.p = P;
            f.first = first;
            try {
                Kokkos::View<long long *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rv(counts, 6);
                Kokkos::parallel_reduce("particle_arena_count_types", Kokkos::RangePolicy<Exec>(0, count), f, rv);
                Kokkos::fence("particle_arena_count_types");
                if(gizmo_gpu_check_last_error("particle_arena_count_types", count)) {result = ColdResult::Rejected;}
            } catch(const std::bad_alloc &) {
                stage = true;
            } catch(const std::exception &) {
                result = ColdResult::Rejected;  // an undrained device error: the records cannot be read anywhere
            }
            if(result != ColdResult::Streamed || stage) {
                try {Kokkos::fence("particle_arena_count_types_failed");}
                catch(...) {stage = false; result = ColdResult::Rejected;}
            }
        } else {
            for(int k = first; k < first + count; k++) {
                const int type = P[k].Type;
                if(type >= 0 && type < 6) {counts[type]++;}
            }
        }
    }
    if(stage) {
        for(int t = 0; t < 6; t++) {counts[t] = 0;}
        result = cold_read(Record::Particle, first, count, site, cold_count_streamed_types, counts) == ColdResult::Streamed
               ? ColdResult::Streamed : ColdResult::Rejected;
    }
    long long counted = 0;
    for(int t = 0; t < 6; t++) {counted += counts[t];}
    if(result == ColdResult::Streamed && counted != count) {result = ColdResult::Rejected;}  // a Type outside 0..5
    if(result != ColdResult::Streamed) {for(int t = 0; t < 6; t++) {counts[t] = 0;}}
#ifdef OTH_P0_SCOREBOARD
    if(!stage) {record_cold_site(site, count, double(count) * sizeof(particle_data::Type), 0., false);}
#else
    (void)site;
#endif
    return result;
}

void cold_staging_release()
{
    for(ColdStaging &set : cold_staging) {
        if(!set.busy) {set = ColdStaging{};}
    }
}

#ifdef OTH_P0_SCOREBOARD
void report_host_leases()
{
    if(ThisTask != 0) {return;}
    for(const auto &entry : lease_sites) {
        const double *value = entry.value;
        printf("..oth_lease_site rank=0 site=%s group=%s use=%s calls=%.0f rows=%.0f bytes=%.0f published_rows=%.0f published_bytes=%.0f\n",
               entry.site.c_str(), group_names[entry.group], use_names[static_cast<int>(entry.use)],
               value[SITE_CALLS], value[SITE_ROWS], value[SITE_BYTES], value[SITE_PUBLISHED_ROWS], value[SITE_PUBLISHED_BYTES]);
    }
}

void reduce_host_lease_sites()
{
    struct SiteWire {
        char site[64];
        int group, use;
        double value[SITE_VALUES];
    };
    /* Every gather is entered by all ranks or by none: each rank's allocations for the next one are
       agreed on first, so a refusal anywhere (rank 0's receive buffers included) skips the report
       everywhere instead of stranding peers in a collective or undercounting a rank's sites. */
    auto all_ok = [](int ok) {
        int everywhere = 0;
        MPI_Allreduce(&ok, &everywhere, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(!everywhere && ThisTask == 0) {printf("..oth_module_sites skipped: a rank could not allocate the site report\n");}
        return everywhere != 0;
    };
    std::vector<SiteWire> local;
    std::vector<int> counts, offsets;
    int ok = 1;
    try {
        local.resize(lease_sites.size());
        if(ThisTask == 0) {counts.resize(NTask); offsets.resize(NTask);}
    } catch(const std::bad_alloc &) {
        ok = 0;
    }
    ok &= lease_sites.size() * sizeof(SiteWire) <= size_t(INT_MAX);
    if(!all_ok(ok)) {return;}
    for(size_t k = 0; k < local.size(); ++k) {
        SiteWire &wire = local[k];
        memset(&wire, 0, sizeof(wire));
        snprintf(wire.site, sizeof(wire.site), "%s", lease_sites[k].site.c_str());
        wire.group = lease_sites[k].group;
        wire.use = static_cast<int>(lease_sites[k].use);
        memcpy(wire.value, lease_sites[k].value, sizeof(wire.value));
    }
    const int local_bytes = int(local.size() * sizeof(SiteWire));
    MPI_Gather(&local_bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    long long total = 0;
    std::vector<SiteWire> all;
    if(ThisTask == 0) {
        for(int t = 0; t < NTask; ++t) {offsets[t] = int(std::min<long long>(total, INT_MAX)); total += counts[t];}
        try {
            if(total > INT_MAX) {ok = 0;}
            else {all.resize(size_t(total) / sizeof(SiteWire));}
        } catch(const std::bad_alloc &) {
            ok = 0;
        }
    }
    if(!all_ok(ok)) {return;}
    MPI_Gatherv(local.data(), local_bytes, MPI_BYTE, all.data(), counts.data(), offsets.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
    if(ThisTask != 0) {return;}
    struct Merged {
        SiteWire wire;
        int ranks;
    };
    std::vector<Merged> merged;
    double totals[SITE_VALUES] = {};
    try {  // rank 0 alone from here: a refusal cannot strand a peer
        for(const SiteWire &wire : all) {
            auto entry = std::find_if(merged.begin(), merged.end(), [&](const Merged &m) {
                return m.wire.group == wire.group && m.wire.use == wire.use && strcmp(m.wire.site, wire.site) == 0;
            });
            if(entry == merged.end()) {
                merged.push_back({wire, 1});
            } else {
                ++entry->ranks;
                for(int v = 0; v < SITE_VALUES; ++v) {
                    entry->wire.value[v] = v == SITE_MAX_ROWS ? std::max(entry->wire.value[v], wire.value[v])
                                                              : entry->wire.value[v] + wire.value[v];
                }
            }
            if(wire.use != static_cast<int>(HostUse::Legacy)) {
                for(int v = 0; v < SITE_VALUES; ++v) {totals[v] += v == SITE_MAX_ROWS ? 0. : wire.value[v];}
            }
        }
    } catch(const std::bad_alloc &) {
        printf("..oth_module_sites skipped: rank 0 could not allocate the merged report\n");
        return;
    }
    for(const Merged &m : merged) {
        const double *value = m.wire.value;
        printf("..oth_module_site site=%s group=%s use=%s ranks=%d calls=%.0f rows=%.0f max_rows=%.0f bytes=%.0f dma_bytes=%.0f "
               "published_rows=%.0f published_bytes=%.0f beyond_active=%.0f whole_owned=%.0f whole_gas=%.0f scans=%.0f scan_rows=%.0f\n",
               m.wire.site, group_names[m.wire.group], use_names[m.wire.use], m.ranks, value[SITE_CALLS], value[SITE_ROWS],
               value[SITE_MAX_ROWS], value[SITE_BYTES], value[SITE_DMA_BYTES], value[SITE_PUBLISHED_ROWS],
               value[SITE_PUBLISHED_BYTES], value[SITE_BEYOND_ACTIVE], value[SITE_WHOLE_OWNED], value[SITE_WHOLE_GAS],
               value[SITE_SCANS], value[SITE_SCAN_ROWS]);
    }
    printf("..oth_module_violations ranks=%d beyond_active=%.0f whole_owned=%.0f whole_gas=%.0f scans=%.0f scan_rows=%.0f\n",
           NTask, totals[SITE_BEYOND_ACTIVE], totals[SITE_WHOLE_OWNED], totals[SITE_WHOLE_GAS],
           totals[SITE_SCANS], totals[SITE_SCAN_ROWS]);
}
#endif

void wait_host_ready(FieldMask mask, const char *site)
{
    (void)site;
    gpu_finish_first_halfstep_kick(false);
    const FieldMask expanded = expand(mask);
    if(expanded & (fields(FG_GEOM) | fields(FG_TIMEBIN))) {
        ghost_corridor_plan_drain_prepared();
    }
    for_groups(expanded, [](const GroupState &state) {
        require(!state.device_writer, "host readiness wait with an active device writer");
    });
    if(Kokkos::is_initialized()) {wait_for_groups(expanded, false);}
    if(expanded & (fields(FG_GEOM) | fields(FG_HYDRO_PRIM) | fields(FG_THERM_COOL) | fields(FG_RT))) {
        gpu_finish_second_halfstep_kick(false);
    }
}

void layout_drain(const char *site)
{
    (void)site;
    gpu_finish_first_halfstep_kick(false);
    ghost_corridor_plan_drain_prepared();
    for(const auto &state : group_state) {
        require(!state.host_readers && !state.host_writer && !state.device_readers && !state.device_writer,
                "particle layout change with a live authority lease");
    }
    if(Kokkos::is_initialized()) {wait_for_producers();}
    gpu_finish_second_halfstep_kick(false);
}

void layout_changed(const char *site)
{
    (void)site;
    ++current_layout.generation;
}

} // namespace particle_arena

/* Under UVM-canonical particles, P[] and CellP[] live in
 * Kokkos::SharedSpace and the arena is a pure pointer alias. Acquire copies
 * pointers; invalidate / mark_clean / refresh are pure no-ops kept
 * as stable API for callers. The prior debug-guard infrastructure
 * (per-acquire serial counters, per-call-site tracking strings) was removed
 * since the byte-compare guard it served is unreachable under the alias
 * scheme. */
static struct particle_data *arena_P     = NULL;
static struct gas_cell_data *arena_CellP = NULL;
static int arena_capacity_ = 0;
static int arena_valid_    = 0;

#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
static long let_topology_generation = -1;
static long let_moment_refresh_generation = -1;
#endif

extern "C" void gpu_particles_arena_set_site(const char *site)
{
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    if(!site || site[0] != 'g') {return;}
    /* The topology pass starts a fresh attempt, including when a retry
     * shares the published generation. A refresh of the standing tree cannot
     * authorize a future build that skips its own refresh. */
    if(strcmp(site, "gpu_topology_emit_bfs") == 0) {
        let_topology_generation = force_treebuild_generation();
        let_moment_refresh_generation = -1;
    } else if(strcmp(site, "gpu_moment_refresh(pre-precompute)") == 0) {
        const long generation = force_treebuild_generation();
        if(let_topology_generation == generation) {let_moment_refresh_generation = generation;}
    }
#else
    (void) site;
#endif
}

extern "C" int gpu_particles_arena_take_let_moment_refresh(void)
{
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    const bool current = let_moment_refresh_generation == force_treebuild_generation();
    let_topology_generation = let_moment_refresh_generation = -1;
    return current;
#else
    return 0;
#endif
}

extern "C" void gpu_particles_arena_acquire(int min_capacity,
                                            struct particle_data *P_host,
                                            struct gas_cell_data *CellP_host)
{
    /* Tiny-N corridor counter: increments on API entry. Mode B paths in
     * run_neighbor_loop must NOT enter this function. See
     * declarations/lifecycle_counters.h. */
    g_gpu_arena_acquire_counter++;

    if(min_capacity <= 0) {min_capacity = 1;}
    arena_P         = P_host;
    arena_CellP     = CellP_host;
    arena_capacity_ = min_capacity;
    arena_valid_    = 1;
}

extern "C" void gpu_particles_arena_invalidate(void) {}

extern "C" void gpu_particles_arena_mark_clean_after_scatter(const char *site)
{
    (void)site;
}

extern "C" void gpu_particles_arena_refresh_from_host(int min_capacity,
                                                     struct particle_data *P_host,
                                                     struct gas_cell_data *CellP_host,
                                                     const char *site)
{
    (void)min_capacity; (void)P_host; (void)CellP_host; (void)site;
}

/* ---- compact staging buffers (see the contract in gpu_particles_arena.h) ---- */

/* Persistent grow-only pinned staging pool: avoids per-call hipMalloc/hipFree/munmap
 * churn and pageable DMA bounce copies across cooling and drift batches. Handed back
 * before Kokkos::finalize() via particle_staging_pool_release(). */
static struct ParticleStagingBatch g_stage_pool = {NULL, NULL, NULL, NULL, NULL, 0, 0, 0};
static int g_stage_pool_in_use = 0;
static int g_stage_pool_pinned = 0;
/* Second pinned host-only staging slot for double-buffered async host/GPU pipelining
 * (shares the primary batch's single device allocation -> zero extra GPU HBM). */
static struct ParticleStagingBatch g_stage_host2 = {NULL, NULL, NULL, NULL, NULL, 0, 0, 0};
static int g_stage_host2_in_use = 0;
static int g_stage_host2_pinned = 0;

static void *particle_staging_alloc_pinned_host(size_t nbytes, const char *label)
{
    try { return Kokkos::kokkos_malloc<GIZMO_KOKKOS_PINNED_HOST_SPACE>(label ? label : "particle_staging_pinned", nbytes); }
    catch(const std::exception &) { return NULL; }
}

static void particle_staging_free_raw(struct ParticleStagingBatch *batch, int is_pinned)
{
    if(!batch) {return;}
    if(is_pinned) {
        if(batch->host_P)    {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(batch->host_P);    batch->host_P    = NULL;}
        if(batch->host_Cell) {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(batch->host_Cell); batch->host_Cell = NULL;}
    } else {
        delete[] batch->host_P;    batch->host_P    = NULL;
        delete[] batch->host_Cell; batch->host_Cell = NULL;
    }
    delete[] batch->index;     batch->index     = NULL;
    if(batch->dev_P)    {Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(batch->dev_P);    batch->dev_P    = NULL;}
    if(batch->dev_Cell) {Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(batch->dev_Cell); batch->dev_Cell = NULL;}
    batch->capacity = batch->count = batch->gas_count = 0;
}

static void particle_staging_free_host2(void)
{
    if(g_stage_host2_pinned) {
        if(g_stage_host2.host_P)    {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(g_stage_host2.host_P);    g_stage_host2.host_P    = NULL;}
        if(g_stage_host2.host_Cell) {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(g_stage_host2.host_Cell); g_stage_host2.host_Cell = NULL;}
    } else {
        delete[] g_stage_host2.host_P;    g_stage_host2.host_P    = NULL;
        delete[] g_stage_host2.host_Cell; g_stage_host2.host_Cell = NULL;
    }
    delete[] g_stage_host2.index; g_stage_host2.index = NULL;
    g_stage_host2.dev_P = NULL; g_stage_host2.dev_Cell = NULL;
    g_stage_host2.capacity = g_stage_host2.count = g_stage_host2.gas_count = 0;
    g_stage_host2_pinned = 0;
}

/* Reclaim the idle persistent staging pool under memory pressure. Returns 1 if
 * resident storage was actually released, so callers can retry the failed alloc once. */
extern "C" int particle_staging_pool_trim_if_idle(void)
{
    int trimmed = 0;
    if(!g_stage_pool_in_use && (g_stage_pool.host_P || g_stage_pool.host_Cell
                                || g_stage_pool.index || g_stage_pool.dev_P || g_stage_pool.dev_Cell))
    {
        particle_staging_free_raw(&g_stage_pool, g_stage_pool_pinned);
        g_stage_pool_pinned = 0;
        trimmed = 1;
    }
    if(!g_stage_host2_in_use && (g_stage_host2.host_P || g_stage_host2.host_Cell || g_stage_host2.index))
    {
        particle_staging_free_host2();
        trimmed = 1;
    }
    if(particle_arena::arena_lease_pool_trim_if_idle()) {trimmed = 1;}
    return trimmed;
}

extern "C" void particle_staging_pool_release(void)
{
    particle_staging_free_host2();
    g_stage_host2_in_use = 0;
    particle_staging_free_raw(&g_stage_pool, g_stage_pool_pinned);
    g_stage_pool_in_use = 0;
    g_stage_pool_pinned = 0;
    particle_arena::arena_lease_pool_release();
    particle_arena::cold_staging_release();
}

/* Explicit per-rank combined pinned-host retention budget covering BOTH the primary staging
 * pool and the optional double-buffering partner. Enforced whenever the primary grows or either
 * slot returns to the pool: evicts an idle partner first, and releases an idle primary if it
 * alone exceeds the cap so heavy multi-physics configs do not park excess page-locked RAM. */
static const size_t PARTICLE_STAGING_COMBINED_PINNED_RETAIN_BUDGET_BYTES = 800ULL * 1024ULL * 1024ULL;

static void particle_staging_enforce_pinned_retain_budget(void)
{
    const size_t elem_bytes = sizeof(struct particle_data) + sizeof(struct gas_cell_data);
    const size_t primary_bytes = (g_stage_pool_pinned && g_stage_pool.host_P)
                               ? ((size_t)g_stage_pool.capacity * elem_bytes) : 0;
    const size_t partner_bytes = (g_stage_host2_pinned && g_stage_host2.host_P)
                               ? ((size_t)g_stage_host2.capacity * elem_bytes) : 0;
    if(primary_bytes + partner_bytes > PARTICLE_STAGING_COMBINED_PINNED_RETAIN_BUDGET_BYTES)
    {
        if(!g_stage_host2_in_use && g_stage_host2.host_P)
        {
            particle_staging_free_host2();
        }
        if(!g_stage_pool_in_use && primary_bytes > PARTICLE_STAGING_COMBINED_PINNED_RETAIN_BUDGET_BYTES)
        {
            particle_staging_free_raw(&g_stage_pool, g_stage_pool_pinned);
            g_stage_pool_pinned = 0;
        }
    }
}

extern "C" int particle_staging_acquire(struct ParticleStagingBatch *batch, int capacity)
{
    if(!batch) {return 0;}
    /* Free anything the batch is already holding, so re-acquiring cannot strand the
       previous buffers. Requires the caller to have zero-initialised it once. */
    particle_staging_release(batch);
    if(capacity <= 0) {capacity = 1;}

    /* Primary path: borrow from the persistent pinned pool (O(1) reuse when capacity fits). */
    if(!g_stage_pool_in_use)
    {
        if(g_stage_pool.capacity >= capacity && g_stage_pool.host_P && g_stage_pool.host_Cell
           && g_stage_pool.index && g_stage_pool.dev_P && g_stage_pool.dev_Cell)
        {
            g_stage_pool_in_use = 1;
            *batch = g_stage_pool;
            batch->count = batch->gas_count = 0;
            return 1;
        }
        particle_staging_free_raw(&g_stage_pool, g_stage_pool_pinned);
        g_stage_pool_pinned = 0;

        struct ParticleStagingBatch fresh = {NULL, NULL, NULL, NULL, NULL, 0, 0, 0};
        int pinned = 0;
        fresh.host_P    = (struct particle_data *) particle_staging_alloc_pinned_host(
                              (size_t)capacity * sizeof(struct particle_data), "particle_staging_hP");
        fresh.host_Cell = (struct gas_cell_data *) particle_staging_alloc_pinned_host(
                              (size_t)capacity * sizeof(struct gas_cell_data), "particle_staging_hCell");
        if(fresh.host_P && fresh.host_Cell)
        {
            pinned = 1;
        }
        else
        {
            if(fresh.host_P)    {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(fresh.host_P);    fresh.host_P    = NULL;}
            if(fresh.host_Cell) {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(fresh.host_Cell); fresh.host_Cell = NULL;}
            try {
                fresh.host_P    = new struct particle_data[(size_t)capacity];
                fresh.host_Cell = new struct gas_cell_data[(size_t)capacity];
            }
            catch(const std::exception &) { particle_staging_free_raw(&fresh, 0); return 0; }
        }
        try { fresh.index = new int[(size_t)capacity]; }
        catch(const std::exception &) { particle_staging_free_raw(&fresh, pinned); return 0; }
        fresh.dev_P    = (struct particle_data *) gizmo_gpu_alloc_device(
                             (size_t)capacity * sizeof(struct particle_data), "particle_staging_P");
        fresh.dev_Cell = (struct gas_cell_data *) gizmo_gpu_alloc_device(
                             (size_t)capacity * sizeof(struct gas_cell_data), "particle_staging_Cell");
        if(!fresh.host_P || !fresh.host_Cell || !fresh.index || !fresh.dev_P || !fresh.dev_Cell)
            { particle_staging_free_raw(&fresh, pinned); return 0; }
        fresh.capacity = capacity;
        g_stage_pool = fresh;
        g_stage_pool_pinned = pinned;
        g_stage_pool_in_use = 1;
        particle_staging_enforce_pinned_retain_budget();
        *batch = g_stage_pool;
        batch->count = batch->gas_count = 0;
        return 1;
    }

    /* Fallback path if a second batch is ever acquired while the pool is in use. */
    try {
        batch->host_P    = new struct particle_data[(size_t)capacity];
        batch->host_Cell = new struct gas_cell_data[(size_t)capacity];
        batch->index     = new int[(size_t)capacity];
    }
    catch(const std::exception &) { particle_staging_free_raw(batch, 0); return 0; }
    batch->dev_P    = (struct particle_data *) gizmo_gpu_alloc_device(
                          (size_t)capacity * sizeof(struct particle_data), "particle_staging_P");
    batch->dev_Cell = (struct gas_cell_data *) gizmo_gpu_alloc_device(
                          (size_t)capacity * sizeof(struct gas_cell_data), "particle_staging_Cell");
    if(!batch->host_P || !batch->host_Cell || !batch->index || !batch->dev_P || !batch->dev_Cell)
        { particle_staging_free_raw(batch, 0); return 0; }
    batch->capacity = capacity;
    return 1;
}

extern "C" void particle_staging_release(struct ParticleStagingBatch *batch)
{
    if(!batch) {return;}
    if(g_stage_pool_in_use && batch->dev_P && batch->dev_P == g_stage_pool.dev_P)
    {
        g_stage_pool_in_use = 0;
        particle_staging_enforce_pinned_retain_budget();
        batch->host_P = NULL; batch->host_Cell = NULL;
        batch->dev_P  = NULL; batch->dev_Cell  = NULL;
        batch->index  = NULL;
        batch->capacity = batch->count = batch->gas_count = 0;
        return;
    }
    particle_staging_free_raw(batch, 0);
}

using UmHostP   = Kokkos::View<struct particle_data*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using UmHostC   = Kokkos::View<struct gas_cell_data*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using UmPinnedP = Kokkos::View<struct particle_data*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using UmPinnedC = Kokkos::View<struct gas_cell_data*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using UmDevP    = Kokkos::View<struct particle_data*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using UmDevC    = Kokkos::View<struct gas_cell_data*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

static inline int particle_staging_host_is_pinned(const struct ParticleStagingBatch *batch)
{
    return (g_stage_pool_pinned && batch->host_P == g_stage_pool.host_P)
        || (g_stage_host2_pinned && batch->host_P == g_stage_host2.host_P);
}

extern "C" int particle_staging_acquire_host_partner(const struct ParticleStagingBatch *primary,
                                                     int capacity,
                                                     struct ParticleStagingBatch *partner)
{
    if(!primary || !partner || capacity <= 0 || capacity > primary->capacity
       || !primary->dev_P || !primary->dev_Cell) {return 0;}
    if(!particle_staging_host_is_pinned(primary)) {return 0;}
    if(g_stage_host2_in_use) {return 0;}
    if(g_stage_host2.capacity < capacity || !g_stage_host2.host_P || !g_stage_host2.host_Cell || !g_stage_host2.index)
    {
        particle_staging_free_host2();
        g_stage_host2.host_P = (struct particle_data *) particle_staging_alloc_pinned_host(
                                   (size_t)capacity * sizeof(struct particle_data), "particle_staging_hP2");
        g_stage_host2.host_Cell = (struct gas_cell_data *) particle_staging_alloc_pinned_host(
                                   (size_t)capacity * sizeof(struct gas_cell_data), "particle_staging_hCell2");
        if(!g_stage_host2.host_P || !g_stage_host2.host_Cell)
        {
            g_stage_host2_pinned = 1;   /* free any partial pinned allocation cleanly */
            particle_staging_free_host2();
            return 0;
        }
        g_stage_host2_pinned = 1;
        try { g_stage_host2.index = new int[(size_t)capacity]; }
        catch(const std::exception &) { particle_staging_free_host2(); return 0; }
        g_stage_host2.capacity = capacity;
    }
    g_stage_host2_in_use = 1;
    *partner = g_stage_host2;
    partner->dev_P    = primary->dev_P;
    partner->dev_Cell = primary->dev_Cell;
    partner->capacity = capacity;
    partner->count = partner->gas_count = 0;
    return 1;
}

extern "C" void particle_staging_release_host_partner(struct ParticleStagingBatch *partner)
{
    if(!partner) {return;}
    if(g_stage_host2_in_use && partner->host_P && partner->host_P == g_stage_host2.host_P)
    {
        g_stage_host2_in_use = 0;
        particle_staging_enforce_pinned_retain_budget();
    }
    partner->host_P = NULL; partner->host_Cell = NULL;
    partner->dev_P  = NULL; partner->dev_Cell  = NULL;
    partner->index  = NULL;
    partner->capacity = partner->count = partner->gas_count = 0;
}

extern "C" int particle_staging_pack_host(struct ParticleStagingBatch *batch, const int *idx, int n,
                                          struct particle_data *pp, struct gas_cell_data *cell)
{
    if(!batch) {return 0;}
    batch->count = batch->gas_count = 0;
    if(!idx || !pp || n <= 0) {return 0;}
    if(n > batch->capacity) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "particle staging: asked to stage %d elements into %d slots",
                 n, batch->capacity);
        gizmo_request_controlled_stop(7718, msg, __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }

    int n_gas = 0, tail = n, k;
    for(k = 0; k < n; k++)
    {
        if(pp[idx[k]].Type == 0) {batch->index[n_gas++] = idx[k];}
        else                     {batch->index[--tail]  = idx[k];}
    }
    if(n_gas > 0 && !cell) {
        gizmo_request_controlled_stop(7719, "particle staging: gas particles staged but CellP is null",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }

    batch->count     = n;
    batch->gas_count = n_gas;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int j = 0; j < n; j++)
    {
        const int i = batch->index[j];
        batch->host_P[j] = pp[i];
        if(j < n_gas) {batch->host_Cell[j] = cell[i];}
    }
    return 1;
}

extern "C" int particle_staging_h2d_async(struct ParticleStagingBatch *batch)
{
    if(!batch || batch->count <= 0) {return 1;}
    const int n = batch->count, n_gas = batch->gas_count;
    const Kokkos::DefaultExecutionSpace exec;
    try {
        if(particle_staging_host_is_pinned(batch)) {
            Kokkos::deep_copy(exec, UmDevP(batch->dev_P, (size_t)n), UmPinnedP(batch->host_P, (size_t)n));
            if(n_gas > 0) {Kokkos::deep_copy(exec, UmDevC(batch->dev_Cell, (size_t)n_gas), UmPinnedC(batch->host_Cell, (size_t)n_gas));}
        } else {
            Kokkos::deep_copy(exec, UmDevP(batch->dev_P, (size_t)n), UmHostP(batch->host_P, (size_t)n));
            if(n_gas > 0) {Kokkos::deep_copy(exec, UmDevC(batch->dev_Cell, (size_t)n_gas), UmHostC(batch->host_Cell, (size_t)n_gas));}
        }
        return 1;
    }
    catch(const std::exception &) { return 0; }
}

extern "C" int particle_staging_d2h_async(struct ParticleStagingBatch *batch)
{
    if(!batch || batch->count <= 0) {return 1;}
    const int n = batch->count, n_gas = batch->gas_count;
    const Kokkos::DefaultExecutionSpace exec;
    try {
        if(particle_staging_host_is_pinned(batch)) {
            Kokkos::deep_copy(exec, UmPinnedP(batch->host_P, (size_t)n), UmDevP(batch->dev_P, (size_t)n));
            if(n_gas > 0) {Kokkos::deep_copy(exec, UmPinnedC(batch->host_Cell, (size_t)n_gas), UmDevC(batch->dev_Cell, (size_t)n_gas));}
        } else {
            Kokkos::deep_copy(exec, UmHostP(batch->host_P, (size_t)n), UmDevP(batch->dev_P, (size_t)n));
            if(n_gas > 0) {Kokkos::deep_copy(exec, UmHostC(batch->host_Cell, (size_t)n_gas), UmDevC(batch->dev_Cell, (size_t)n_gas));}
        }
        return 1;
    }
    catch(const std::exception &) { return 0; }
}

extern "C" void particle_staging_unpack_host(struct ParticleStagingBatch *batch,
                                             struct particle_data *pp, struct gas_cell_data *cell)
{
    if(!batch || !pp || batch->count <= 0) {return;}
    const int n = batch->count, n_gas = batch->gas_count;
    if(n_gas > 0 && !cell) {return;}

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int j = 0; j < n; j++)
    {
        const int i = batch->index[j];
        pp[i] = batch->host_P[j];
        if(j < n_gas) {cell[i] = batch->host_Cell[j];}
    }
}

extern "C" int particle_staging_gather(struct ParticleStagingBatch *batch, const int *idx, int n,
                                       struct particle_data *pp, struct gas_cell_data *cell)
{
    if(!particle_staging_pack_host(batch, idx, n, pp, cell)) {return 0;}
    /* Construct fence label before queueing GPU work so label allocation cannot fail
     * after a copy is already in flight. */
    std::string fence_label;
    try { fence_label = "stg_gather"; }
    catch(const std::exception &e) {
        char msg[256];
        snprintf(msg, sizeof(msg), "particle staging gather label alloc failed: %s", e.what());
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        batch->count = batch->gas_count = 0;
        return 0;
    }
    const int copy_ok = particle_staging_h2d_async(batch);
    /* Always drain the submitting execution space even if the second copy threw,
     * so any already-enqueued particle copy completes before returning. If the
     * fence itself fails, device completion is unknown -> fail-fast per gizmo_fatal.h
     * rather than letting callers reuse/free buffers or run Kokkos::finalize(). */
    try { Kokkos::DefaultExecutionSpace().fence(fence_label); }
    catch(const std::exception &e) {
        char msg[256];
        snprintf(msg, sizeof(msg), "particle staging gather fence failed: %s", e.what());
        gizmo_fatal_hard_exit_reviewed(90009003, msg, __FILE__, __LINE__, __FUNCTION__);
    }
    if(!copy_ok) {
        gizmo_request_controlled_stop(90009001, "particle staging: host-to-device copy failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        batch->count = batch->gas_count = 0;
        return 0;
    }
    return 1;
}

extern "C" int particle_staging_scatter(struct ParticleStagingBatch *batch,
                                        struct particle_data *pp, struct gas_cell_data *cell)
{
    if(!batch || !pp || batch->count <= 0) {return 1;}
    if(batch->gas_count > 0 && !cell) {return 0;}
    std::string fence_label;
    try { fence_label = "stg_scatter"; }
    catch(const std::exception &e) {
        char msg[256];
        snprintf(msg, sizeof(msg), "particle staging scatter label alloc failed: %s", e.what());
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    const int copy_ok = particle_staging_d2h_async(batch);
    /* Drain even on partial copy failure so completion is guaranteed before returning.
     * Fence failure leaves completion unknown -> fail-fast per gizmo_fatal.h. */
    try { Kokkos::DefaultExecutionSpace().fence(fence_label); }
    catch(const std::exception &e) {
        char msg[256];
        snprintf(msg, sizeof(msg), "particle staging scatter fence failed: %s", e.what());
        gizmo_fatal_hard_exit_reviewed(90009003, msg, __FILE__, __LINE__, __FUNCTION__);
    }
    if(!copy_ok) {
        gizmo_request_controlled_stop(90009001, "particle staging: device-to-host copy failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    particle_staging_unpack_host(batch, pp, cell);
    return 1;
}

/* See the header for why the storage is per-caller and why the refresh is
   unconditional. */
#ifndef GPU_TREE_STORAGE_PLACEMENT
#define GPU_TREE_STORAGE_PLACEMENT 0
#endif

extern "C" int drift_kick_table_mirror_refresh(double **storage, struct DriftKickTableView *view, bool stop_on_oom)
{
    if(!storage || !view) {return 1;}

    *view = drift_kick_table_view(NULL, NULL, 0.0, 0.0, All.Timebase_interval,
                                  All.ComovingIntegrationOn ? 1 : 0);
    if(!view->comoving) {return 0;}   /* tables never built; the elapsed-time branch needs none of them */

    const size_t bytes = 2u * (size_t) DRIFT_TABLE_LENGTH * sizeof(double);
    int need_fill = 0;
    if(!*storage) {
        *storage = (double *) gizmo_gpu_alloc_shared(bytes, NULL);
        if(!*storage) {
            if(stop_on_oom) {gizmo_request_controlled_stop(929701, "drift/gravkick table mirror allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);}
            return 1;
        }
        gizmo_gpu_place_shared(*storage, bytes, GPU_TREE_STORAGE_PLACEMENT, "drift_kick_table");
        need_fill = 1;
    }
    /* DriftTable / GravKickTable are populated once in init_drift_table() and never change
     * unless TimeBegin/TimeMax/Timebase_interval change; track up to 4 caller mirrors so
     * distinct callers (gpu_gravtree / gpu_force_drift) avoid per-call host writes into
     * device-preferred SharedSpace. */
    struct DriftTableSlot { double *ptr; double log_beg, log_max, tb; };
    static DriftTableSlot s_slots[4] = {};
    int slot_idx = -1;
    for(int k = 0; k < 4; k++) {
        if(s_slots[k].ptr == *storage) { slot_idx = k; break; }
    }
    if(slot_idx < 0) {
        for(int k = 0; k < 4; k++) {
            if(s_slots[k].ptr == NULL) { slot_idx = k; break; }
        }
    }
    if(need_fill || slot_idx < 0 ||
       s_slots[slot_idx].ptr != *storage ||
       s_slots[slot_idx].log_beg != DriftTable_logTimeBegin ||
       s_slots[slot_idx].log_max != DriftTable_logTimeMax ||
       s_slots[slot_idx].tb      != All.Timebase_interval)
    {
        for(int i = 0; i < DRIFT_TABLE_LENGTH; i++) {
            (*storage)[i]                      = DriftTable[i];
            (*storage)[DRIFT_TABLE_LENGTH + i] = GravKickTable[i];
        }
        if(slot_idx >= 0) {
            s_slots[slot_idx] = DriftTableSlot{*storage, DriftTable_logTimeBegin, DriftTable_logTimeMax, All.Timebase_interval};
        }
    }
    *view = drift_kick_table_view(*storage, *storage + DRIFT_TABLE_LENGTH,
                                  DriftTable_logTimeBegin, DriftTable_logTimeMax,
                                  All.Timebase_interval, 1);
    return 0;
}

extern "C" void gpu_particles_arena_release(void)
{
    /* P/CellP storage is owned by allocate.cc and persists to process exit;
     * the arena does not own it under UVM-canonical, so nothing to free. */
    arena_P         = NULL;
    arena_CellP     = NULL;
    arena_capacity_ = 0;
    arena_valid_    = 0;
}

/* ---------------------------------------------------------------------------------------
 * Placement policy for the bulk managed particle arrays (P and CellP).
 *
 * On AMD GPUs these arrays live in HIP managed memory and are demand-paged: a page moves
 * to whichever side touched it last. Every timestep both sides sweep them -- the host in
 * domain exchange, Peano-Hilbert ordering, ghost writeback and merge/split, the device in
 * the tree data path, the neighbour walks and the physics kernels -- so the traffic
 * pattern decides whether the pages settle anywhere at all.
 *
 * Which way that falls depends on how much reuse each page gets, and measurement on
 * Frontier shows the two regimes cleanly. On a SMALL footprint the device's repeated walks
 * give each page enough reuse that it settles device-resident, and biasing the pages toward
 * the host merely turns those reads into permanent Infinity-Fabric traffic: a 1e7-particle
 * run loses 2-5%. On a LARGE footprint no page gets that reuse, every cycle re-migrates the
 * array wholesale, and the migration never converges: a 4e7-particle run gains ~10% from a
 * stable host placement, and a 291.8-million-particle restart on 16 nodes gains a factor of
 * 4.2 on the first density pass -- without it that job spent its entire 30-minute wall on
 * startup and reached one sync-point, against 78 with it. Adding nodes does not help,
 * because the page count is set by the problem size and not by the rank count.
 *
 * So the policy is chosen from the per-rank footprint rather than applied unconditionally,
 * and it is applied only to P and CellP. It must NOT be extended to the tree's device
 * mirror, which is read tens of thousands of times per build and is unambiguously
 * device-owned; the same advice applied there costs ~43 s in the gravity walk alone.
 *
 * What the advice does is set a PREFERRED location and map the other side in as an
 * accessor. It is a placement bias, not a prohibition on migrating, and it does not change
 * what any code may read or write. Correctness never depends on it: if the runtime declines
 * the hint the run is slower, and nothing else changes.
 *
 * NVIDIA GPUs split by memory model. A PCIe-attached GPU (A100, H100 PCIe) demand-pages managed
 * memory between host and device as above, but measured there the device side should own it: on
 * a 12M-particle cosmological zoom on Lonestar6 A100 nodes (6 ranks, ~7 GB of particle storage
 * per rank) device-preferred placement ran 5% faster than no hint, while host-preferred gained in
 * the tree build and the gradient and force loops and gave all of it back in the density walk,
 * the kicks and the sinks, finishing level with no hint. So a PCIe-attached GPU prefers the
 * device at any footprint. A Grace-Hopper node reads managed memory coherently from both sides;
 * there the default is no hint, since a host preference would hold the arrays in the Grace
 * memory, which the GPU reaches at a fraction of its own memory's bandwidth. An explicit
 * override applies on both.
 * -------------------------------------------------------------------------------------- */

/*! Footprint above which host-preferred placement is chosen, as total per-rank bytes of P
 *  plus CellP. Empirical, from the three Frontier workloads above, at 64 to 128 ranks: the
 *  4e7-particle case measures ~2.3 GB per rank and wins, the 3e8-particle case ~9 GB per rank
 *  and wins outright, and the 1e7-particle case -- several times smaller again, and with a
 *  much smaller gas fraction -- loses. That leaves a wide window rather than a boundary, so
 *  the exact value is not delicate; it is a first cut to be revisited as production-size
 *  measurements accumulate, and a run can be forced either way to measure it.
 *
 *  Note that this is ALLOCATED CAPACITY, not the count of live particles, so it carries
 *  PartAllocFactor with it -- as do the three figures above, which were read from the
 *  allocations themselves, so the cutoff and the calibration are in the same units. Live
 *  particles are the better predictor of how many pages actually move, and the two part
 *  company on a run with an unusually generous allocation factor; a run near the cutoff
 *  should be measured both ways rather than reasoned about. */
#define PARTICLE_STORAGE_HOST_PREFERRED_MIN_BYTES ((size_t) 1024 * 1024 * 1024)

/*! ⚠ THE HOST-PREFERRED PLACEMENT IS A STOPGAP, NOT A DESIGN. It is here because the largest
 *  runs would otherwise not complete, and it is accepted on those terms alone. Keeping the bulk
 *  particle storage on the host is the opposite of what this port is for: every routine moved
 *  onto the device has to reach across the fabric for it, so the hint buys a large win today by
 *  making a larger one harder to reach. It is a debt to be repaid by putting enough of the
 *  consumers on the device that the storage can follow them, not a setting to tune around.
 *
 *  ⛔ THEREFORE: a single device flip measured against this placement is NOT a verdict on that
 *  flip. Priced one at a time against host-resident storage, every one of them loses, because
 *  each pays the fabric crossing alone while the saving only appears once enough of them move
 *  together. Any such measurement must be paired with an arm that moves the placement too --
 *  which is what the DEVICE setting below exists for.
 *
 *  Where this rank's particle storage should prefer to live. `particle_arena_bytes` is the total
 *  for P plus CellP, so the two arrays always decide together and a gas-free run is judged on P
 *  alone. GPU_PARTICLE_STORAGE_PLACEMENT overrides the decision for validation and tuning;
 *  leaving it unset is the production path. */
#define PARTICLE_STORAGE_PLACEMENT_NONE   0   /* no hint: pages settle wherever they are used */
#define PARTICLE_STORAGE_PLACEMENT_HOST   1   /* prefer host, map the device in as an accessor */
#define PARTICLE_STORAGE_PLACEMENT_DEVICE 2   /* prefer device, map the host in as an accessor */

#if defined(KOKKOS_ENABLE_CUDA)
/*! Whether the host reads and writes CUDA managed memory in place (Grace-Hopper) rather than through page
 *  migration (a PCIe-attached GPU). Storage outside CUDA managed memory is not paged at all and counts as
 *  coherent; an attribute that cannot be read counts as not coherent. */
static int cuda_managed_memory_is_host_coherent(void)
{
    static int coherent = -1;
    if(coherent < 0) {
        int attr = 0, dev = 0;
        if(!std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value) {coherent = 1;}
        else if(cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&attr, cudaDevAttrDirectManagedMemAccessFromHost, dev) == cudaSuccess) {coherent = attr ? 1 : 0;}
        else {coherent = 0;}
    }
    return coherent;
}
#endif

#if defined(KOKKOS_ENABLE_HIP)
/*! Whether the host and HIP device share unified physical HBM as an integrated APU (MI300A, where
 *  hipDeviceAttributeIntegrated == 1 and Kokkos_ARCH_AMD_GFX942_APU makes HIPSpace host-accessible)
 *  rather than crossing a discrete host-device fabric (MI250X on Frontier, where hipDeviceAttributeIntegrated == 0
 *  even when XNACK pageable access is enabled over 36 GB/s Infinity Fabric). */
static int hip_memory_is_host_coherent_apu(void)
{
    static int coherent = -1;
    if(coherent < 0) {
        int integrated = 0, dev = 0;
        if(Kokkos::SpaceAccessibility<Kokkos::HostSpace, Kokkos::HIPSpace>::accessible &&
           hipGetDevice(&dev) == hipSuccess &&
           hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess) {
            coherent = integrated ? 1 : 0;
        } else {
            coherent = 0;
        }
    }
    return coherent;
}
#endif

/* Runtime-adaptive coherent placement target (PARTICLE_STORAGE_PLACEMENT_NONE = unset/initial,
 * HOST or DEVICE once an adaptive switch commits). Honored by particle_storage_placement() on
 * subsequent capacity resizes so a resize never bounces storage back to the old tier. */
static int    g_adaptive_post_step0       = 0;
static double g_adaptive_host_sec         = 0.0;
static double g_adaptive_gpu_sec          = 0.0;
#if defined(KOKKOS_ENABLE_CUDA) && !defined(GPU_PARTICLE_STORAGE_PLACEMENT) && !(defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY)
static int    g_adaptive_placement_target = PARTICLE_STORAGE_PLACEMENT_NONE;
static double g_adaptive_last_switch_wall = -1.0e9;
static int    g_adaptive_switches_done    = 0;
#endif

static int particle_storage_placement(size_t particle_arena_bytes)
{
#if defined(GPU_PARTICLE_STORAGE_PLACEMENT)
    (void) particle_arena_bytes;
    /* Anything outside the three named values keeps the original meaning of a nonzero setting,
     * so a Config carrying an older value still selects what it always selected. */
    return (GPU_PARTICLE_STORAGE_PLACEMENT == PARTICLE_STORAGE_PLACEMENT_NONE)
             ? PARTICLE_STORAGE_PLACEMENT_NONE
         : (GPU_PARTICLE_STORAGE_PLACEMENT == PARTICLE_STORAGE_PLACEMENT_DEVICE)
             ? PARTICLE_STORAGE_PLACEMENT_DEVICE
             : PARTICLE_STORAGE_PLACEMENT_HOST;
#else
#if defined(KOKKOS_ENABLE_CUDA)
    if(!cuda_managed_memory_is_host_coherent()) {return PARTICLE_STORAGE_PLACEMENT_DEVICE;}
#if !(defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY)
    if(g_adaptive_placement_target == PARTICLE_STORAGE_PLACEMENT_HOST ||
       g_adaptive_placement_target == PARTICLE_STORAGE_PLACEMENT_DEVICE)
    {
        return g_adaptive_placement_target;
    }
#endif
    /* Coherent CUDA (GH200/GB200): allow up to 65% of each rank's HBM share for bulk
     * particle capacity (live occupancy is typically 50-60% of capacity under PartAllocFactor),
     * leaving 35%+ HBM for tree, solver, and transient pools; larger footprints start in
     * hardware ATS system memory. On a failed capacity probe, return NONE (unhinted). */
    if(GizmoRanksPerGpu > 0) {
        size_t free_b = 0, total_b = 0;
        if(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
            const size_t share_b = total_b / (size_t)GizmoRanksPerGpu;
            return (particle_arena_bytes <= (size_t)(0.65 * (double)share_b))
                   ? PARTICLE_STORAGE_PLACEMENT_DEVICE : PARTICLE_STORAGE_PLACEMENT_HOST;
        }
        (void)cudaGetLastError();
    }
    return PARTICLE_STORAGE_PLACEMENT_NONE;
#elif defined(KOKKOS_ENABLE_HIP)
    if(hip_memory_is_host_coherent_apu()) {return PARTICLE_STORAGE_PLACEMENT_NONE;}
    if(GizmoRanksPerGpu > 0) {
        int dev = 0, pageable = 0;
        if(hipGetDevice(&dev) == hipSuccess
           && hipDeviceGetAttribute(&pageable, hipDeviceAttributePageableMemoryAccess, dev) == hipSuccess
           && pageable != 0)
        {
            size_t free_b = 0, total_b = 0;
            if(hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                const size_t share_b = total_b / (size_t)GizmoRanksPerGpu;
                if(particle_arena_bytes <= (size_t)(0.45 * (double)share_b)) {
                    return PARTICLE_STORAGE_PLACEMENT_DEVICE;
                }
            } else {
                (void)hipGetLastError();
            }
        } else {
            (void)hipGetLastError();
        }
    }
    return (particle_arena_bytes >= PARTICLE_STORAGE_HOST_PREFERRED_MIN_BYTES)
             ? PARTICLE_STORAGE_PLACEMENT_HOST : PARTICLE_STORAGE_PLACEMENT_NONE;
#else
    return (particle_arena_bytes >= PARTICLE_STORAGE_HOST_PREFERRED_MIN_BYTES)
             ? PARTICLE_STORAGE_PLACEMENT_HOST : PARTICLE_STORAGE_PLACEMENT_NONE;
#endif
#endif
}

#if defined(KOKKOS_ENABLE_CUDA)
/* cudaMemAdvise takes the target as a device ordinal (cudaCpuDeviceId for the host) up to CUDA 12 and as a cudaMemLocation from CUDA 13 on. */
static cudaError_t cuda_memory_advise(void *p, size_t nbytes, cudaMemoryAdvise advice, int device)
{
#if CUDART_VERSION >= 13000
    cudaMemLocation location;
    location.type = (device == cudaCpuDeviceId) ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice;
    location.id = (device == cudaCpuDeviceId) ? 0 : device;
    return cudaMemAdvise(p, nbytes, advice, location);
#else
    return cudaMemAdvise(p, nbytes, advice, device);
#endif
}

static cudaError_t cuda_memory_prefetch_async(const void *p, size_t nbytes, int device, cudaStream_t stream)
{
#if CUDART_VERSION >= 13000
    cudaMemLocation location;
    location.type = (device == cudaCpuDeviceId) ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice;
    location.id = (device == cudaCpuDeviceId) ? 0 : device;
    return cudaMemPrefetchAsync(p, nbytes, location, 0, stream);
#else
    return cudaMemPrefetchAsync(p, nbytes, device, stream);
#endif
}
#endif

/*! Ask the driver for one placement on one managed buffer: a preferred location on one side and
 *  in-place access from the other, so whichever side is preferred, the other reaches the pages
 *  without moving them. The two requests are independent and either can be refused alone, so each
 *  outcome is returned as text for the caller's report. Returns 1 if both were accepted, 0 if
 *  either was refused, and -1 where nothing was asked of the driver (no GPU, no current device,
 *  or storage that is not managed memory), so the caller reports neither a hint nor a refusal. */
static int managed_memory_advise(void *p, size_t nbytes, int placement, const char **pref_result, const char **access_result)
{
    *pref_result = *access_result = "not applicable";
    const int on_device = (placement == PARTICLE_STORAGE_PLACEMENT_DEVICE);
#if defined(KOKKOS_ENABLE_HIP)
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return -1; }   /* nothing was asked of the driver */
    hipError_t rc_pref = hipMemAdvise(p, nbytes, hipMemAdviseSetPreferredLocation, on_device ? dev : hipCpuDeviceId);
    hipError_t rc_acc  = hipMemAdvise(p, nbytes, hipMemAdviseSetAccessedBy, on_device ? hipCpuDeviceId : dev);
    if(rc_pref != hipSuccess || rc_acc != hipSuccess) { (void)hipGetLastError(); }
    *pref_result = hipGetErrorString(rc_pref); *access_result = hipGetErrorString(rc_acc);
    return (rc_pref == hipSuccess && rc_acc == hipSuccess);
#elif defined(KOKKOS_ENABLE_CUDA)
    if(!std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value) {return -1;}
    int dev = 0;
    if(cudaGetDevice(&dev) != cudaSuccess) {return -1;}   /* nothing was asked of the driver */
    cudaError_t rc_pref = cuda_memory_advise(p, nbytes, cudaMemAdviseSetPreferredLocation, on_device ? dev : cudaCpuDeviceId);
    cudaError_t rc_acc  = cuda_memory_advise(p, nbytes, cudaMemAdviseSetAccessedBy, on_device ? cudaCpuDeviceId : dev);
    *pref_result = cudaGetErrorString(rc_pref); *access_result = cudaGetErrorString(rc_acc);
    return (rc_pref == cudaSuccess && rc_acc == cudaSuccess);
#else
    (void) p; (void) nbytes; (void) on_device;
    return -1;
#endif
}


/* The placement and byte capacity the driver accepted for each live bulk-array buffer (P and CellP;
 * during a capacity change or two-phase adaptive backing swap old and new buffers briefly coexist),
 * keyed by its address: set when allocated or migrated, dropped when freed. */
struct ParticleStoragePlacementRecord {const void *buffer; size_t bytes; int placement;};
static ParticleStoragePlacementRecord particle_storage_placements[8] = {};

static void particle_storage_placement_record(const void *buffer, size_t bytes, int placement)
{
    for(auto &r : particle_storage_placements) {if(r.buffer == buffer) {r.bytes = bytes; r.placement = placement; return;}}
    for(auto &r : particle_storage_placements) {if(!r.buffer) {r.buffer = buffer; r.bytes = bytes; r.placement = placement; return;}}
}

static int particle_storage_placement_of(const void *buffer)
{
    for(const auto &r : particle_storage_placements) {if(buffer && r.buffer == buffer) {return r.placement;}}
    return PARTICLE_STORAGE_PLACEMENT_NONE;   /* unknown buffer: no confirmed placement */
}

#if defined(KOKKOS_ENABLE_CUDA) && !defined(GPU_PARTICLE_STORAGE_PLACEMENT) && !(defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY)
static size_t particle_storage_bytes_of(const void *buffer)
{
    for(const auto &r : particle_storage_placements) {if(buffer && r.buffer == buffer) {return r.bytes;}}
    return 0;
}
#endif

/*! Apply the placement policy to one freshly allocated buffer, before anything touches it, so
 *  that the first write already lands where the policy wants it. `particle_arena_bytes` is
 *  zero for buffers that are not one of the bulk particle record arrays, which is how
 *  everything else served by this allocator is left alone. */
static void particle_storage_apply_placement(void *p, size_t nbytes, size_t particle_arena_bytes)
{
    if(!p || nbytes == 0 || particle_arena_bytes == 0) {return;}
    const int placement = particle_storage_placement(particle_arena_bytes);
    particle_storage_placement_record(p, nbytes, PARTICLE_STORAGE_PLACEMENT_NONE);   /* until a hint is accepted below */
    if(placement == PARTICLE_STORAGE_PLACEMENT_NONE) {return;}
    const char *where = (placement == PARTICLE_STORAGE_PLACEMENT_DEVICE) ? "device" : "host";
    const char *pref_result, *access_result;
    const int accepted = managed_memory_advise(p, nbytes, placement, &pref_result, &access_result);
    if(accepted < 0) {return;}
    if(!accepted)
    {
        /* The two calls are independent, so one of them can be refused on its own and leave
         * the other standing. Name which, rather than claim the default placement is back:
         * a later measurement made against a half-applied hint is otherwise read as a
         * measurement of the default. Said once; the run continues either way. */
        static int reported = 0;
        if(!reported && ThisTask == 0)
        {
            reported = 1;
            printf("Particle storage: the %s-preferred placement hint was not fully applied "
                   "(preferred location: %s; other-side access: %s). Whatever part of it was accepted "
                   "stands, and the run continues at whatever speed that gives.\n",
                   where, pref_result, access_result);
            fflush(stdout);
        }
        return;
    }
    particle_storage_placement_record(p, nbytes, placement);
    /* Deliberately not latched: the capacity can change while the run is going, and each
     * change reallocates and re-applies. One line per application is what shows that it did,
     * and capacity changes are rare enough to be worth a line of their own anyway. */
    if(ThisTask == 0)
    {
        printf("Particle storage: %s-preferred placement applied to %g MByte "
               "(particle arrays total %g MByte on this rank).\n",
               where,
               (double) nbytes / (1024.0 * 1024.0),
               (double) particle_arena_bytes / (1024.0 * 1024.0));
        fflush(stdout);
    }
}

#if defined(KOKKOS_ENABLE_CUDA)
/*! The bulk particle records (P, CellP) in ordinary page-aligned system memory with a host preferred-location hint, instead of
 *  CUDA managed memory. On a GPU that reaches pageable memory through the host page tables (cudaDevAttrPageableMemoryAccess and
 *  cudaDevAttrPageableMemoryAccessUsesHostPageTables both 1: the hardware path over a coherent link, as on Grace-Hopper /
 *  Grace-Blackwell) the device reads and writes the records in place through hardware ATS (2 MiB transparent hugepages,
 *  demand-zeroed headroom, rank-local Grace NUMA first-touch) while host loops find them in their own memory; the first attribute
 *  alone would also admit a software-managed path, which this storage is not meant for. Every other shared-space buffer is
 *  unchanged. Used both when GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY=1 is explicitly requested and when runtime-adaptive coherent
 *  placement switches bulk storage to host residency. */
struct SystemParticleBuffer { void *ptr; size_t bytes; };
static SystemParticleBuffer system_particle_buffers[8] = {};

#if (defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) || !defined(GPU_PARTICLE_STORAGE_PLACEMENT)
/* The two device attributes the storage needs: access to pageable memory at all, and access through the host page tables (the
   hardware path over the coherent link, not a software-managed one); each is 1 or 0, -1 when it could not be read. */
static int pageable_access = -1, pageable_access_host_page_tables = -1;

static int node_reaches_pageable_memory(void)
{
    static int ok = -1;
    if(ok < 0)
    {
        int dev = 0, a = 0, b = 0;
        if(cudaGetDevice(&dev) == cudaSuccess)
        {
            if(cudaDeviceGetAttribute(&a, cudaDevAttrPageableMemoryAccess, dev) == cudaSuccess) {pageable_access = a ? 1 : 0;}
            if(cudaDeviceGetAttribute(&b, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess) {pageable_access_host_page_tables = b ? 1 : 0;}
        }
        ok = (pageable_access == 1 && pageable_access_host_page_tables == 1) ? 1 : 0;
    }
    return ok;
}

static void *system_particle_alloc(size_t nbytes, int warn_if_unsupported)
{
    if(!node_reaches_pageable_memory())
    {
        if(warn_if_unsupported)
        {
            static int reported = 0;
            if(!reported && ThisTask == 0)
            {
                reported = 1;
                printf("GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY is set, but this GPU does not reach pageable system memory through the host "
                       "page tables (cudaDevAttrPageableMemoryAccess = %d, cudaDevAttrPageableMemoryAccessUsesHostPageTables = %d; -1 = could "
                       "not be read; both must be 1): the particle storage is not allocated.\n", pageable_access, pageable_access_host_page_tables);
                fflush(stdout);
            }
        }
        return NULL;
    }
    const size_t page = (size_t) sysconf(_SC_PAGESIZE), rounded = ((nbytes + page - 1) / page) * page;
    /* Demand-zeroed anonymous mapping: guarantees every page starts zero without faulting
     * tens of GB of unused upper MaxPart headroom; live slots are first-touched on the rank's
     * own core by IC read and resize_migrate_uvm / adaptive memcpy, preserving NUMA locality. Note that
     * physical commit is deferred to first touch, so over-subscribed MaxPart headroom can only
     * fail via OS OOM if live particle growth actually touches beyond available RAM. */
    void *p = mmap(NULL, rounded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if(p == MAP_FAILED) {return NULL;}
    if(cuda_memory_advise(p, rounded, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId) != cudaSuccess) {munmap(p, rounded); return NULL;}
    for(auto &slot : system_particle_buffers) {if(!slot.ptr) {slot.ptr = p; slot.bytes = rounded; return p;}}
    munmap(p, rounded);   /* more live particle arrays than the table holds: refuse rather than lose track of how to free one */
    return NULL;
}
#endif

static int system_particle_release(void *ptr)
{
    for(auto &slot : system_particle_buffers) {
        if(slot.ptr == ptr) {
            const size_t nbytes = slot.bytes;
            slot.ptr = NULL; slot.bytes = 0;
            munmap(ptr, nbytes);
            return 1;
        }
    }
    return 0;
}
#endif

static int gpu_particles_uvm_zero_bytes_device(void *dst, size_t nbytes)
{
    if(nbytes == 0) {return 1;}
    if(!dst || gizmo_gpu_default_space_is_host() || gizmo_particle_storage_is_host_resident()) {return 0;}
#if defined(KOKKOS_ENABLE_HIP)
    if(hip_memory_is_host_coherent_apu()) {return 0;}
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess) {(void)hipGetLastError(); return 0;}
    Kokkos::DefaultExecutionSpace exec;
    hipStream_t stream = exec.hip_stream();
    /* Batch-map pages to device HBM before hipMemsetAsync to avoid a KFD SVM page-fault storm. */
    if(hipMemPrefetchAsync(dst, nbytes, dev, stream) != hipSuccess) {
        (void)hipGetLastError();
        if(hipStreamSynchronize(stream) != hipSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009011, "gpu_particles_uvm_zero: recovery sync failed after prefetch",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(hipMemsetAsync(dst, 0, nbytes, stream) != hipSuccess) {
        (void)hipGetLastError();
        if(hipStreamSynchronize(stream) != hipSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009011, "gpu_particles_uvm_zero: recovery sync failed after memset",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(hipStreamSynchronize(stream) != hipSuccess) {
        gizmo_fatal_hard_exit_reviewed(90009011, "gpu_particles_uvm_zero: stream sync failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    return 1;
#elif defined(KOKKOS_ENABLE_CUDA)
    if(!std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value) {return 0;}
    int dev = 0;
    if(cudaGetDevice(&dev) != cudaSuccess) {(void)cudaGetLastError(); return 0;}
    Kokkos::DefaultExecutionSpace exec;
    cudaStream_t stream = exec.cuda_stream();
    if(cuda_memory_prefetch_async(dst, nbytes, dev, stream) != cudaSuccess) {
        (void)cudaGetLastError();
        if(cudaStreamSynchronize(stream) != cudaSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009011, "gpu_particles_uvm_zero: recovery sync failed after prefetch",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(cudaMemsetAsync(dst, 0, nbytes, stream) != cudaSuccess) {
        (void)cudaGetLastError();
        if(cudaStreamSynchronize(stream) != cudaSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009011, "gpu_particles_uvm_zero: recovery sync failed after memset",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(cudaStreamSynchronize(stream) != cudaSuccess) {
        gizmo_fatal_hard_exit_reviewed(90009011, "gpu_particles_uvm_zero: stream sync failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    return 1;
#else
    if((((uintptr_t) dst) & (uintptr_t) 7u) != 0) {return 0;}
    const int64_t nwords = (int64_t) (nbytes / sizeof(uint64_t));
    const size_t  tail   = nbytes & (size_t) 7u;
    unsigned char *db = (unsigned char *) dst;
    unsigned char *dtail = db + (size_t) nwords * sizeof(uint64_t);
    constexpr int64_t kMaxThreads = 16LL * 1024LL * 1024LL;
    const int64_t nthreads = (nwords > 0) ? ((nwords < kMaxThreads) ? nwords : kMaxThreads) : 1;
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("gpu_particles_uvm_zero",
                             Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>>(exec, 0, nthreads),
                             KOKKOS_LAMBDA(const int64_t tid) {
                                 const uint64_t z = 0ULL;
                                 for(int64_t i = tid; i < nwords; i += nthreads) {
                                     memcpy(db + (size_t) i * sizeof(uint64_t), &z, sizeof(uint64_t));
                                 }
                                 if(tid == 0 && tail > 0) {
                                     for(size_t b = 0; b < tail; b++) {dtail[b] = 0;}
                                 }
                             });
        exec.fence("gpu_particles_uvm_zero");
    } catch(...) {
        try { Kokkos::fence("gpu_particles_uvm_zero_err"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009011, "gpu_particles_uvm_zero: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    return (gizmo_gpu_check_last_error("gpu_particles_uvm_zero", (int) (nthreads < INT_MAX ? nthreads : INT_MAX)) == 0) ? 1 : 0;
#endif
}

extern "C" int gpu_particles_uvm_copy_bytes(void *dst, const void *src, size_t nbytes)
{
    if(nbytes == 0) {return 1;}
    if(!dst || !src || nbytes < (4ULL * 1024ULL * 1024ULL)) {return 0;}
    if(gizmo_gpu_default_space_is_host() || gizmo_particle_storage_is_host_resident()) {return 0;}
    if(particle_storage_placement_of(dst) != PARTICLE_STORAGE_PLACEMENT_DEVICE
       || particle_storage_placement_of(src) != PARTICLE_STORAGE_PLACEMENT_DEVICE) {return 0;}
#if defined(KOKKOS_ENABLE_HIP)
    if(hip_memory_is_host_coherent_apu()) {return 0;}
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess) {(void)hipGetLastError(); return 0;}
    Kokkos::DefaultExecutionSpace exec;
    hipStream_t stream = exec.hip_stream();
    /* Batch-map destination pages to HBM in one driver call before HBM-to-HBM DMA copy (avoids
     * both strict-aliasing UB and the KFD SVM per-page fault storm from first-touch kernels). */
    if(hipMemPrefetchAsync(dst, nbytes, dev, stream) != hipSuccess) {
        (void)hipGetLastError();
        if(hipStreamSynchronize(stream) != hipSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009012, "gpu_particles_uvm_copy: recovery sync failed after prefetch",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(hipMemcpyAsync(dst, src, nbytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) {
        (void)hipGetLastError();
        if(hipStreamSynchronize(stream) != hipSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009012, "gpu_particles_uvm_copy: recovery sync failed after memcpy",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(hipStreamSynchronize(stream) != hipSuccess) {
        gizmo_fatal_hard_exit_reviewed(90009012, "gpu_particles_uvm_copy: stream sync failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    return 1;
#elif defined(KOKKOS_ENABLE_CUDA)
    if(!std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value) {return 0;}
    int dev = 0;
    if(cudaGetDevice(&dev) != cudaSuccess) {(void)cudaGetLastError(); return 0;}
    Kokkos::DefaultExecutionSpace exec;
    cudaStream_t stream = exec.cuda_stream();
    if(cuda_memory_prefetch_async(dst, nbytes, dev, stream) != cudaSuccess) {
        (void)cudaGetLastError();
        if(cudaStreamSynchronize(stream) != cudaSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009012, "gpu_particles_uvm_copy: recovery sync failed after prefetch",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        (void)cudaGetLastError();
        if(cudaStreamSynchronize(stream) != cudaSuccess) {
            gizmo_fatal_hard_exit_reviewed(90009012, "gpu_particles_uvm_copy: recovery sync failed after memcpy",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    if(cudaStreamSynchronize(stream) != cudaSuccess) {
        gizmo_fatal_hard_exit_reviewed(90009012, "gpu_particles_uvm_copy: stream sync failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    return 1;
#else
    if(((((uintptr_t) dst) | ((uintptr_t) src)) & (uintptr_t) 7u) != 0) {return 0;}
    const int64_t nwords = (int64_t) (nbytes / sizeof(uint64_t));
    const size_t  tail   = nbytes & (size_t) 7u;
    unsigned char *db = (unsigned char *) dst;
    const unsigned char *sb = (const unsigned char *) src;
    unsigned char *dtail = db + (size_t) nwords * sizeof(uint64_t);
    const unsigned char *stail = sb + (size_t) nwords * sizeof(uint64_t);
    constexpr int64_t kMaxThreads = 16LL * 1024LL * 1024LL;
    const int64_t nthreads = (nwords > 0) ? ((nwords < kMaxThreads) ? nwords : kMaxThreads) : 1;
    try {
        Kokkos::DefaultExecutionSpace exec;
        Kokkos::parallel_for("gpu_particles_uvm_copy",
                             Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>>(exec, 0, nthreads),
                             KOKKOS_LAMBDA(const int64_t tid) {
                                 for(int64_t i = tid; i < nwords; i += nthreads) {
                                     uint64_t tmp;
                                     memcpy(&tmp, sb + (size_t) i * sizeof(uint64_t), sizeof(uint64_t));
                                     memcpy(db + (size_t) i * sizeof(uint64_t), &tmp, sizeof(uint64_t));
                                 }
                                 if(tid == 0 && tail > 0) {
                                     for(size_t b = 0; b < tail; b++) {dtail[b] = stail[b];}
                                 }
                             });
        exec.fence("gpu_particles_uvm_copy");
    } catch(...) {
        try { Kokkos::fence("gpu_particles_uvm_copy_err"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009012, "gpu_particles_uvm_copy: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        return 0;
    }
    return (gizmo_gpu_check_last_error("gpu_particles_uvm_copy", (int) (nthreads < INT_MAX ? nthreads : INT_MAX)) == 0) ? 1 : 0;
#endif
}

extern "C" void *gpu_particles_uvm_alloc_zero_tail(size_t nbytes, size_t zero_from, const char *label, size_t particle_arena_bytes)
{
    if(nbytes == 0) {return NULL;}
#if defined(KOKKOS_ENABLE_CUDA)
    if(particle_arena_bytes != 0)   /* the bulk particle records only; sidecars and every other buffer stay in shared space */
    {
#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
        void *sp = system_particle_alloc(nbytes, 1);
        if(sp)
        {
            particle_storage_placement_record(sp, nbytes, PARTICLE_STORAGE_PLACEMENT_NONE);
            static int reported = 0;
            if(!reported && ThisTask == 0)
            {
                reported = 1;
                printf("Particle storage: the particle records are in system memory with a host preferred-location hint "
                       "(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY); rank 0's first buffer: %g MByte of %s.\n",
                       (double) nbytes / (1024.0 * 1024.0), label ? label : "particle records");
                fflush(stdout);
            }
        }
        return sp;
#elif !defined(GPU_PARTICLE_STORAGE_PLACEMENT)
        /* Coherent hardware-ATS CUDA host placement (either initial footprint > 65% HBM share,
         * or post-adaptive-switch resize): back P/CellP with demand-zeroed anonymous mmap so
         * GPU accesses use 2 MiB hardware Linux ATS page tables rather than 64 KiB software UVM. */
        if(cuda_managed_memory_is_host_coherent() &&
           node_reaches_pageable_memory() &&
           particle_storage_placement(particle_arena_bytes) == PARTICLE_STORAGE_PLACEMENT_HOST)
        {
            void *sp = system_particle_alloc(nbytes, 0);
            if(sp)
            {
                particle_storage_placement_record(sp, nbytes, PARTICLE_STORAGE_PLACEMENT_HOST);
                if(ThisTask == 0)
                {
                    printf("Particle storage: host system-memory (ATS) placement applied to %g MByte "
                           "(particle arrays total %g MByte on this rank).\n",
                           (double) nbytes / (1024.0 * 1024.0),
                           (double) particle_arena_bytes / (1024.0 * 1024.0));
                    fflush(stdout);
                }
                return sp;
            }
        }
#endif
    }
#endif
    /* kokkos_malloc THROWS on host-OOM; catch -> NULL so the caller's NULL-check
       (allocate.cc alloc_fail_local) fires instead of a hard terminate. The label
       names the buffer in the Kokkos allocation stream and any future OOM message. */
    void *p = NULL;
    try { p = Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>(label ? label : "particle_soa_unlabeled", nbytes); }
    catch(const std::exception &) { return NULL; }
    if(p) {
        particle_storage_apply_placement(p, nbytes, particle_arena_bytes);
        const size_t zstart = (zero_from < nbytes) ? zero_from : nbytes;
        const size_t zbytes = nbytes - zstart;
        if(zbytes > 0) {
            /* Zero on device only for resize tails (zero_from > 0) whose live prefix is about to be
             * copied HBM-to-HBM; initial Step-0 allocation (zero_from == 0) is immediately filled by
             * host IC reads, so host-zeroing avoids extra cross-fabric faults during read_ic. */
            const int zeroed_on_dev = (zero_from > 0
                                       && particle_storage_placement_of(p) == PARTICLE_STORAGE_PLACEMENT_DEVICE
                                       && zbytes >= (4ULL * 1024ULL * 1024ULL))
                                      ? gpu_particles_uvm_zero_bytes_device((char *) p + zstart, zbytes) : 0;
            if(!zeroed_on_dev) {
                constexpr size_t kChunk = 2ULL * 1024ULL * 1024ULL;
                const size_t nchunks = (zbytes + kChunk - 1ULL) / kChunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(zbytes >= 4ULL * 1024ULL * 1024ULL)
#endif
                for(size_t c = 0; c < nchunks; c++) {
                    const size_t off = c * kChunk;
                    const size_t len = (zbytes - off < kChunk) ? (zbytes - off) : kChunk;
                    memset((char *) p + zstart + off, 0, len);
                }
            }
        }
    }
    return p;
}

extern "C" void *gpu_particles_uvm_alloc(size_t nbytes, const char *label, size_t particle_arena_bytes)
{
    return gpu_particles_uvm_alloc_zero_tail(nbytes, 0, label, particle_arena_bytes);
}

/* Whether MPI must receive into the particle storage (P, CellP) through host staging rather than directly.
 * Where CUDA managed memory is not coherent with the host (a PCIe-attached GPU) its pages migrate between host
 * and device, and an MPI receive written straight into them can be lost: measured on Lonestar6 A100 nodes,
 * imported and exchanged particles arrived still holding what their slots held before.  Where the host reads
 * managed memory in place (GH200) nothing migrates, and the receive is direct.  HIP builds receive directly:
 * their large particle arrays are placed host-preferred (particle_storage_apply_placement) and no loss has been
 * seen there; host builds hold the storage in ordinary host memory.  Decided here, where the Kokkos memory space
 * and the device are visible, for the host-compiled exchange code that cannot see them; an attribute that cannot
 * be read counts as not coherent. */
extern "C" int gizmo_particle_storage_needs_staged_mpi_receive(void)
{
#if defined(KOKKOS_ENABLE_CUDA)
    return cuda_managed_memory_is_host_coherent() ? 0 : 1;
#else
    return 0;
#endif
}

/* Whether a device kernel can read and write scattered particle records in place without moving their pages: where
 * the host and device share coherent memory (Grace-Hopper; builds without a GPU, whose storage is host memory), or
 * where the bulk arrays are placed device-preferred.  Host-preferred or unhinted storage on memory that is not coherent
 * (a PCIe-attached NVIDIA GPU, an MI250X) is reached across the fabric page by page instead, so a loop that needs
 * only a few fields of each record is cheaper staged through compact buffers.  Read from the placement the driver
 * accepted for the current P and CellP buffers, so a Config override, the size-based default and a refused hint are all seen. */
extern "C" int gizmo_gpu_memory_is_host_coherent(void)
{
#if defined(KOKKOS_ENABLE_CUDA)
    return cuda_managed_memory_is_host_coherent();
#elif defined(KOKKOS_ENABLE_HIP)
    return hip_memory_is_host_coherent_apu();
#else
    return 1;
#endif
}

extern "C" int gizmo_particle_storage_device_reads_in_place(void)
{
    if(gizmo_gpu_memory_is_host_coherent()) {return 1;}
    /* Both current arrays must be confirmed device-preferred (a run without gas has no CellP); anything partial or
       unknown counts as not, and the caller stages compactly. */
    const int p_on_device = (particle_storage_placement_of(P) == PARTICLE_STORAGE_PLACEMENT_DEVICE);
    const int cellp_on_device = !CellP || (particle_storage_placement_of(CellP) == PARTICLE_STORAGE_PLACEMENT_DEVICE);
    return (p_on_device && cellp_on_device) ? 1 : 0;
}

extern "C" size_t gizmo_particle_storage_headroom_bytes(void)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    if(gizmo_gpu_default_space_is_host() || gizmo_gpu_memory_is_host_coherent()) {return 0;}
#if defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
    if(!gizmo_particle_storage_device_reads_in_place()) {return 0;}
#else
    if(P != NULL && !gizmo_particle_storage_device_reads_in_place()) {return 0;}
#endif
    size_t free_b = 0, total_b = 0;
    if(!gizmo_gpu_device_memory(&free_b, &total_b) || total_b == 0) {return 0;}
    /* Leave fixed headroom min(19 GiB, 19/64 * total_b): exact 45 GiB on 64 GiB MI250X, 77 GiB on 96 GiB GH200, 161 GiB on 180 GiB GB200. */
    const size_t share = total_b / (size_t) std::max(1, GizmoRanksPerGpu);
    const size_t reserve = std::min<size_t>(19ULL << 30, (total_b / 64ULL) * 19ULL);
    const size_t device_budget = total_b - reserve;
    return std::min((size_t) (0.45 * (double) share), device_budget);
#else
    return 0;
#endif
}

extern "C" int gizmo_particle_storage_is_host_resident(void)
{
    if(gizmo_gpu_default_space_is_host()) {return 0;}
#if defined(KOKKOS_ENABLE_CUDA) && defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY
    /* High-bandwidth coherent host-to-GPU interconnect (e.g. NVLink-C2C ~400 GB/s):
     * streaming the full 3 KB P+CellP gas slice into HBM amortizes in ~10 ms vs 2.2-3.9x
     * pair-kernel speedup. On discrete GPUs over ~20 GB/s/GCD Infinity Fabric/PCIe,
     * copying full P+CellP 3x/corridor (~4.5 s) breaks even with the pair-kernel win
     * (-4.09 s, Frontier 8N job 6155889), so full-struct mirroring stays gated to
     * coherent host-resident storage. */
    return 1;
#elif defined(KOKKOS_ENABLE_CUDA)
    if(!cuda_managed_memory_is_host_coherent()) {return 0;}
    const int p_host = (P && particle_storage_placement_of(P) == PARTICLE_STORAGE_PLACEMENT_HOST);
    const int c_host = (!CellP || particle_storage_placement_of(CellP) == PARTICLE_STORAGE_PLACEMENT_HOST);
    return (p_host && c_host) ? 1 : 0;
#else
    return 0;
#endif
}

extern "C" void gizmo_particle_storage_note_consumer_time(int on_device, double seconds)
{
    if(!g_adaptive_post_step0 || !(seconds > 0.0) || !isfinite(seconds)) {return;}
    if(on_device) {g_adaptive_gpu_sec += seconds;}
    else          {g_adaptive_host_sec += seconds;}
}

#if defined(KOKKOS_ENABLE_CUDA) && !defined(GPU_PARTICLE_STORAGE_PLACEMENT) && !(defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY)
extern "C" void gizmo_gpu_device_cache_drain(void);
extern "C" void gpu_force_update_hmax_scratch_release(void);

static int particle_storage_adaptive_enabled(void)
{
    static int eligible = -1;
    if(eligible < 0) {
        eligible = 0;
        if(!gizmo_gpu_default_space_is_host() &&
           std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value &&
           cuda_managed_memory_is_host_coherent() &&
           node_reaches_pageable_memory())
        {
            int dev = 0, conc = 0;
            if(cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&conc, cudaDevAttrConcurrentManagedAccess, dev) == cudaSuccess &&
               conc != 0)
            {
                eligible = 1;
            } else {
                (void)cudaGetLastError();
            }
        }
    }
    return eligible;
}

static void adaptive_parallel_copy_bytes(void *dst, const void *src, size_t nbytes)
{
    if(!dst || !src || nbytes == 0) {return;}
    constexpr size_t kChunk = 2ULL * 1024ULL * 1024ULL;
    const size_t nchunks = (nbytes + kChunk - 1ULL) / kChunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(nbytes >= 4ULL * 1024ULL * 1024ULL)
#endif
    for(size_t c = 0; c < nchunks; c++) {
        const size_t off = c * kChunk;
        const size_t len = (nbytes - off < kChunk) ? (nbytes - off) : kChunk;
        memcpy((char *)dst + off, (const char *)src + off, len);
    }
}

static int particle_storage_populate_device_buffer(void *dst, const void *src, size_t cap_bytes,
                                                   size_t live_bytes, int dev, cudaStream_t stream)
{
    if(!dst || cap_bytes == 0) {return 1;}
    cudaError_t rc_pref = cuda_memory_advise(dst, cap_bytes, cudaMemAdviseSetPreferredLocation, dev);
    cudaError_t rc_acc  = cuda_memory_advise(dst, cap_bytes, cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);
    if(rc_pref != cudaSuccess || rc_acc != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    if(live_bytes > 0) {
        size_t pref_bytes = (page > 0) ? (((live_bytes + page - 1u) / page) * page) : live_bytes;
        if(pref_bytes > cap_bytes) {pref_bytes = cap_bytes;}
        if(cuda_memory_prefetch_async(dst, pref_bytes, dev, stream) != cudaSuccess ||
           cudaMemcpyAsync(dst, src, live_bytes, cudaMemcpyDefault, stream) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return 0;
        }
    }
    if(cap_bytes > live_bytes) {
        if(cudaMemsetAsync((char *)dst + live_bytes, 0, cap_bytes - live_bytes, stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
    }
    return 1;
}
#endif

extern "C" void gizmo_particle_storage_adaptive_step(long long step_num)
{
    if(step_num <= 0) {
        g_adaptive_post_step0 = 0;
        g_adaptive_host_sec = 0.0;
        g_adaptive_gpu_sec = 0.0;
        return;
    }
    g_adaptive_post_step0 = 1;
#if defined(KOKKOS_ENABLE_CUDA) && !defined(GPU_PARTICLE_STORAGE_PLACEMENT) && !(defined(GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY) && GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY)
    /* Unconditional collective entry on a deterministic global step cadence so no rank-local
     * timer, capability, or buffer state can ever cause asymmetric MPI entry. */
    constexpr long long ADAPT_CHECK_CADENCE = 8;
    if((step_num % ADAPT_CHECK_CADENCE) != 0) {return;}

    const int no_pending_promotions =
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
        (Grains_promoted == 0) ? 1 : 0;
#else
        1;
#endif
    const int local_elig = (particle_storage_adaptive_enabled() && P != NULL &&
                            particle_storage_bytes_of(P) > 0 &&
                            (!CellP || particle_storage_bytes_of(CellP) > 0) &&
                            !ghost_pool_is_live() &&
                            no_pending_promotions) ? 1 : 0;
    const int cur_p = P ? particle_storage_placement_of(P) : PARTICLE_STORAGE_PLACEMENT_NONE;
    const int cur_c = CellP ? particle_storage_placement_of(CellP) : cur_p;
    const int local_has_host = (cur_p == PARTICLE_STORAGE_PLACEMENT_HOST ||
                                (CellP && cur_c == PARTICLE_STORAGE_PLACEMENT_HOST)) ? 1 : 0;
    const int local_has_dev  = (cur_p == PARTICLE_STORAGE_PLACEMENT_DEVICE ||
                                (CellP && cur_c == PARTICLE_STORAGE_PLACEMENT_DEVICE)) ? 1 : 0;
    int glob_elig = 0;
    MPI_Allreduce(&local_elig, &glob_elig, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    const int local_max[3] = {local_has_host, local_has_dev, (GizmoRanksPerGpu > 0) ? GizmoRanksPerGpu : 1};
    int glob_max[3] = {0, 0, 1};
    MPI_Allreduce(local_max, glob_max, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(glob_elig == 0) {return;}

    /* Determine the communicator's current tier without letting a rank-local resize
     * fallback (recorded as NONE after a failed mmap/advise) permanently lock out
     * future adaptive switches. Mixed HOST+DEVICE across ranks before any committed
     * switch stays unadapted so heterogeneous Step-0 capacity splits are untouched. */
    int cur_placement = PARTICLE_STORAGE_PLACEMENT_NONE;
    if(g_adaptive_placement_target == PARTICLE_STORAGE_PLACEMENT_HOST ||
       g_adaptive_placement_target == PARTICLE_STORAGE_PLACEMENT_DEVICE)
    {
        cur_placement = g_adaptive_placement_target;
    } else if(glob_max[0] && !glob_max[1]) {
        cur_placement = PARTICLE_STORAGE_PLACEMENT_HOST;
    } else if(glob_max[1] && !glob_max[0]) {
        cur_placement = PARTICLE_STORAGE_PLACEMENT_DEVICE;
    }
    if(cur_placement == PARTICLE_STORAGE_PLACEMENT_NONE) {return;}

    const int max_rpg = glob_max[2];

    double local_t[2] = {g_adaptive_host_sec, g_adaptive_gpu_sec};
    double glob_t[2]  = {0.0, 0.0};
    MPI_Allreduce(local_t, glob_t, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double max_host = glob_t[0];
    const double max_gpu  = glob_t[1];
    const double win_tot  = max_host + max_gpu;

    double now_wall = (ThisTask == 0) ? my_second() : 0.0;
    MPI_Bcast(&now_wall, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    constexpr double ADAPT_MIN_WINDOW_SEC   = 8.0;
    constexpr double ADAPT_DECAY_WINDOW_SEC = 40.0;
    constexpr double ADAPT_COOLDOWN_SEC     = 90.0;
    constexpr int    ADAPT_MAX_SWITCHES     = 8;

    if(win_tot < ADAPT_MIN_WINDOW_SEC) {return;}
    if(g_adaptive_switches_done >= ADAPT_MAX_SWITCHES ||
       (now_wall - g_adaptive_last_switch_wall) < ADAPT_COOLDOWN_SEC)
    {
        if(win_tot >= ADAPT_DECAY_WINDOW_SEC) {
            g_adaptive_host_sec *= 0.5;
            g_adaptive_gpu_sec  *= 0.5;
        }
        return;
    }

    const double host_share = max_host / win_tot;
    int desired = cur_placement;
    if(cur_placement == PARTICLE_STORAGE_PLACEMENT_DEVICE) {
        const double to_host_thresh = (max_rpg >= 2) ? 0.56 : 0.78;
        if(host_share >= to_host_thresh) {desired = PARTICLE_STORAGE_PLACEMENT_HOST;}
    } else {
        const double to_dev_thresh = (max_rpg >= 2) ? 0.36 : 0.52;
        if(host_share <= to_dev_thresh) {desired = PARTICLE_STORAGE_PLACEMENT_DEVICE;}
    }
    if(desired == cur_placement) {
        if(win_tot >= ADAPT_DECAY_WINDOW_SEC) {
            g_adaptive_host_sec *= 0.5;
            g_adaptive_gpu_sec  *= 0.5;
        }
        return;
    }

    const double t_sw0 = my_second();
    particle_arena::layout_drain("adaptive_particle_placement");
    gpu_particles_arena_release();
    Kokkos::fence("adaptive_particle_placement_pre");
    (void)nlr_mode_a_hbm_mirror_trim_if_idle();
    (void)hydro_substep_dev_pool_trim_if_idle();
    (void)source_reach_map_scratch_trim_if_idle();
#ifdef TRANSPORT_SUBCYCLE
    tsub_hbm_mirror_invalidate();
#endif

    const size_t p_cap = particle_storage_bytes_of(P);
    const size_t c_cap = CellP ? particle_storage_bytes_of(CellP) : 0;
    size_t p_live = (NumPart > 0) ? ((size_t)NumPart * sizeof(struct particle_data)) : 0;
    size_t c_live = (CellP && N_gas > 0) ? ((size_t)N_gas * sizeof(struct gas_cell_data)) : 0;
    if(p_live > p_cap) {p_live = p_cap;}
    if(c_live > c_cap) {c_live = c_cap;}

    if(desired == PARTICLE_STORAGE_PLACEMENT_HOST) {
        /* Collective node + cgroup host-RAM headroom gate BEFORE allocating/first-touching
         * anonymous mmap pages, preventing an OS OOM kill before the rollback vote. */
        if(!gizmo_node_headroom_admits_frac((long long)(p_live + c_live), 0.70)) {
            g_adaptive_last_switch_wall = now_wall;
            g_adaptive_host_sec *= 0.5;
            g_adaptive_gpu_sec  *= 0.5;
            return;
        }
    } else {
        /* Release idle HBM pools before checking GPU headroom for promotion. */
        (void)particle_staging_pool_trim_if_idle();
        gizmo_gpu_device_cache_drain();
        const unsigned long long local_need_u = (unsigned long long)(p_cap + c_cap);
        unsigned long long gpu_need_u = local_need_u;
        if(GizmoGpuComm != MPI_COMM_NULL && GizmoRanksPerGpu > 1) {
            MPI_Allreduce(&local_need_u, &gpu_need_u, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, GizmoGpuComm);
        }
        int local_room = 0;
        size_t free_b = 0, total_b = 0;
        if(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
            const int rpg_loc = (GizmoRanksPerGpu > 0) ? GizmoRanksPerGpu : 1;
            const size_t share_b = total_b / (size_t)rpg_loc;
            if((p_cap + c_cap) <= (size_t)(0.65 * (double)share_b) &&
               (size_t)gpu_need_u <= (size_t)(0.75 * (double)free_b))
            {
                local_room = 1;
            }
        } else {
            (void)cudaGetLastError();
        }
        int all_room = 0;
        MPI_Allreduce(&local_room, &all_room, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(!all_room) {
            g_adaptive_last_switch_wall = now_wall;
            g_adaptive_host_sec *= 0.5;
            g_adaptive_gpu_sec  *= 0.5;
            return;
        }
    }

    int all_ok = 0;
    const char *backing_tag = "ATS_mmap";
    if(desired == PARTICLE_STORAGE_PLACEMENT_HOST) {
        /* Two-phase atomic HBM CudaUVMSpace -> hardware-ATS mmap swap:
         * allocates in Grace LPDDR5X (zero HBM double-alloc), votes on mapping success
         * before first-touching live prefixes on OpenMP threads (rank-local NUMA first-touch
         * with demand-zeroed MaxPart tail), then swaps P/CellP and frees old HBM buffers. */
        backing_tag = "ATS_mmap";
        void *new_p = system_particle_alloc(p_cap, 0);
        void *new_c = (CellP && c_cap > 0) ? system_particle_alloc(c_cap, 0) : NULL;
        int local_ok = (new_p != NULL && (!CellP || c_cap == 0 || new_c != NULL)) ? 1 : 0;
        MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(!all_ok) {
            if(new_p) {(void)system_particle_release(new_p);}
            if(new_c) {(void)system_particle_release(new_c);}
            g_adaptive_last_switch_wall = now_wall;
            g_adaptive_host_sec = 0.0;
            g_adaptive_gpu_sec  = 0.0;
            return;
        }
        if(p_live > 0) {adaptive_parallel_copy_bytes(new_p, P, p_live);}
        if(CellP && new_c && c_live > 0) {adaptive_parallel_copy_bytes(new_c, CellP, c_live);}
        void *old_p = P;
        void *old_c = CellP;
        P = (struct particle_data *)new_p;
        if(CellP && new_c) {CellP = (struct gas_cell_data *)new_c;}
        particle_storage_placement_record(P, p_cap, PARTICLE_STORAGE_PLACEMENT_HOST);
        if(CellP) {particle_storage_placement_record(CellP, c_cap, PARTICLE_STORAGE_PLACEMENT_HOST);}
        gpu_particles_uvm_free(old_p);
        if(old_c) {gpu_particles_uvm_free(old_c);}
    } else {
        /* Two-phase atomic hardware-ATS mmap -> HBM CudaUVMSpace swap (zero HBM double-alloc
         * because old P/CellP live in Grace LPDDR5X). */
        backing_tag = "UVM_HBM";
        void *new_p = NULL, *new_c = NULL;
        try { new_p = Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>("particle_soa_P", p_cap); }
        catch(const std::exception &) { new_p = NULL; }
        if(new_p && CellP && c_cap > 0) {
            try { new_c = Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>("particle_soa_CellP", c_cap); }
            catch(const std::exception &) { new_c = NULL; }
        }
        int local_ok = 0;
        int dev = 0;
        Kokkos::DefaultExecutionSpace exec;
        cudaStream_t stream = exec.cuda_stream();
        if(new_p && (!CellP || c_cap == 0 || new_c) && cudaGetDevice(&dev) == cudaSuccess) {
            const int ok_p = particle_storage_populate_device_buffer(new_p, P, p_cap, p_live, dev, stream);
            const int ok_c = (CellP && new_c)
                             ? particle_storage_populate_device_buffer(new_c, CellP, c_cap, c_live, dev, stream) : 1;
            if(ok_p && ok_c) {
                if(cudaStreamSynchronize(stream) == cudaSuccess) {local_ok = 1;}
                else {(void)cudaGetLastError();}
            } else {
                (void)cudaStreamSynchronize(stream);
                (void)cudaGetLastError();
            }
        } else {
            (void)cudaGetLastError();
        }
        MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(!all_ok) {
            if(new_c) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(new_c);}
            if(new_p) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(new_p);}
            g_adaptive_last_switch_wall = now_wall;
            g_adaptive_host_sec = 0.0;
            g_adaptive_gpu_sec  = 0.0;
            return;
        }
        void *old_p = P;
        void *old_c = CellP;
        P = (struct particle_data *)new_p;
        if(CellP && new_c) {CellP = (struct gas_cell_data *)new_c;}
        particle_storage_placement_record(P, p_cap, PARTICLE_STORAGE_PLACEMENT_DEVICE);
        if(CellP) {particle_storage_placement_record(CellP, c_cap, PARTICLE_STORAGE_PLACEMENT_DEVICE);}
        gpu_particles_uvm_free(old_p);
        if(old_c) {gpu_particles_uvm_free(old_c);}
    }

    particle_arena::layout_changed("adaptive_particle_placement");
    step_timebin_layout_published(true);
    g_adaptive_placement_target = desired;
    WakeupDirtyValid = 0;
    host_walk_shadow_invalidate();
    gpu_sidx_notify_owned_changed();
    gpu_gravtree_reset_solo_comm_cache();
    gpu_force_update_hmax_scratch_release();
    gizmo_gpu_sync_all();
    g_adaptive_host_sec = 0.0;
    g_adaptive_gpu_sec  = 0.0;
    g_adaptive_last_switch_wall = now_wall;
    g_adaptive_switches_done++;

    const double dt_sw = timediff(t_sw0, my_second());
    if(ThisTask == 0) {
        printf("Particle storage: adaptive switch %s -> %s (%s) at step %lld "
               "(host_share=%.1f%%, max_host=%.2fs, max_gpu=%.2fs, rpg=%d, migrate=%.3fs).\n",
               (cur_placement == PARTICLE_STORAGE_PLACEMENT_DEVICE) ? "device" : "host",
               (desired == PARTICLE_STORAGE_PLACEMENT_DEVICE) ? "device" : "host",
               backing_tag, step_num, 100.0 * host_share, max_host, max_gpu, max_rpg, dt_sw);
        fflush(stdout);
    }
#else
    (void)step_num;
#endif
}

/* Whether bulk particle storage (P and CellP) is confirmed device-HBM resident (e.g. Frontier
 * MI250X HBM, Horizon GB200 HBM3e under GPU_PARTICLE_STORAGE_PLACEMENT=2, or discrete PCIe GPUs),
 * as opposed to coherent host system memory (GPU_PARTICLE_STORAGE_IN_SYSTEM_MEMORY=1), host-preferred
 * storage, or CPU builds. Use this predicate to gate GPU-side particle-record offloads that exist
 * specifically to avoid crossing the host-device fabric into device-resident HBM. */
extern "C" int gizmo_particle_storage_is_device_resident(void)
{
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(gizmo_particle_storage_is_host_resident()) {return 0;}
    const int p_on_device = (particle_storage_placement_of(P) == PARTICLE_STORAGE_PLACEMENT_DEVICE);
    const int cellp_on_device = !CellP || (particle_storage_placement_of(CellP) == PARTICLE_STORAGE_PLACEMENT_DEVICE);
    return (p_on_device && cellp_on_device) ? 1 : 0;
}

/* Non-throwing allocation for the GPU transients, one entry point per memory space. Kokkos throws
   when it cannot serve a request, and an exception leaving a dispatcher takes the rank down where it
   stands, before the phase boundary that drains a controlled stop -- so one rank dies and the others
   wait on it. Returning NULL instead lets the caller name what it could not get, ask for the stop and
   return, and the run finishes the way every other failure does. Nothing is caught on success, so a
   run that never exhausts memory pays nothing. The label is forwarded exactly as given, including
   absent: the memory ledger buckets allocations by label prefix, so inventing one here would move a
   call site into a different bucket. */
extern "C" void gizmo_gpu_device_cache_drain(void);
static int device_cache_drain_any(void);
static int mpi_direct_retired_trim(void);

extern "C" void *gizmo_gpu_alloc_shared(size_t nbytes, const char *label)
{
    try { return label ? Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>(label, nbytes)
                       : Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>(nbytes); }
    catch(const std::exception &) {
        int trimmed = particle_staging_pool_trim_if_idle();
        trimmed |= hydro_substep_dev_pool_trim_if_idle();
        trimmed |= nlr_mode_a_hbm_mirror_trim_if_idle();
        trimmed |= transport_substep_kick_pool_trim_if_idle();
        trimmed |= transport_substep_geom_pool_trim_if_idle();
        trimmed |= gpu_let_install_ring_trim_if_idle();
        trimmed |= gpu_ngb_build_scratch_trim_if_idle();
        trimmed |= source_reach_map_scratch_trim_if_idle();
        trimmed |= gpu_pm_pool_trim_if_idle();
        trimmed |= star_direct_gravity_gpu_trim_if_idle();
        trimmed |= gpu_ngb_csr_trim_if_idle();
        trimmed |= gpu_hmax_gather_trim_if_idle();
        trimmed |= density_gpu_pools_trim_if_idle();
        trimmed |= gx_device_receiver_trim_if_idle();
        trimmed |= ghost_device_staging_trim_if_idle();
        trimmed |= device_cache_drain_any();
        if(trimmed)
        {
            try { return label ? Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>(label, nbytes)
                               : Kokkos::kokkos_malloc<GIZMO_KOKKOS_SHARED_SPACE>(nbytes); }
            catch(const std::exception &) {}
        }
        return NULL;
    }
}

/*! Place a shared-space buffer that one side reads far more than the other.
 *
 *  The particle records get their placement inside their own allocator, keyed on how big the
 *  arena is; this is for the buffers that are not particle records and were therefore, until now,
 *  left with no hint at all -- which is not a neutral state. An unhinted managed buffer settles
 *  where it is FIRST TOUCHED and is then reached from the other side page by page, so a structure
 *  the host builds and the device reads ends up host-resident for the whole of every device read
 *  of it, at whatever the fabric costs.
 *
 *  `placement` is one of the PARTICLE_STORAGE_PLACEMENT_* values, so a caller can carry its own
 *  tri-state knob and this stays the one place that knows how to speak to the driver. */
extern "C" void gizmo_gpu_place_shared(void *p, size_t nbytes, int placement, const char *what)
{
    if(!p || nbytes == 0 || placement == PARTICLE_STORAGE_PLACEMENT_NONE) {return;}
    const int on_device = (placement == PARTICLE_STORAGE_PLACEMENT_DEVICE);
    const char *pref_result, *access_result;
    const int accepted = managed_memory_advise(p, nbytes, placement, &pref_result, &access_result);
    if(accepted < 0) {return;}
    /* Reported once per buffer kind rather than per allocation: the tree reallocates whenever it
     * grows, and a line each time would bury the one fact worth having, which is whether the hint
     * was accepted at all. A refusal is named because a later measurement taken against a
     * half-applied hint otherwise reads as a measurement of the default. */
    static int reported_ok = 0, reported_bad = 0;
    if(!accepted) {
        if(!reported_bad && ThisTask == 0) {
            reported_bad = 1;
            printf("%s placement: the %s-preferred hint was not fully applied (preferred location: %s; "
                   "other-side access: %s). Whatever part of it was accepted stands.\n",
                   what ? what : "shared buffer", on_device ? "device" : "host",
                   pref_result, access_result);
            fflush(stdout);
        }
        return;
    }
    if(!reported_ok && ThisTask == 0) {
        reported_ok = 1;
        printf("%s placement: %s-preferred applied (first buffer %g MByte).\n",
               what ? what : "shared buffer", on_device ? "device" : "host",
               (double) nbytes / (1024.0 * 1024.0));
        fflush(stdout);
    }
}

extern "C" void gizmo_gpu_place_shared_device(void *p, size_t nbytes, const char *what)
{
    gizmo_gpu_place_shared(p, nbytes, PARTICLE_STORAGE_PLACEMENT_DEVICE, what);
}

/* Device blocks of a call's lifetime are reused instead of returned.  Each allocation and release costs host time on a GPU --
 * the runtime call, and for Kokkos a copy of the block's header to the device and a wait for it -- tens of times per step on
 * the steps whose device work is small (measured on Grace-Blackwell: ~9.5 ms of a 300 ms step).  A released block of up to
 * DEVICE_CACHE_MAX_BLOCK is kept in a list for its size class (powers of two from DEVICE_CACHE_MIN_CLASS) while the kept
 * total stays within DEVICE_CACHE_CAP, and the next request of that class takes it.  Larger blocks, and releases beyond the
 * cap, go back to the device as before, so a step's memory rises by at most the cap.  The kept bytes are counted as free by
 * gizmo_device_has_room (they come back on demand) and an allocation the device refuses first returns them and retries.
 * A block is kept only after the device is idle, so its next user, on whatever queue, cannot overlap its last one.
 * Builds with no device pass straight through (host memory is not held back). */
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
#define DEVICE_CACHE_ENABLED 1
#endif
#ifdef DEVICE_CACHE_ENABLED
static const size_t DEVICE_CACHE_MIN_CLASS = (size_t) 64 << 10;
static const size_t DEVICE_CACHE_MAX_BLOCK = (size_t) 32 << 20;
static const size_t DEVICE_CACHE_CAP       = (size_t) 256 << 20;
enum { DEVICE_CACHE_CLASSES = 10 };   /* 64 KB .. 32 MB */
static std::mutex g_device_cache_mutex;
static std::unordered_map<void *, int> g_device_cache_issued;   /* block -> size class, for blocks allocated at a class size */
static std::vector<void *> g_device_cache_kept[DEVICE_CACHE_CLASSES];
static size_t g_device_cache_kept_bytes = 0;
static int    g_device_cache_closed = 0;   /* after the release at teardown: pass through */

static int device_cache_class(size_t nbytes)
{
    if(nbytes == 0 || nbytes > DEVICE_CACHE_MAX_BLOCK) {return -1;}
    int c = 0;
    for(size_t s = DEVICE_CACHE_MIN_CLASS; s < nbytes; s <<= 1) {c++;}
    return c;
}
static size_t device_cache_class_bytes(int c) {return DEVICE_CACHE_MIN_CLASS << c;}
#endif

/* Upper bound on the backend allocation request, including Kokkos tracking.
 * Rounded-cache allocation can fall back to exact payload, which is smaller. */
extern "C" size_t gizmo_gpu_device_reservation_bound(size_t nbytes)
{
    if(nbytes == 0) {return 0;}
    size_t bytes = nbytes;
#ifdef DEVICE_CACHE_ENABLED
    const int c = device_cache_class(nbytes);
    if(c >= 0) {bytes = device_cache_class_bytes(c);}
#endif
    const size_t overhead = sizeof(Kokkos::Impl::SharedAllocationHeader);
    return bytes > SIZE_MAX - overhead ? SIZE_MAX : bytes + overhead;
}

static int trim_device_pools_if_idle(void)
{
    int trimmed = particle_staging_pool_trim_if_idle();
    trimmed |= hydro_substep_dev_pool_trim_if_idle();
    trimmed |= nlr_mode_a_hbm_mirror_trim_if_idle();
    trimmed |= transport_substep_kick_pool_trim_if_idle();
    trimmed |= transport_substep_geom_pool_trim_if_idle();
    trimmed |= gpu_let_install_ring_trim_if_idle();
    trimmed |= gpu_ngb_build_scratch_trim_if_idle();
    trimmed |= source_reach_map_scratch_trim_if_idle();
    trimmed |= gpu_pm_pool_trim_if_idle();
    trimmed |= gpu_ngb_csr_trim_if_idle();
    trimmed |= star_direct_gravity_gpu_trim_if_idle();
    trimmed |= gpu_domain_trim_if_idle();
    trimmed |= gpu_hmax_gather_trim_if_idle();
    trimmed |= density_gpu_pools_trim_if_idle();
    trimmed |= gx_device_receiver_trim_if_idle();
    trimmed |= ghost_device_staging_trim_if_idle();
    trimmed |= device_cache_drain_any();
    return trimmed;
}

static void *device_alloc_plain(size_t nbytes, const char *label)
{
    auto allocate = [&]() -> void * {
        try { return label ? Kokkos::kokkos_malloc<GIZMO_KOKKOS_DEVICE_SPACE>(label, nbytes)
                           : Kokkos::kokkos_malloc<GIZMO_KOKKOS_DEVICE_SPACE>(nbytes); }
        catch(const std::exception &) {return nullptr;}
    };
    void *ptr = allocate();
    if(!ptr && nbytes > 0 && trim_device_pools_if_idle()) {ptr = allocate();}
    /* Never hipFree MPI-exposed wire buffers mid-run: Cray GTL caches intra-node IPC
     * mappings by (peer, VA), so recycling an MPI VA causes SDMA copy-engine faults.
     * On genuine HBM exhaustion, return nullptr so callers fall back cleanly to host staging. */
    return ptr;
}

extern "C" void gizmo_gpu_free_shared(void *ptr)
{
    if(ptr) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ptr);}
}

/* Drain every kept block back to the device; returns 1 if any cached block was freed. */
static int device_cache_drain_any(void)
{
#ifdef DEVICE_CACHE_ENABLED
    int drained = 0;
    std::vector<void *> local_kept[DEVICE_CACHE_CLASSES];
    {
        std::lock_guard<std::mutex> guard(g_device_cache_mutex);
        for(int c = 0; c < DEVICE_CACHE_CLASSES; c++) {
            if(!g_device_cache_kept[c].empty()) {drained = 1;}
            for(void *p : g_device_cache_kept[c]) {g_device_cache_issued.erase(p);}
            local_kept[c].swap(g_device_cache_kept[c]);
        }
        g_device_cache_kept_bytes = 0;
    }
    for(int c = 0; c < DEVICE_CACHE_CLASSES; c++) {
        for(void *p : local_kept[c]) {Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(p);}
    }
    return drained;
#else
    return 0;
#endif
}

/* Every kept block back to the device (an allocation it refused, and teardown). */
extern "C" void gizmo_gpu_device_cache_drain(void)
{
    (void) device_cache_drain_any();
}

/* Before Kokkos::finalize: nothing kept may outlive it, and later releases pass straight through. */
extern "C" void gizmo_gpu_device_cache_release(void)
{
#ifdef DEVICE_CACHE_ENABLED
    {std::lock_guard<std::mutex> guard(g_device_cache_mutex); g_device_cache_closed = 1;}
    gizmo_gpu_device_cache_drain();
#endif
}

/* Bytes kept for reuse: free in every sense but the device's own count. */
extern "C" size_t gizmo_gpu_device_cache_bytes(void)
{
#ifdef DEVICE_CACHE_ENABLED
    std::lock_guard<std::mutex> guard(g_device_cache_mutex);
    return g_device_cache_kept_bytes;
#else
    return 0;
#endif
}

extern "C" void *gizmo_gpu_alloc_device(size_t nbytes, const char *label)
{
#ifdef DEVICE_CACHE_ENABLED
    const int c = device_cache_class(nbytes);
    if(c >= 0) {
        {
            std::lock_guard<std::mutex> guard(g_device_cache_mutex);
            if(!g_device_cache_closed && !g_device_cache_kept[c].empty()) {
                void *p = g_device_cache_kept[c].back();
                g_device_cache_kept[c].pop_back();
                g_device_cache_kept_bytes -= device_cache_class_bytes(c);
                auto it = g_device_cache_issued.find(p);
                if(it != g_device_cache_issued.end()) { it->second = c; }
                return p;
            }
        }
        /* a class-size block under one label, so kept bytes are never booked to whichever caller first used the size */
        void *p = device_alloc_plain(device_cache_class_bytes(c), "gpu_device_cache");
        if(!p) {
            (void) hydro_substep_dev_pool_trim_if_idle();
            (void) nlr_mode_a_hbm_mirror_trim_if_idle();
            (void) transport_substep_kick_pool_trim_if_idle();
            (void) transport_substep_geom_pool_trim_if_idle();
            (void) gpu_let_install_ring_trim_if_idle();
        (void) gpu_ngb_build_scratch_trim_if_idle();
        (void) source_reach_map_scratch_trim_if_idle();
            (void) gpu_pm_pool_trim_if_idle();
            (void) star_direct_gravity_gpu_trim_if_idle();
        (void) gpu_hmax_gather_trim_if_idle();
        (void) density_gpu_pools_trim_if_idle();
            (void) gx_device_receiver_trim_if_idle();
            (void) ghost_device_staging_trim_if_idle();
            gizmo_gpu_device_cache_drain();
            p = device_alloc_plain(device_cache_class_bytes(c), "gpu_device_cache");
        }
        if(p) {
            std::lock_guard<std::mutex> guard(g_device_cache_mutex);
            try {g_device_cache_issued[p] = c;}
            catch(const std::bad_alloc &) {g_device_cache_issued.erase(p);}
            return p;
        }
        /* Rounded class-size allocation failed even after draining the cache: retry at exact nbytes as non-cacheable. */
        p = device_alloc_plain(nbytes, label);
        if(p) {std::lock_guard<std::mutex> guard(g_device_cache_mutex); g_device_cache_issued.erase(p);}
        return p;
    }
    void *p = device_alloc_plain(nbytes, label);
    if(!p && nbytes > 0) {
        (void) hydro_substep_dev_pool_trim_if_idle();
        (void) nlr_mode_a_hbm_mirror_trim_if_idle();
        (void) transport_substep_kick_pool_trim_if_idle();
        (void) transport_substep_geom_pool_trim_if_idle();
        (void) gpu_let_install_ring_trim_if_idle();
        (void) gpu_ngb_build_scratch_trim_if_idle();
        (void) gpu_pm_pool_trim_if_idle();
        (void) star_direct_gravity_gpu_trim_if_idle();
        (void) gpu_hmax_gather_trim_if_idle();
        (void) density_gpu_pools_trim_if_idle();
        (void) gx_device_receiver_trim_if_idle();
        (void) ghost_device_staging_trim_if_idle();
        gizmo_gpu_device_cache_drain();
        p = device_alloc_plain(nbytes, label);
    }
    /* this address may once have held a class-size block released without this function: it is not one now */
    if(p) {std::lock_guard<std::mutex> guard(g_device_cache_mutex); g_device_cache_issued.erase(p);}
    return p;
#else
    return device_alloc_plain(nbytes, label);
#endif
}

static void gizmo_gpu_free_device_impl(void *ptr, int do_fence)
{
    if(!ptr) {return;}
#ifdef DEVICE_CACHE_ENABLED
    int maybe_cache = 0;
    {
        std::lock_guard<std::mutex> guard(g_device_cache_mutex);
        auto it = g_device_cache_issued.find(ptr);
        if(it != g_device_cache_issued.end()) {
            if(it->second < 0) { return; } /* already in cache: ignore duplicate free */
            if(!g_device_cache_closed &&
               g_device_cache_kept_bytes + device_cache_class_bytes(it->second) <= DEVICE_CACHE_CAP) {
                maybe_cache = 1;
            } else {
                g_device_cache_issued.erase(it);
            }
        }
    }
    if(maybe_cache) {
        if(do_fence) {Kokkos::fence("gizmo_gpu_free_device: keep the block for reuse");}   /* no queue may still use it */
        std::lock_guard<std::mutex> guard(g_device_cache_mutex);
        auto it = g_device_cache_issued.find(ptr);
        if(it != g_device_cache_issued.end()) {
            if(it->second < 0) { return; }
            const int c = it->second;
            const size_t blk_bytes = device_cache_class_bytes(c);
            if(!g_device_cache_closed && g_device_cache_kept_bytes + blk_bytes <= DEVICE_CACHE_CAP) {
                try {
                    g_device_cache_kept[c].push_back(ptr);
                    g_device_cache_kept_bytes += blk_bytes;
                    it->second = ~c;
                    return;
                } catch(const std::bad_alloc &) {
                    /* Host bookkeeping OOM: fall through and return the block directly to the device. */
                }
            }
            g_device_cache_issued.erase(it);
        }
    }
#else
    (void) do_fence;
#endif
    Kokkos::kokkos_free<GIZMO_KOKKOS_DEVICE_SPACE>(ptr);
}

extern "C" void gizmo_gpu_free_device(void *ptr) {gizmo_gpu_free_device_impl(ptr, 1);}
extern "C" void gizmo_gpu_free_device_unfenced(void *ptr) {gizmo_gpu_free_device_impl(ptr, 0);}

static std::mutex g_mpi_direct_mutex;
static std::vector<void *> g_mpi_direct_retired;
static GizmoDomainMpiWindows g_let_mpi_windows = {};

extern "C" int gizmo_gpu_let_hbm_fits(size_t bytes)
{
    size_t free_bytes = 0, total_bytes = 0;
    if(!gizmo_gpu_device_memory(&free_bytes, &total_bytes) || total_bytes == 0) {return 0;}
    /* Leave fixed headroom min(19 GiB, 19/64 * total_bytes): exact 45 GiB on 64 GiB MI250X, 77 GiB on 96 GiB GH200, 161 GiB on 180 GiB GB200. */
    const size_t reserve = std::min<size_t>(19ULL << 30, (total_bytes / 64ULL) * 19ULL);
    const size_t budget = total_bytes - reserve;
    const size_t used = total_bytes - std::min(total_bytes, free_bytes);
    /* Charge simultaneous LET allocations from ranks sharing this GCD (fail closed if sharing unknown). */
    if(GizmoRanksPerGpu <= 0) {return 0;}
    const size_t ranks = size_t(GizmoRanksPerGpu);
    return used <= budget && bytes <= (budget - used) / ranks && bytes <= free_bytes / ranks;
}

static int gizmo_gpu_ensure_mpi_windows_pool(void)
{
    if(!gizmo_mpi_gpu_direct_enabled() || gizmo_gpu_default_space_is_host()) {return 0;}
    if(!g_let_mpi_windows.recv[GIZMO_DOMAIN_WINDOW_SLABS - 1]) {
        if(!gizmo_gpu_let_hbm_fits(2ULL * GIZMO_DOMAIN_WINDOW_SLABS * GIZMO_LET_WINDOW_BYTES)) {return 0;}
        GizmoDomainMpiWindows fresh = {};
        for(int i = 0; i < GIZMO_DOMAIN_WINDOW_SLABS; ++i) {
            fresh.send[i] = static_cast<unsigned char *>(gizmo_gpu_alloc_mpi_direct(GIZMO_LET_WINDOW_BYTES, "let_mpi_send"));
            fresh.recv[i] = static_cast<unsigned char *>(gizmo_gpu_alloc_mpi_direct(GIZMO_LET_WINDOW_BYTES, "let_mpi_recv"));
            if(!fresh.send[i] || !fresh.recv[i]) {
                for(auto *p : fresh.send) {gizmo_gpu_free_mpi_direct(p);}
                for(auto *p : fresh.recv) {gizmo_gpu_free_mpi_direct(p);}
                return 0;
            }
        }
        g_let_mpi_windows = fresh;
    }
    return 1;
}

extern "C" int gizmo_gpu_let_mpi_windows(GizmoLetMpiWindows *windows)
{
    *windows = {};
    if(!gizmo_gpu_ensure_mpi_windows_pool()) {return 0;}
    for(int i = 0; i < 2; ++i) {
        windows->send[i] = g_let_mpi_windows.send[i];
        windows->recv[i] = g_let_mpi_windows.recv[i];
    }
    return 1;
}

/* Read-only readiness peek for the first two send/recv GPU-direct windows.
 * Never allocates, initializes, or grows the pool; returns 1 on ready, 0 with
 * zeroed output otherwise. */
extern "C" int gizmo_gpu_let_mpi_windows_peek(GizmoLetMpiWindows *windows)
{
    if(!windows) {return 0;}
    *windows = {};
    if(!gizmo_mpi_gpu_direct_enabled() || gizmo_gpu_default_space_is_host()) {return 0;}
    if(!g_let_mpi_windows.recv[GIZMO_DOMAIN_WINDOW_SLABS - 1]) {return 0;}
    for(int i = 0; i < 2; ++i) {
        if(!g_let_mpi_windows.send[i] || !g_let_mpi_windows.recv[i]) {return 0;}
    }
    for(int i = 0; i < 2; ++i) {
        windows->send[i] = g_let_mpi_windows.send[i];
        windows->recv[i] = g_let_mpi_windows.recv[i];
    }
    return 1;
}

extern "C" int gizmo_gpu_domain_mpi_windows(GizmoDomainMpiWindows *windows)
{
    *windows = {};
    if(!gizmo_gpu_ensure_mpi_windows_pool()) {return 0;}
    *windows = g_let_mpi_windows;
    return 1;
}
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
struct MpiDirectAllocation {
    size_t bytes;
    std::string label;
};
static std::unordered_map<void *, MpiDirectAllocation> g_mpi_direct_allocations;

static void mpi_direct_fence_before_hip_free(void)
{
    try {Kokkos::fence("gizmo_gpu_free_mpi_direct");}
    catch(...) {
        try {Kokkos::fence("gizmo_gpu_free_mpi_direct recovery");}
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "gizmo_gpu_free_mpi_direct: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "gizmo_gpu_free_mpi_direct: device fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}
#endif

extern "C" void *gizmo_gpu_alloc_mpi_direct(size_t nbytes, const char *label)
{
    if(nbytes == 0 || gizmo_gpu_default_space_is_host()) {return nullptr;}
#ifdef KOKKOS_ENABLE_HIP
    /* Cray GTL caches HIP IPC mappings by peer and VA. Keep wire storage outside the
     * Kokkos hipMallocAsync pool, which can unmap and recycle those addresses. */
    void *ptr = nullptr;
    hipError_t status = hipMalloc(&ptr, nbytes);
    if(status == hipErrorOutOfMemory) {
        (void)hipGetLastError();
        if(trim_device_pools_if_idle()) {status = hipMalloc(&ptr, nbytes);}
    }
    if(status != hipSuccess) {(void)hipGetLastError(); return nullptr;}
    try {
        std::lock_guard<std::mutex> guard(g_mpi_direct_mutex);
        auto entry = g_mpi_direct_allocations.emplace(ptr, MpiDirectAllocation{nbytes, label ? label : ""});
        /* Feed the same Tools callbacks as kokkos_malloc<HIPSpace>. */
        try {
            Kokkos::Tools::allocateData(Kokkos::Tools::make_space_handle(Kokkos::HIPSpace::name()),
                                        entry.first->second.label, ptr, nbytes);
        } catch(...) {
            g_mpi_direct_allocations.erase(entry.first);
            throw;
        }
    } catch(const std::bad_alloc &) {
        /* This allocation has never been used by a kernel or exposed to MPI. */
        mpi_direct_fence_before_hip_free();
        (void)hipFree(ptr);
        return nullptr;
    }
    return ptr;
#elif defined(KOKKOS_ENABLE_CUDA)
    /* Dedicated base device allocation outside cudaMallocAsync pools so CUDA IPC handles stay valid. */
    void *ptr = nullptr;
    cudaError_t status = cudaMalloc(&ptr, nbytes);
    if(status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        if(trim_device_pools_if_idle()) {status = cudaMalloc(&ptr, nbytes);}
    }
    if(status != cudaSuccess) {(void)cudaGetLastError(); return nullptr;}
    try {
        std::lock_guard<std::mutex> guard(g_mpi_direct_mutex);
        auto entry = g_mpi_direct_allocations.emplace(ptr, MpiDirectAllocation{nbytes, label ? label : ""});
        try {
            Kokkos::Tools::allocateData(Kokkos::Tools::make_space_handle(Kokkos::CudaSpace::name()),
                                        entry.first->second.label, ptr, nbytes);
        } catch(...) {
            g_mpi_direct_allocations.erase(entry.first);
            throw;
        }
    } catch(const std::bad_alloc &) {
        mpi_direct_fence_before_hip_free();
        (void)cudaFree(ptr);
        return nullptr;
    }
    return ptr;
#else
    return gizmo_gpu_alloc_device(nbytes, label);
#endif
}

extern "C" void gizmo_gpu_free_mpi_direct(void *ptr)
{
    if(!ptr || gizmo_gpu_default_space_is_host()) {return;}
#ifdef KOKKOS_ENABLE_HIP
    mpi_direct_fence_before_hip_free();
    std::lock_guard<std::mutex> guard(g_mpi_direct_mutex);
    auto entry = g_mpi_direct_allocations.find(ptr);
    if(entry == g_mpi_direct_allocations.end()) {return;}
    if(hipFree(ptr) != hipSuccess) {
        (void)hipGetLastError();
        gizmo_request_controlled_stop(90009001, "gizmo_gpu_free_mpi_direct: hipFree failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    Kokkos::Tools::deallocateData(Kokkos::Tools::make_space_handle(Kokkos::HIPSpace::name()),
                                  std::move(entry->second.label), ptr, entry->second.bytes);
    g_mpi_direct_allocations.erase(entry);
#elif defined(KOKKOS_ENABLE_CUDA)
    mpi_direct_fence_before_hip_free();
    std::lock_guard<std::mutex> guard(g_mpi_direct_mutex);
    auto entry = g_mpi_direct_allocations.find(ptr);
    if(entry == g_mpi_direct_allocations.end()) {return;}
    if(cudaFree(ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        gizmo_request_controlled_stop(90009001, "gizmo_gpu_free_mpi_direct: cudaFree failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    Kokkos::Tools::deallocateData(Kokkos::Tools::make_space_handle(Kokkos::CudaSpace::name()),
                                  std::move(entry->second.label), ptr, entry->second.bytes);
    g_mpi_direct_allocations.erase(entry);
#else
    gizmo_gpu_free_device(ptr);
#endif
}

bool gizmo_gpu_grow_mpi_direct(char *&ptr, size_t &capacity, size_t need, const char *label)
{
    if(need <= capacity) {return true;}
    /* Geometric growth headroom (1.25x) avoids repeated retirements on incremental size creep,
     * falling back to exact-fit if the extra 25% would exceed available HBM headroom. */
    size_t alloc_need = need;
    if(capacity > 0) {
        const size_t pad = capacity / 4;
        const size_t geom = (capacity <= SIZE_MAX - pad) ? (capacity + pad) : need;
        if(geom > need && gizmo_device_has_room(geom, 0.5)) {
            alloc_need = geom;
        }
    }
    char *fresh = (char *)gizmo_gpu_alloc_mpi_direct(alloc_need, label);
    if(!fresh && alloc_need > need) {
        alloc_need = need;
        fresh = (char *)gizmo_gpu_alloc_mpi_direct(alloc_need, label);
    }
    if(!fresh) {return false;}
    /* MPI may still cache the old address even though the exchange has drained. */
    if(ptr) {
        try {
            std::lock_guard<std::mutex> guard(g_mpi_direct_mutex);
            g_mpi_direct_retired.push_back(ptr);
        } catch(const std::bad_alloc &) {
            gizmo_gpu_free_mpi_direct(fresh);
            return false;
        }
    }
    ptr = fresh;
    capacity = alloc_need;
    return true;
}

static int mpi_direct_retired_trim(void)
{
    std::vector<void *> retired;
    {
        std::lock_guard<std::mutex> guard(g_mpi_direct_mutex);
        retired.swap(g_mpi_direct_retired);
    }
    for(void *ptr : retired) {gizmo_gpu_free_mpi_direct(ptr);}
    return !retired.empty();
}

void gizmo_gpu_mpi_direct_release(void)
{
    for(auto *p : g_let_mpi_windows.send) {gizmo_gpu_free_mpi_direct(p);}
    for(auto *p : g_let_mpi_windows.recv) {gizmo_gpu_free_mpi_direct(p);}
    g_let_mpi_windows = {};
    (void)mpi_direct_retired_trim();
}

extern "C" void gizmo_gpu_fence_device(void) {Kokkos::fence("gizmo_gpu_fence_device");}
extern "C" int  gizmo_gpu_is_host_backend(void) {return gizmo_gpu_default_space_is_host() ? 1 : 0;}

/* Host->device copy ordered on Kokkos::DefaultExecutionSpace (not across unrelated
   non-default streams). Callers using separate execution-space instances must fence
   those instances explicitly before reusing dst_device. */
extern "C" void gizmo_gpu_copy_to_device(void *dst_device, const void *src_host, size_t nbytes)
{
    if(nbytes == 0) {return;}
    Kokkos::DefaultExecutionSpace exec;
    Kokkos::deep_copy(exec,
                      Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((char *) dst_device, nbytes),
                      Kokkos::View<const char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((const char *) src_host, nbytes));
    exec.fence("gizmo_gpu_copy_to_device");
}

/* A large copy from PAGEABLE host memory to the device, through one small page-locked staging buffer in chunks.
   One deep_copy of a gigabyte-sized pageable buffer stalls for seconds at random on Grace + Blackwell (the device LET
   install, fire2ics on one node: 1.3-6.6 s on ~6% of exchanges for 1.2-2.2 GB, mean 0.1 s), and every rank then waits for
   the one that stalled; staged in 64 MB chunks it did not stall once in 160 exchanges (max 0.19 s). Pinning the whole
   buffer instead also removed the stalls, but holding gigabytes page-locked per rank slowed the next large managed
   allocation 5-13x on a node short of host memory, so only the staging buffer is pinned: 64 MB per rank, allocated on
   first use, kept (counted in the ledger's pinned-host family) and released by gizmo_gpu_copy_staging_release at teardown;
   if it cannot be had it is not asked for again.
   Each chunk's copy completes before the next chunk is written into the buffer (fenced on exec), so the buffer is
   never refilled under a copy still reading it. Without the staging buffer (it could not be had) the plain copy runs. */
/* Double-buffered 2 x 32 MiB persistent page-locked staging (same 64 MiB total pinned footprint
   as the prior single 64 MiB buffer): overlaps OpenMP host copy/pack into slot (k+1)&1 with async
   H2D/D2H DMA of slot k&1 via per-slot GizmoGpuEvents, avoiding intermediate exec.fence() stalls
   and accelerating medium (1..64 MiB) pageable transfers as well. */
static void  *g_copy_staging[2] = {NULL, NULL};
static size_t g_copy_staging_slot_bytes = 0;
static int    g_copy_staging_refused = 0;   /* the pinned allocation failed once: not asked for again */
static GizmoGpuEvent g_copy_staging_ev[2];
static int    g_copy_staging_ev_ready = 0;
static const size_t COPY_STAGING_SLOT_BYTES  = (size_t) 32 << 20;
static const size_t COPY_STAGING_MIN_BYTES   = (size_t)  1 << 20;
static const size_t COPY_STAGING_PIECE_BYTES = (size_t)  1 << 20;

static int gizmo_gpu_copy_staging_ensure(void)
{
    if(gizmo_gpu_default_space_is_host()) {return 0;}
    if(g_copy_staging[0] && g_copy_staging[1]) {return 1;}
    if(g_copy_staging_refused) {return 0;}
    g_copy_staging[0] = gizmo_gpu_alloc_pinned_host(COPY_STAGING_SLOT_BYTES, "copy_to_device_staging_0");
    g_copy_staging[1] = g_copy_staging[0] ? gizmo_gpu_alloc_pinned_host(COPY_STAGING_SLOT_BYTES, "copy_to_device_staging_1") : NULL;
    if(g_copy_staging[0] && g_copy_staging[1]) {
        g_copy_staging_slot_bytes = COPY_STAGING_SLOT_BYTES;
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, (long long)(2 * g_copy_staging_slot_bytes));
        if(g_copy_staging_ev[0].create() == 0 && g_copy_staging_ev[1].create() == 0) {
            g_copy_staging_ev_ready = 1;
        } else {
            g_copy_staging_ev[0].destroy(); g_copy_staging_ev[1].destroy();
            g_copy_staging_ev_ready = 0;
        }
        return 1;
    }
    if(g_copy_staging[0]) {gizmo_gpu_free_pinned_host(g_copy_staging[0]); g_copy_staging[0] = NULL;}
    if(g_copy_staging[1]) {gizmo_gpu_free_pinned_host(g_copy_staging[1]); g_copy_staging[1] = NULL;}
    g_copy_staging_slot_bytes = 0;
    g_copy_staging_refused = 1;
    return 0;
}

extern "C" int gizmo_gpu_copy_staging_get_slots(void **slot0_out, void **slot1_out, size_t *slot_bytes_out)
{
    if(!gizmo_gpu_copy_staging_ensure()) {
        if(slot0_out) {*slot0_out = NULL;}
        if(slot1_out) {*slot1_out = NULL;}
        if(slot_bytes_out) {*slot_bytes_out = 0;}
        return 0;
    }
    if(slot0_out) {*slot0_out = g_copy_staging[0];}
    if(slot1_out) {*slot1_out = g_copy_staging[1];}
    if(slot_bytes_out) {*slot_bytes_out = g_copy_staging_slot_bytes;}
    return 1;
}

extern "C" int gizmo_gpu_copy_to_device_staged(void *dst_device, const void *src_host, size_t nbytes)
{
    if(nbytes == 0) {return 1;}
    auto fail_staged = [&](const char *msg, Kokkos::DefaultExecutionSpace *ex_opt) -> int {
        /* Always drain the submitting execution space before returning so callers can
         * safely release/reuse buffers on the way to the collective stop poll. If the
         * recovery fence itself fails, device completion is unknown and later cleanup
         * fences would throw and strand MPI peers -> fail-fast per gizmo_fatal.h. */
        try {
            if(ex_opt) { ex_opt->fence("gizmo_gpu_copy_to_device_staged_err"); }
            else       { Kokkos::DefaultExecutionSpace().fence("gizmo_gpu_copy_to_device_staged_err"); }
        } catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s (recovery fence failed: %s)", msg, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        if(ex_opt && g_copy_staging_ev_ready) {
            g_copy_staging_ev[0].destroy();
            g_copy_staging_ev[1].destroy();
            g_copy_staging_ev_ready = 0;
        }
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        return 0;
    };
    if(nbytes < COPY_STAGING_MIN_BYTES || !gizmo_gpu_copy_staging_ensure()) {
        try {
            gizmo_gpu_copy_to_device(dst_device, src_host, nbytes);
        } catch(const std::exception &) {
            return fail_staged("gizmo_gpu_copy_to_device_staged: direct H2D copy failed", NULL);
        }
        return 1;
    }
    Kokkos::DefaultExecutionSpace exec;
    int slot = 0;
    int in_flight[2] = {0, 0};
    int ev_ok[2] = {0, 0};
    for(size_t off = 0; off < nbytes; off += g_copy_staging_slot_bytes)
    {
        if(in_flight[slot]) {
            if(ev_ok[slot]) {
                if(g_copy_staging_ev[slot].synchronize() != 0) {
                    return fail_staged("gizmo_gpu_copy_to_device_staged: event synchronize failed", &exec);
                }
            } else {
                try { exec.fence("gizmo_gpu_copy_to_device_staged"); }
                catch(const std::exception &) {
                    return fail_staged("gizmo_gpu_copy_to_device_staged: fence failed", &exec);
                }
            }
            in_flight[slot] = 0;
            ev_ok[slot] = 0;
        }
        const size_t n = (nbytes - off < g_copy_staging_slot_bytes) ? nbytes - off : g_copy_staging_slot_bytes;
        const long npieces = (long) ((n + COPY_STAGING_PIECE_BYTES - 1) / COPY_STAGING_PIECE_BYTES);
        char *dst_s = (char *) g_copy_staging[slot];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(npieces > 1)
#endif
        for(long q = 0; q < npieces; q++)
        {
            const size_t a = (size_t) q * COPY_STAGING_PIECE_BYTES;
            const size_t m = (n - a < COPY_STAGING_PIECE_BYTES) ? n - a : COPY_STAGING_PIECE_BYTES;
            memcpy(dst_s + a, (const char *) src_host + off + a, m);
        }
        try {
            Kokkos::deep_copy(exec,
                              Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((char *) dst_device + off, n),
                              Kokkos::View<const char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dst_s, n));
        } catch(const std::exception &) {
            return fail_staged("gizmo_gpu_copy_to_device_staged: staged H2D copy failed", &exec);
        }
        ev_ok[slot] = (g_copy_staging_ev_ready && g_copy_staging_ev[slot].record(exec) == 0) ? 1 : 0;
        if(!ev_ok[slot]) {
            try { exec.fence("gizmo_gpu_copy_to_device_staged"); }
            catch(const std::exception &) {
                return fail_staged("gizmo_gpu_copy_to_device_staged: fallback fence failed", &exec);
            }
        }
        in_flight[slot] = ev_ok[slot];
        slot ^= 1;
    }
    try { exec.fence("gizmo_gpu_copy_to_device_staged"); }
    catch(const std::exception &) {
        return fail_staged("gizmo_gpu_copy_to_device_staged: final fence failed", &exec);
    }
    return 1;
}

extern "C" int gizmo_gpu_copy_to_device_staged_batch(const struct gizmo_gpu_copy_region *regions, int n_regions)
{
    if(!regions || n_regions <= 0) {return 1;}
    size_t total_bytes = 0;
    for(int r = 0; r < n_regions; r++) {
        if(regions[r].nbytes == 0) {continue;}
        if(regions[r].nbytes > SIZE_MAX - total_bytes) {total_bytes = SIZE_MAX; break;}
        total_bytes += regions[r].nbytes;
    }
    if(total_bytes == 0) {return 1;}
    /* Small batches already share one host lifetime. Queue their copies
     * together without allocating pinned staging or fencing each region. */
    const bool staged = total_bytes >= COPY_STAGING_MIN_BYTES && gizmo_gpu_copy_staging_ensure();
    Kokkos::DefaultExecutionSpace exec;
    auto fail_batch = [&](const char *msg) -> int {
        try {
            exec.fence("gizmo_gpu_copy_to_device_staged_batch_err");
        } catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s (recovery fence failed: %s)", msg, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        if(staged && g_copy_staging_ev_ready) {
            g_copy_staging_ev[0].destroy();
            g_copy_staging_ev[1].destroy();
            g_copy_staging_ev_ready = 0;
        }
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        return 0;
    };
    if(!staged) {
        using Device = Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using Host = Kokkos::View<const char *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        try {
            for(int r = 0; r < n_regions; r++) {
                const auto &reg = regions[r];
                if(reg.nbytes > 0) {
                    Kokkos::deep_copy(exec, Device((char *)reg.dst_device, reg.nbytes),
                                      Host((const char *)reg.src_host, reg.nbytes));
                }
            }
            exec.fence("gizmo_gpu_copy_to_device_staged_batch_direct");
        } catch(...) {
            return fail_batch("gizmo_gpu_copy_to_device_staged_batch: direct H2D copy failed");
        }
        return 1;
    }
    int slot = 0;
    size_t slot_used = 0;
    int in_flight[2] = {0, 0};
    int ev_ok[2] = {0, 0};
    auto retire_slot = [&]() -> int {
        if(slot_used == 0) {return 1;}
        ev_ok[slot] = (g_copy_staging_ev_ready && g_copy_staging_ev[slot].record(exec) == 0) ? 1 : 0;
        if(!ev_ok[slot]) {
            try { exec.fence("gizmo_gpu_copy_to_device_staged_batch"); }
            catch(const std::exception &) {
                return fail_batch("gizmo_gpu_copy_to_device_staged_batch: fallback fence failed");
            }
        }
        in_flight[slot] = ev_ok[slot];
        slot ^= 1;
        slot_used = 0;
        return 1;
    };
    auto acquire_slot = [&]() -> int {
        if(!in_flight[slot]) {return 1;}
        if(ev_ok[slot]) {
            if(g_copy_staging_ev[slot].synchronize() != 0) {
                return fail_batch("gizmo_gpu_copy_to_device_staged_batch: event synchronize failed");
            }
        } else {
            try { exec.fence("gizmo_gpu_copy_to_device_staged_batch"); }
            catch(const std::exception &) {
                return fail_batch("gizmo_gpu_copy_to_device_staged_batch: fence failed");
            }
        }
        in_flight[slot] = 0;
        ev_ok[slot] = 0;
        return 1;
    };
    constexpr size_t kAlign = 64;
    for(int r = 0; r < n_regions; r++) {
        const size_t rbytes = regions[r].nbytes;
        if(rbytes == 0) {continue;}
        char *const dst_base = (char *) regions[r].dst_device;
        const char *const src_base = (const char *) regions[r].src_host;
        for(size_t off = 0; off < rbytes; ) {
            const size_t aligned_used = (slot_used + (kAlign - 1)) & ~(kAlign - 1);
            if(aligned_used >= g_copy_staging_slot_bytes) {
                if(!retire_slot()) {return 0;}
            } else {
                slot_used = aligned_used;
            }
            if(slot_used == 0 && !acquire_slot()) {return 0;}
            const size_t avail = g_copy_staging_slot_bytes - slot_used;
            const size_t rem = rbytes - off;
            const size_t n = (rem < avail) ? rem : avail;
            char *const dst_s = (char *) g_copy_staging[slot] + slot_used;
            const long npieces = (long) ((n + COPY_STAGING_PIECE_BYTES - 1) / COPY_STAGING_PIECE_BYTES);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(npieces > 1)
#endif
            for(long q = 0; q < npieces; q++) {
                const size_t a = (size_t) q * COPY_STAGING_PIECE_BYTES;
                const size_t m = (n - a < COPY_STAGING_PIECE_BYTES) ? n - a : COPY_STAGING_PIECE_BYTES;
                memcpy(dst_s + a, src_base + off + a, m);
            }
            try {
                Kokkos::deep_copy(exec,
                                  Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dst_base + off, n),
                                  Kokkos::View<const char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dst_s, n));
            } catch(const std::exception &) {
                return fail_batch("gizmo_gpu_copy_to_device_staged_batch: staged H2D copy failed");
            }
            slot_used += n;
            off += n;
            if(slot_used >= g_copy_staging_slot_bytes) {
                if(!retire_slot()) {return 0;}
            }
        }
    }
    try { exec.fence("gizmo_gpu_copy_to_device_staged_batch"); }
    catch(const std::exception &) {
        return fail_batch("gizmo_gpu_copy_to_device_staged_batch: final fence failed");
    }
    return 1;
}

extern "C" void gizmo_gpu_copy_staging_release(void)
{
    if(!g_copy_staging[0] && !g_copy_staging[1]) {return;}
    if(g_copy_staging_ev_ready) {
        g_copy_staging_ev[0].destroy();
        g_copy_staging_ev[1].destroy();
        g_copy_staging_ev_ready = 0;
    }
    size_t freed = 0;
    for(int s = 0; s < 2; s++) {
        if(g_copy_staging[s]) {
            gizmo_gpu_free_pinned_host(g_copy_staging[s]);
            g_copy_staging[s] = NULL;
            freed += g_copy_staging_slot_bytes;
        }
    }
    if(freed > 0) {gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -(long long) freed);}
    g_copy_staging_slot_bytes = 0;
}

extern "C" void gizmo_gpu_copy_to_host(void *dst_host, const void *src_device, size_t nbytes)
{
    if(nbytes == 0) {return;}
    Kokkos::fence("gizmo_gpu_copy_to_host");   /* device-wide: the source may have been written by a library on its own stream */
    Kokkos::deep_copy(Kokkos::View<char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((char *) dst_host, nbytes),
                      Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((const char *) src_device, nbytes));
}

template <bool HostToDevice>
static int gizmo_gpu_copy_pinned_impl(void *dst, const void *src, size_t nbytes,
                                      const char *fn_name, const char *fence_lbl,
                                      const char *err_fence_lbl, const char *dir_tag)
{
    if(nbytes == 0) {return 1;}
    try {
        Kokkos::DefaultExecutionSpace exec;
        if constexpr (HostToDevice) {
            Kokkos::deep_copy(exec,
                              Kokkos::View<char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((char *) dst, nbytes),
                              Kokkos::View<const char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((const char *) src, nbytes));
        } else {
            Kokkos::deep_copy(exec,
                              Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((char *) dst, nbytes),
                              Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((const char *) src, nbytes));
        }
        exec.fence(fence_lbl);
    } catch(...) {
        try {
            Kokkos::DefaultExecutionSpace().fence(err_fence_lbl);
        } catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s: direct %s copy failed (recovery fence failed: %s)", fn_name, dir_tag, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s: direct %s copy failed (recovery fence failed: unknown exception)", fn_name, dir_tag);
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        char smsg[160];
        snprintf(smsg, sizeof(smsg), "%s: direct %s copy failed", fn_name, dir_tag);
        gizmo_request_controlled_stop(90009001, smsg, __FILE__, __LINE__, __FUNCTION__);
        return 0;
    }
    return 1;
}

extern "C" int gizmo_gpu_copy_to_device_pinned(void *dst_device, const void *src_pinned_host, size_t nbytes)
{
    return gizmo_gpu_copy_pinned_impl<true>(dst_device, src_pinned_host, nbytes,
                                            "gizmo_gpu_copy_to_device_pinned",
                                            "gizmo_gpu_copy_to_device_pinned",
                                            "gizmo_gpu_copy_to_device_pinned_err",
                                            "H2D");
}

extern "C" int gizmo_gpu_copy_from_device_pinned(void *dst_pinned_host, const void *src_device, size_t nbytes)
{
    return gizmo_gpu_copy_pinned_impl<false>(dst_pinned_host, src_device, nbytes,
                                             "gizmo_gpu_copy_from_device_pinned",
                                             "gizmo_gpu_copy_from_device_pinned",
                                             "gizmo_gpu_copy_from_device_pinned_err",
                                             "D2H");
}

extern "C" int gizmo_gpu_copy_from_device_staged(void *dst_host, const void *src_device, size_t nbytes)
{
    if(nbytes == 0) {return 1;}
    auto fail_staged_d2h = [&](const char *msg, Kokkos::DefaultExecutionSpace *ex_opt) -> int {
        /* Mirror H2D recovery contract: always drain before returning so pinned staging slots
         * are never reused while DMA may still be in flight; fail-fast if the drain itself fails. */
        try {
            if(ex_opt) { ex_opt->fence("gizmo_gpu_copy_from_device_staged_err"); }
            else       { Kokkos::DefaultExecutionSpace().fence("gizmo_gpu_copy_from_device_staged_err"); }
        } catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s (recovery fence failed: %s)", msg, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        if(ex_opt && g_copy_staging_ev_ready) {
            g_copy_staging_ev[0].destroy();
            g_copy_staging_ev[1].destroy();
            g_copy_staging_ev_ready = 0;
        }
        gizmo_request_controlled_stop(90009001, msg, __FILE__, __LINE__, __FUNCTION__);
        return 0;
    };
    if(nbytes < COPY_STAGING_MIN_BYTES || !gizmo_gpu_copy_staging_ensure()) {
        try {
            Kokkos::DefaultExecutionSpace exec;
            Kokkos::deep_copy(exec,
                              Kokkos::View<char*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((char *) dst_host, nbytes),
                              Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((const char *) src_device, nbytes));
            exec.fence("gizmo_gpu_copy_from_device_staged_direct");
        } catch(const std::exception &) {
            return fail_staged_d2h("gizmo_gpu_copy_from_device_staged: direct D2H copy failed", NULL);
        }
        return 1;
    }
    Kokkos::DefaultExecutionSpace exec;
    const size_t chunk = g_copy_staging_slot_bytes;
    int slot = 0;
    int in_flight[2] = {0, 0};
    int ev_ok[2] = {0, 0};
    size_t pending_off[2] = {0, 0}, pending_n[2] = {0, 0};
    auto drain_slot = [&](int s) -> int {
        if(!in_flight[s]) {return 1;}
        if(ev_ok[s]) {
            if(g_copy_staging_ev[s].synchronize() != 0) {
                return fail_staged_d2h("gizmo_gpu_copy_from_device_staged: event synchronize failed", &exec);
            }
        } else {
            try { exec.fence("gizmo_gpu_copy_from_device_staged"); }
            catch(const std::exception &) {
                return fail_staged_d2h("gizmo_gpu_copy_from_device_staged: drain fence failed", &exec);
            }
        }
        in_flight[s] = 0; ev_ok[s] = 0;
        const size_t n = pending_n[s], off = pending_off[s];
        const char *src_s = (const char *) g_copy_staging[s];
        const long npieces = (long)((n + COPY_STAGING_PIECE_BYTES - 1) / COPY_STAGING_PIECE_BYTES);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(npieces > 1 && gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, (long long) n))
#endif
        for(long q = 0; q < npieces; q++) {
            const size_t a = (size_t) q * COPY_STAGING_PIECE_BYTES;
            const size_t m = (n - a < COPY_STAGING_PIECE_BYTES) ? n - a : COPY_STAGING_PIECE_BYTES;
            memcpy((char *) dst_host + off + a, src_s + a, m);
        }
        return 1;
    };
    for(size_t off = 0; off < nbytes; off += chunk) {
        if(!drain_slot(slot)) {return 0;}
        const size_t n = (nbytes - off < chunk) ? (nbytes - off) : chunk;
        char *dst_s = (char *) g_copy_staging[slot];
        try {
            Kokkos::deep_copy(exec,
                              Kokkos::View<char*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(dst_s, n),
                              Kokkos::View<const char*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((const char *) src_device + off, n));
        } catch(const std::exception &) {
            return fail_staged_d2h("gizmo_gpu_copy_from_device_staged: async D2H copy failed", &exec);
        }
        pending_off[slot] = off;
        pending_n[slot] = n;
        ev_ok[slot] = (g_copy_staging_ev_ready && g_copy_staging_ev[slot].record(exec) == 0) ? 1 : 0;
        in_flight[slot] = 1;
        slot ^= 1;
    }
    /* Drain older in-flight slot first so its host memcpy overlaps with the final chunk's DMA. */
    if(!drain_slot(slot)) {return 0;}
    if(!drain_slot(slot ^ 1)) {return 0;}
    return 1;
}

extern "C" void *gizmo_gpu_alloc_host(size_t nbytes, const char *label)
{
    try { return label ? Kokkos::kokkos_malloc<Kokkos::HostSpace>(label, nbytes)
                       : Kokkos::kokkos_malloc<Kokkos::HostSpace>(nbytes); }
    catch(const std::exception &) {
        if(particle_staging_pool_trim_if_idle())
        {
            try { return label ? Kokkos::kokkos_malloc<Kokkos::HostSpace>(label, nbytes)
                               : Kokkos::kokkos_malloc<Kokkos::HostSpace>(nbytes); }
            catch(const std::exception &) {}
        }
        return NULL;
    }
}

/* Page-locked host memory is a node resource: it cannot be paged out, so what one rank pins is
   gone for every other process on the node until it is released. Callers hold it for a bounded
   span and check the result like every allocation here. */
extern "C" void *gizmo_gpu_alloc_pinned_host(size_t nbytes, const char *label)
{
    try { return label ? Kokkos::kokkos_malloc<GIZMO_KOKKOS_PINNED_HOST_SPACE>(label, nbytes)
                       : Kokkos::kokkos_malloc<GIZMO_KOKKOS_PINNED_HOST_SPACE>(nbytes); }
    catch(const std::exception &) {
        int pin_trimmed = particle_staging_pool_trim_if_idle();
        pin_trimmed |= gpu_pm_pool_trim_if_idle();
        pin_trimmed |= gpu_hmax_gather_trim_if_idle();
        if(pin_trimmed)
        {
            try { return label ? Kokkos::kokkos_malloc<GIZMO_KOKKOS_PINNED_HOST_SPACE>(label, nbytes)
                               : Kokkos::kokkos_malloc<GIZMO_KOKKOS_PINNED_HOST_SPACE>(nbytes); }
            catch(const std::exception &) {}
        }
        return NULL;
    }
}

extern "C" void gizmo_gpu_free_pinned_host(void *ptr)
{
    if(ptr) {Kokkos::kokkos_free<GIZMO_KOKKOS_PINNED_HOST_SPACE>(ptr);}
}

extern "C" void gpu_particles_uvm_free(void *ptr)
{
    /* Paired with gpu_particles_uvm_alloc so a capacity change can allocate the replacement
       buffer before releasing the old one. Lives here, not in allocate.cc, for the same reason
       the alloc does: that TU must not include <Kokkos_Core.hpp>. */
    if(ptr) {
        for(auto &r : particle_storage_placements) {if(r.buffer == ptr) {r.buffer = NULL; r.bytes = 0; r.placement = PARTICLE_STORAGE_PLACEMENT_NONE;}}
#if defined(KOKKOS_ENABLE_CUDA)
        if(system_particle_release(ptr)) {return;}
#endif
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ptr);
    }
}

extern "C" int gizmo_gpu_get_pci_bus_id(char *buf, int len)
{
#if defined(KOKKOS_ENABLE_HIP)
    if(!buf || len <= 1) {return 0;}
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return 0; }
    if(hipDeviceGetPCIBusId(buf, len, dev) != hipSuccess) { (void)hipGetLastError(); buf[0] = '\0'; return 0; }
    buf[len - 1] = '\0';
    return (buf[0] != '\0') ? 1 : 0;
#elif defined(KOKKOS_ENABLE_CUDA)
    if(!buf || len <= 1) {return 0;}
    buf[0] = '\0';
    int dev = 0;
    if(cudaGetDevice(&dev) != cudaSuccess) {(void)cudaGetLastError(); return 0;}
    if(cudaDeviceGetPCIBusId(buf, len, dev) != cudaSuccess) {(void)cudaGetLastError(); buf[0] = '\0'; return 0;}
    buf[len - 1] = '\0';
    return (buf[0] != '\0') ? 1 : 0;
#else
    if(buf && len > 0) {buf[0] = '\0';}
    return 0;
#endif
}

#if defined(KOKKOS_ENABLE_HIP)
static void hip_prefetch_checked(const void *ptr, size_t nbytes, int dev, hipStream_t stream)
{
    if(!ptr || nbytes == 0) {return;}
    size_t free_b = 0, total_b = 0;
    if(hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
        const int rpg = (GizmoRanksPerGpu > 0) ? GizmoRanksPerGpu : 1;
        const size_t share_b = total_b / (size_t)rpg;
        /* Guard against obvious HBM over-commit (already-resident pages are not in free_b,
         * so gate against this rank's total HBM share). */
        if(nbytes > (size_t)(0.80 * (double)share_b)) {return;}
    } else {
        (void)hipGetLastError();
    }
    const hipError_t rc = hipMemPrefetchAsync(ptr, nbytes, dev, stream);
    if(rc != hipSuccess) {
        (void)hipGetLastError();
        static int reported_prefetch_err = 0;
        if(!reported_prefetch_err && ThisTask == 0) {
            reported_prefetch_err = 1;
            printf("Particle storage: hipMemPrefetchAsync returned '%s' (%zu bytes); continuing without prefetch.\n",
                   hipGetErrorString(rc), nbytes);
            fflush(stdout);
        }
    }
}
#elif defined(KOKKOS_ENABLE_CUDA)
static void cuda_prefetch_checked(const void *ptr, size_t nbytes, int dev, cudaStream_t stream)
{
    if(!ptr || nbytes == 0) {return;}
    size_t free_b = 0, total_b = 0;
    if(cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        const int rpg = (GizmoRanksPerGpu > 0) ? GizmoRanksPerGpu : 1;
        const size_t share_b = total_b / (size_t)rpg;
        if(nbytes > (size_t)(0.80 * (double)share_b)) {return;}
    } else {
        (void)cudaGetLastError();
    }
    const cudaError_t rc = cuda_memory_prefetch_async(ptr, nbytes, dev, stream);
    if(rc != cudaSuccess) {
        (void)cudaGetLastError();
        static int reported_prefetch_err = 0;
        if(!reported_prefetch_err && ThisTask == 0) {
            reported_prefetch_err = 1;
            printf("Particle storage: cudaMemPrefetchAsync returned '%s' (%zu bytes); continuing without prefetch.\n",
                   cudaGetErrorString(rc), nbytes);
            fflush(stdout);
        }
    }
}
#endif

void gpu_particles_arena_prefetch_ranges_both(int p_start, int p_count, int gas_start, int gas_count,
                                            int other_start, int other_count)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    if(p_count <= 0 && gas_count <= 0 && other_count <= 0) {return;}
    if(gizmo_gpu_memory_is_host_coherent() || !gizmo_particle_storage_device_reads_in_place()) {return;}
    int dev = 0;
#if defined(KOKKOS_ENABLE_HIP)
    if(hipGetDevice(&dev) != hipSuccess) {(void)hipGetLastError(); return;}
    hipStream_t stream = Kokkos::DefaultExecutionSpace().hip_stream();
    auto prefetch = [&](const void *ptr, size_t bytes) {hip_prefetch_checked(ptr, bytes, dev, stream);};
#else
    if(cudaGetDevice(&dev) != cudaSuccess) {(void)cudaGetLastError(); return;}
    cudaStream_t stream = Kokkos::DefaultExecutionSpace().cuda_stream();
    auto prefetch = [&](const void *ptr, size_t bytes) {
#if CUDART_VERSION >= 13000
        const cudaMemLocation location = {cudaMemLocationTypeDevice, dev};
        const cudaError_t rc = cudaMemPrefetchAsync(ptr, bytes, location, 0, stream);
#else
        const cudaError_t rc = cudaMemPrefetchAsync(ptr, bytes, dev, stream);
#endif
        if(rc != cudaSuccess) {(void)cudaGetLastError();}
    };
#endif
    auto prefetch_range = [&](const auto *base, int start, int count, int capacity) {
        if(!base || start < 0 || count <= 0 || start >= capacity) {return;}
        const int limit = capacity - start;
        const int length = count < limit ? count : limit;
        prefetch(base + start, (size_t) length * sizeof(*base));
    };
    prefetch_range(P, p_start, p_count, All.MaxPart);
    prefetch_range(CellP, gas_start, gas_count, All.MaxPartGas);
    prefetch_range(P, other_start, other_count, All.MaxPart);
#if defined(KOKKOS_ENABLE_HIP)
    if(hipStreamSynchronize(stream) != hipSuccess) {(void)hipGetLastError();}
#else
    if(cudaStreamSynchronize(stream) != cudaSuccess) {(void)cudaGetLastError();}
#endif
#else
    (void)p_start; (void)p_count; (void)gas_start; (void)gas_count; (void)other_start; (void)other_count;
#endif
}

extern "C" void gpu_particles_arena_prefetch_ranges_both(int p_start, int p_count, int gas_start, int gas_count)
{
    gpu_particles_arena_prefetch_ranges_both(p_start, p_count, gas_start, gas_count, 0, 0);
}

extern "C" void gpu_particles_arena_prefetch_range_to_device(int start, int count, int include_cellp)
{
#if defined(KOKKOS_ENABLE_HIP)
    if(start < 0) {return;}
    gpu_particles_arena_prefetch_ranges_both(start, count, start, include_cellp ? count : 0);
#elif defined(KOKKOS_ENABLE_CUDA)
    if(count <= 0 || start < 0) {return;}
    if(!gizmo_particle_storage_is_device_resident()) {return;}
    if(!std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value) {return;}
    int dev = 0;
    if(cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return; }
    cudaStream_t stream = Kokkos::DefaultExecutionSpace().cuda_stream();
    if(P && start < All.MaxPart) {
        int n_p = count;
        if(n_p > All.MaxPart - start) {n_p = All.MaxPart - start;}
        if(n_p > 0) {
            cuda_prefetch_checked(P + start, (size_t)n_p * sizeof(struct particle_data), dev, stream);
        }
    }
    if(include_cellp && CellP && start < All.MaxPartGas) {
        int n_c = count;
        if(n_c > All.MaxPartGas - start) {n_c = All.MaxPartGas - start;}
        if(n_c > 0) {
            cuda_prefetch_checked(CellP + start, (size_t)n_c * sizeof(struct gas_cell_data), dev, stream);
        }
    }
    if(cudaStreamSynchronize(stream) != cudaSuccess) {(void)cudaGetLastError();}
#else
    (void)start; (void)count; (void)include_cellp;
#endif
}

extern "C" void gpu_particles_arena_prefetch_after_rearrange(int device_only_append)
{
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    /* The device touched the swapped records and scanned for dead slots.
       Let later consumers migrate individual pages after a device-only append. */
    if(device_only_append && gizmo_particle_storage_is_device_resident()) {return;}
#else
    (void)device_only_append;
#endif
    gpu_particles_arena_prefetch_to_device();
}

static int g_uvm_mapped_part_hw = 0;
static int g_uvm_mapped_gas_hw = 0;

extern "C" void gpu_particles_arena_reset_mapped_hw(int part_hw, int gas_hw)
{
    g_uvm_mapped_part_hw = (part_hw > 0) ? part_hw : 0;
    g_uvm_mapped_gas_hw = (gas_hw > 0) ? gas_hw : 0;
}

extern "C" void gpu_particles_arena_prefetch_tail_async(int need_part, int need_gas)
{
#if defined(KOKKOS_ENABLE_HIP)
    if(hip_memory_is_host_coherent_apu()) {return;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return;}
    if(need_part > All.MaxPart) {need_part = All.MaxPart;}
    if(need_gas > All.MaxPartGas) {need_gas = All.MaxPartGas;}
    const bool do_p = (P && need_part > g_uvm_mapped_part_hw);
    const bool do_c = (CellP && need_gas > g_uvm_mapped_gas_hw);
    if(!do_p && !do_c) {return;}
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return; }
    hipStream_t stream = Kokkos::DefaultExecutionSpace().hip_stream();
    if(do_p) {
        const size_t off = (size_t)g_uvm_mapped_part_hw;
        const size_t cnt = (size_t)(need_part - g_uvm_mapped_part_hw);
        hip_prefetch_checked(P + off, cnt * sizeof(struct particle_data), dev, stream);
        g_uvm_mapped_part_hw = need_part;
    }
    if(do_c) {
        const size_t off = (size_t)g_uvm_mapped_gas_hw;
        const size_t cnt = (size_t)(need_gas - g_uvm_mapped_gas_hw);
        hip_prefetch_checked(CellP + off, cnt * sizeof(struct gas_cell_data), dev, stream);
        g_uvm_mapped_gas_hw = need_gas;
    }
#elif defined(KOKKOS_ENABLE_CUDA)
    if(!gizmo_particle_storage_is_device_resident()) {return;}
    if(!std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value) {return;}
    if(need_part > All.MaxPart) {need_part = All.MaxPart;}
    if(need_gas > All.MaxPartGas) {need_gas = All.MaxPartGas;}
    const bool do_p = (P && need_part > g_uvm_mapped_part_hw);
    const bool do_c = (CellP && need_gas > g_uvm_mapped_gas_hw);
    if(!do_p && !do_c) {return;}
    int dev = 0;
    if(cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return; }
    cudaStream_t stream = Kokkos::DefaultExecutionSpace().cuda_stream();
    if(do_p) {
        const size_t off = (size_t)g_uvm_mapped_part_hw;
        const size_t cnt = (size_t)(need_part - g_uvm_mapped_part_hw);
        cuda_prefetch_checked(P + off, cnt * sizeof(struct particle_data), dev, stream);
        g_uvm_mapped_part_hw = need_part;
    }
    if(do_c) {
        const size_t off = (size_t)g_uvm_mapped_gas_hw;
        const size_t cnt = (size_t)(need_gas - g_uvm_mapped_gas_hw);
        cuda_prefetch_checked(CellP + off, cnt * sizeof(struct gas_cell_data), dev, stream);
        g_uvm_mapped_gas_hw = need_gas;
    }
#else
    (void)need_part; (void)need_gas;
#endif
}

static void gpu_particles_arena_prefetch_to_device_impl(bool sync)
{
#if defined(KOKKOS_ENABLE_HIP)
    if(hip_memory_is_host_coherent_apu()) {return;}
    if(!gizmo_particle_storage_device_reads_in_place()) {return;}
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return; }
    hipStream_t stream = Kokkos::DefaultExecutionSpace().hip_stream();
    if(NumPart > 0 && P) {
        int n_p = NumPart;
        if(n_p > All.MaxPart) {n_p = All.MaxPart;}
        if(n_p > 0) {
            hip_prefetch_checked(P, (size_t)n_p * sizeof(struct particle_data), dev, stream);
            if(n_p > g_uvm_mapped_part_hw) {g_uvm_mapped_part_hw = n_p;}
        }
    }
    if(N_gas > 0 && CellP) {
        int n_c = N_gas;
        if(n_c > All.MaxPartGas) {n_c = All.MaxPartGas;}
        if(n_c > 0) {
            hip_prefetch_checked(CellP, (size_t)n_c * sizeof(struct gas_cell_data), dev, stream);
            if(n_c > g_uvm_mapped_gas_hw) {g_uvm_mapped_gas_hw = n_c;}
        }
    }
    if(sync && hipStreamSynchronize(stream) != hipSuccess) {(void)hipGetLastError();}
#elif defined(KOKKOS_ENABLE_CUDA)
    if(!gizmo_particle_storage_is_device_resident()) {return;}
    if(!std::is_same<GIZMO_KOKKOS_SHARED_SPACE, Kokkos::CudaUVMSpace>::value) {return;}
    int dev = 0;
    if(cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return; }
    cudaStream_t stream = Kokkos::DefaultExecutionSpace().cuda_stream();
    if(NumPart > 0 && P) {
        int n_p = NumPart;
        if(n_p > All.MaxPart) {n_p = All.MaxPart;}
        if(n_p > 0) {
            cuda_prefetch_checked(P, (size_t)n_p * sizeof(struct particle_data), dev, stream);
            if(n_p > g_uvm_mapped_part_hw) {g_uvm_mapped_part_hw = n_p;}
        }
    }
    if(N_gas > 0 && CellP) {
        int n_c = N_gas;
        if(n_c > All.MaxPartGas) {n_c = All.MaxPartGas;}
        if(n_c > 0) {
            cuda_prefetch_checked(CellP, (size_t)n_c * sizeof(struct gas_cell_data), dev, stream);
            if(n_c > g_uvm_mapped_gas_hw) {g_uvm_mapped_gas_hw = n_c;}
        }
    }
    if(sync && cudaStreamSynchronize(stream) != cudaSuccess) {(void)cudaGetLastError();}
#else
    (void)sync;
#endif
}

extern "C" void gpu_particles_arena_prefetch_to_device(void)
{
    gpu_particles_arena_prefetch_to_device_impl(true);
}

extern "C" void gpu_particles_arena_prefetch_to_device_async(void)
{
    gpu_particles_arena_prefetch_to_device_impl(false);
}

extern "C" struct particle_data *gpu_particles_arena_P(void)     {return arena_valid_ ? arena_P     : NULL;}
extern "C" struct gas_cell_data *gpu_particles_arena_CellP(void) {return arena_valid_ ? arena_CellP : NULL;}
extern "C" int gpu_particles_arena_capacity(void)                {return arena_capacity_;}
extern "C" int gpu_particles_arena_valid(void)                   {return arena_valid_;}

extern "C" void *gizmo_gpu_stream_event_create(void)
{
    GizmoGpuEvent *ev = new (std::nothrow) GizmoGpuEvent();
    if(!ev) {return NULL;}
    if(ev->create() != 0) {delete ev; return NULL;}
    return (void *)ev;
}

extern "C" int gizmo_gpu_stream_event_record(void *ev_ptr)
{
    if(!ev_ptr) {return -1;}
    GizmoGpuEvent *ev = (GizmoGpuEvent *)ev_ptr;
    return ev->record(Kokkos::DefaultExecutionSpace());
}

int gizmo_gpu_stream_event_record_on_exec(void *ev_ptr, const Kokkos::DefaultExecutionSpace &space)
{
    if(!ev_ptr) {return -1;}
    GizmoGpuEvent *ev = (GizmoGpuEvent *)ev_ptr;
    return ev->record(space);
}

extern "C" int gizmo_gpu_stream_event_query(void *ev_ptr)
{
    if(!ev_ptr) {return 1;}
    GizmoGpuEvent *ev = (GizmoGpuEvent *)ev_ptr;
    const int st = ev->query();
    if(st == GIZMO_GPU_EVENT_COMPLETE)  {return 1;}
    if(st == GIZMO_GPU_EVENT_NOT_READY) {return 0;}
    return -1;
}

extern "C" int gizmo_gpu_stream_event_sync(void *ev_ptr)
{
    if(!ev_ptr) {return 0;}
    GizmoGpuEvent *ev = (GizmoGpuEvent *)ev_ptr;
    return ev->synchronize();
}

extern "C" void gizmo_gpu_stream_event_destroy(void *ev_ptr)
{
    if(!ev_ptr) {return;}
    GizmoGpuEvent *ev = (GizmoGpuEvent *)ev_ptr;
    ev->destroy();
    delete ev;
}
