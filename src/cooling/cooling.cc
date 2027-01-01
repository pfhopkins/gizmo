/* Standard and Kokkos headers must precede global_data_all_struct.h
 * (its macros may conflict with stdlib names). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <climits>
#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../declarations/multifluid_helpers.h"

#ifdef HYDRO_MULTIFLUID_DM_COOLING
/* DMCoolTables OWNER (mirrors the CoolTables pattern below at line ~94 for
   cooling_tables_t). __managed__ definition must precede ANY include path that
   pulls sidm/dm_fluid_functions.h (most notably eos/eos_functions.h:382), so
   nvcc rejects `extern + __managed__ in same TU`. Builder bodies (dm_*_impl
   + InitCool_dm) appear later in this file, after sidm/dm_fluid_functions.h
   is in scope (they call dm_g_integral et al.). Per the cooling_tables.h:50-57
   rule, this owner TU does NOT extern-declare DMCoolTables anywhere; the
   definition itself is sufficient and any other declaration would conflict. */
#include "../sidm/dm_cooling_tables.h"
#if defined(GIZMO_GPU_COMPILER)
__managed__ struct dm_cooling_tables_t DMCoolTables = {-1.0, 9.0, 0, nullptr, nullptr, nullptr, nullptr, nullptr};
#else
struct dm_cooling_tables_t DMCoolTables = {-1.0, 9.0, 0, nullptr, nullptr, nullptr, nullptr, nullptr};
#endif
#endif /* HYDRO_MULTIFLUID_DM_COOLING */

/* On CUDA, nvcc uses the FIRST declaration's execution-space attributes.
   proto.h declares RT functions as host-only (no __device__).  If proto.h
   is seen first, device calls get stubs returning 0.  Fix: include the RT
   function DEFINITIONS (rt_functions.h with KOKKOS_INLINE_FUNCTION bodies)
   BEFORE proto.h.  rt_functions.h and its dependencies (eos_functions.h)
   need a few forward declarations that normally come from proto.h/cooling.h. */
#include "../declarations/gpu_numeric_macros.h"
#include "../declarations/gpu_error_check.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../system/gpu_particles_arena.h"
#include "../core/transport_subcycle.h"
#include "../mesh/source_reach_map.h"
GIZMO_GPU_FUNCTION double sigmoid_sqrt(double x); /* forward decl; defined inline in proto.h */
GIZMO_GPU_FUNCTION double ThermalProperties(double u, double rho, int target, double *mu_guess, double *ne_guess, double *nH0_guess, double *nHp_guess, struct particle_data *pp, struct gas_cell_data *cell);
/* Forward decls for symbols called by eos_functions.h / rt_functions.h under
   various FIRE / COOL_MOLECFRAC / SINGLE_STAR flag combinations.  Must be declared
   before the including headers so overload resolution inside their inline bodies
   succeeds.  Bodies live in proto.h / predict_functions.h / this TU's body. */
/* get_equilibrium_dust_temperature_estimate body moved to radiation/rt_functions.h
 * as KOKKOS_INLINE_FUNCTION so eos_functions.h (and any other __host__ __device__
 * caller) can call it from device passes without nvc++ warning #20011-D. */
GIZMO_GPU_FUNCTION double evaluate_NH_from_GradRho(MyFloat gradrho[3], double rkern, double rho, double numngb_ndim, double include_h, int target, struct particle_data *pp);
GIZMO_GPU_FUNCTION double evaluate_NH_from_GradRho(const Vec3<MyFloat>& gradrho, double rkern, double rho, double numngb_ndim, double include_h, int target, struct particle_data *pp);
#if defined(EOS_TRUELOVE_PRESSURE) || defined(TRUELOVE_CRITERION_PRESSURE)
/* mesh/kernel.h needed BEFORE eos_functions.h: KERNEL_FAC_FROM_FORCESOFT_TO_PLUMMER
 * macro is used inside eos_functions.h's set_eos_pressure_impl Truelove
 * pressure branch. It is included here rather than from inside
 * eos_functions.h, whose other includers do not all need it (kernel.h
 * carries #pragma once, so a second inclusion below is harmless). */
#include "../mesh/kernel.h"
#endif
/* Outside the conditional above: the shutdown release is needed in every build,
   not only the ones that pull kernel.h. */
#include "../mesh/gpu_neighbor_list.h"   /* gx_touched_set_release at shutdown */
#include "../mesh/mode_b_local_walker.h"
#include "../gravity/gpu_gravity_tree.h" /* gpu_node_dirty_release at shutdown */
#include "../gravity/forcetree.h"        /* force_tree_release_retained at shutdown */
#include "../gravity/gpu_topology_build.h" /* gpu_topology_build_release at shutdown */
#include "../gravity/gpu_morton.h"       /* gpu_morton_release at shutdown */
#include "../gravity/gpu_peano_walk.h"   /* gpu_peano_walk_release at shutdown */
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_FIRE_RT_LOCALRP)
#include "../galaxy_sf/galsf_gpu_decls.h"  /* mechfb/radfb_rp shutdown releases */
#endif
#include "../eos/eos_functions.h"
#include "../eos/hydrogen_molecule_functions.h"
#include "../core/timestep_functions.h"
KOKKOS_FUNCTION double gas_dust_heating_coeff(int i, double T, double Tdust, struct particle_data *pp, struct gas_cell_data *cell);
#include "../radiation/rt_functions.h"
#ifdef SGCHEM_ACTS_ON_GAS
#include "sgchem/sgchem_gas.h"
#endif
#if defined(RT_SOURCE_INJECTION) && defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
#include "../radiation/rt_source_injection_loop_api.h"
#endif
#include "../core/proto.h"
#include "../gravity/gpu_gravtree.h"
#include "../core/timestep_control.h"
#include "../sidm/dm_fluid_functions.h"      /* set_dark_eos_pressure (called from set_eos_pressure_impl above; also pulled via eos_functions.h transitively but explicit is clearer) */
#include "../sidm/dm_cooling_functions.h"    /* HYDRO_MULTIFLUID_DM_COOLING cooling chain + do_dark_cooling_for_particle (DMCoolTables defined above) */
#include "./cooling.h"
#ifdef TRANSPORT_SUBCYCLE
#include "../mesh/neighbor_list.h"
extern const int64_t *transport_subcycle_pair_starts(void);
#endif
/* evaluate_NH_from_GradRho — single source in predict_functions.h */
#include "../core/predict_functions.h"
/* CR utility functions (cosmic_ray_utilities.cc is not GPU_OBJS) */
#include "../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
#include "../hydro/cr_shock_finder.h"

static KOKKOS_INLINE_FUNCTION void cr_shock_finish_cooling(int i, struct particle_data *pp, struct gas_cell_data *cell)
{
    const double payment = cell[i].CRShockCoolingPayment;
    if(payment > 0.) {cr_shock_deposit_paid_energy(i, payment, pp, cell);}
    cell[i].CRShockCoolingPayment = 0.;
}
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
/* Lambda_Dust_HighTemperature_Gas_ISM is called from CoolingRate, which is
 * device-callable, so its definition lives in this header. */
#include "../solids/ism_dust_chemistry_functions.h"
#endif
/* Simple steady-state chemistry — single source in simple_chemistry.h */
#include "./simple_chemistry.h"
#ifdef ELASTIC_STATE_DEPENDENT_STRENGTH
#include "../mesh/kernel.h"                        /* kernel_main, for the tensile-instability factor elastic_physics_functions.h defines */
#include "../solids/elastic_physics_functions.h" /* elastic_project_after_eos_P, in the post-cooling tail */
#endif
#ifdef TRANSPORT_SUBCYCLE
#include "../hydro/hydro_pair_types.h"
#include "../hydro/density_gpu.h"
void transport_subcycle_inplace_kick_gpu_buffers_release(void);
extern void hydro_substep_dev_cache_set_defer_out_dl(int);
extern int  hydro_substep_dev_cache_note_stream_fenced(void);
extern void hydro_substep_dev_cache_get_kick_views(int *, int **, void **, int *, void **, int *, int *, int *);
extern void transport_substep_async_note_pending(void);
extern void transport_substep_async_note_fenced(void);
extern void transport_substep_async_drain(const char *);
extern int  transport_substep_check_launch_error_unfenced(const char *, int);
extern int  hydro_substep_dev_cache_can_pack_ghosts_device(void);
extern int  hydro_substep_dev_cache_can_pack_ghosts_device_pre_kick(void);
extern int  hydro_substep_dev_cache_is_cells_active(void);
extern int  hydro_substep_dev_cache_check_deferred_error(void);
extern int  hydro_substep_dev_cache_pack_ghosts_device_enqueue(const Kokkos::DefaultExecutionSpace &exec,
                                                               const int *d_slots, char *d_buf, int n, size_t rb);
#endif
/* NOTE: set_eos_pressure and finish_cooling_host_deferred_dust_updates are
 * intentionally NOT called inside do_the_cooling_for_particle (host or device).
 * Their bodies call ThermalProperties (which calls convert_u_to_temp ->
 * hydrogen_molecule chain), doubling the device stack depth and causing CUDA OOM
 * on the H200. Both are instead routed into a separate post_cooling_tail
 * device kernel:
 *   - set_eos_pressure_impl runs in the device tail, in every configuration.
 *   - dust + molecfrac + DelayTimeHII run in the device tail when
 *     GALSF_ISMDUSTCHEM_MODEL. Their host wrapper
 *     finish_cooling_host_deferred_dust_updates is no longer invoked from the
 *     GPU-path scatter loop; only the CPU OMP fallback below still calls it.
 * For non-ISMDUSTCHEM builds, the second-half molecfrac update and the
 * DelayTimeHII countdown live inside do_the_cooling_for_particle (lines ~860+,
 * #if !defined(GALSF_ISMDUSTCHEM_MODEL)) so they always run. The
 * GALSF_ISMDUSTCHEM_MODEL gate on the device-tail dust+molecfrac+HII block is
 * coupling parity with that existing branch, not a physics gate. */

/*!
 * This file contains the routines for optically-thin cooling (generally aimed towards simulations of the ISM,
 *   galaxy formation, and cosmology). A wide range of heating/cooling processes are included, including
 *   free-free, metal-line, Compton, collisional, photo-ionization and recombination, and more. Some of these
 *   are controlled by individual modules that need to be enabled or disabled explicitly.
 */

/*! A file like this was originally part of the GADGET3 code developed by Volker Springel. But the code has been almost completely rewritten
 *   and massively modified/extended for GIZMO, primarily by Phil Hopkins, Mike Grudic, and Alex Richings.
 */

/* Cooling tables consolidated into a single struct (cooling_tables.h).
   With GPU offload: __managed__ so device kernels can access directly.
   Without: plain static. Pointer members point to separately allocated memory.
   Included unconditionally: builds without cooling still define the empty view
   this file hands out, and that definition needs the complete type. */
#include "cooling_tables.h"

#ifdef COOLING

#if !defined(CHIMES)
#if defined(GIZMO_GPU_COMPILER)
__managed__ struct cooling_tables_t CoolTables = {-1.0, 9.0, 0, NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL, 0,0,0,0,0,0,0, -1.0, 0.0};
#else
struct cooling_tables_t CoolTables = {-1.0, 9.0, 0, NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL, 0,0,0,0,0,0,0, -1.0, 0.0};
#endif

/* Host-DRAM read-only shadow of CoolTables (~737 KB) for discrete-HBM GPU builds so CPU
 * cooling solves (small-N host path and abandon replay) read CPU DRAM / L2/L3 cache rather
 * than device-preferred SharedSpace in GPU HBM. Device passes always read CoolTables. */
static struct cooling_tables_t CoolTablesHost = {-1.0, 9.0, 0, NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL, 0,0,0,0,0,0,0, -1.0, 0.0};
static int CoolTablesHost_owns_arrays = 0;

static KOKKOS_INLINE_FUNCTION const struct cooling_tables_t &cooling_tables_active(void)
{
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return CoolTables;
#else
    return CoolTablesHost;
#endif
}

static void cooling_tables_sync_host_scalars(void)
{
    const double a_now = All.cf_atime;
    if(a_now > 0.0 && a_now != CoolTables.uvb_atime_cached) {
        CoolTables.uvb_atime_cached = -1.0;
        CoolTables.uvb_atime_fac = 7.8e-3 * pow(a_now, 3.9) / (1. + pow(DMAX(-1. + 1. / a_now, 0.001) / 1.7, 4.4));
        CoolTables.uvb_atime_cached = a_now;
    }
    if(!CoolTablesHost_owns_arrays) {
        CoolTablesHost = CoolTables;
        return;
    }
    CoolTablesHost.Tmin             = CoolTables.Tmin;
    CoolTablesHost.Tmax             = CoolTables.Tmax;
    CoolTablesHost.deltaT           = CoolTables.deltaT;
    CoolTablesHost.J_UV             = CoolTables.J_UV;
    CoolTablesHost.gJH0             = CoolTables.gJH0;
    CoolTablesHost.gJHep            = CoolTables.gJHep;
    CoolTablesHost.gJHe0            = CoolTables.gJHe0;
    CoolTablesHost.epsH0            = CoolTables.epsH0;
    CoolTablesHost.epsHep           = CoolTables.epsHep;
    CoolTablesHost.epsHe0           = CoolTables.epsHe0;
    CoolTablesHost.uvb_atime_cached = CoolTables.uvb_atime_cached;
    CoolTablesHost.uvb_atime_fac    = CoolTables.uvb_atime_fac;
}

static void cooling_tables_sync_host_atomic(void)
{
    cooling_tables_sync_host_scalars();
    if(!CoolTablesHost_owns_arrays) {return;}
    const size_t nbytes = (size_t)(NCOOLTAB + 1) * sizeof(double);
    memcpy(CoolTablesHost.BetaH0,    CoolTables.BetaH0,    nbytes);
    memcpy(CoolTablesHost.BetaHep,   CoolTables.BetaHep,   nbytes);
    memcpy(CoolTablesHost.AlphaHp,   CoolTables.AlphaHp,   nbytes);
    memcpy(CoolTablesHost.AlphaHep,  CoolTables.AlphaHep,  nbytes);
    memcpy(CoolTablesHost.Alphad,    CoolTables.Alphad,    nbytes);
    memcpy(CoolTablesHost.AlphaHepp, CoolTables.AlphaHepp, nbytes);
    memcpy(CoolTablesHost.GammaeH0,  CoolTables.GammaeH0,  nbytes);
    memcpy(CoolTablesHost.GammaeHe0, CoolTables.GammaeHe0, nbytes);
    memcpy(CoolTablesHost.GammaeHep, CoolTables.GammaeHep, nbytes);
    memcpy(CoolTablesHost.Betaff,    CoolTables.Betaff,    nbytes);
}

#ifdef COOL_METAL_LINES_BY_SPECIES
static void cooling_tables_sync_host_species(void)
{
    if(!CoolTablesHost_owns_arrays) {
        CoolTablesHost = CoolTables;
        return;
    }
    const size_t nbytes = (size_t)NUM_LIVE_SPECIES_FOR_COOLTABLES * 41u * 176u * sizeof(float);
    if(CoolTablesHost.SpCoolTable0 && CoolTables.SpCoolTable0) {
        memcpy(CoolTablesHost.SpCoolTable0, CoolTables.SpCoolTable0, nbytes);
    }
    if(CoolTablesHost.SpCoolTable1 && CoolTables.SpCoolTable1) {
        memcpy(CoolTablesHost.SpCoolTable1, CoolTables.SpCoolTable1, nbytes);
    }
}
#endif

static void cooling_tables_free_host(void)
{
    if(CoolTablesHost_owns_arrays) {
        free(CoolTablesHost.BetaH0);
        free(CoolTablesHost.BetaHep);
        free(CoolTablesHost.AlphaHp);
        free(CoolTablesHost.AlphaHep);
        free(CoolTablesHost.Alphad);
        free(CoolTablesHost.AlphaHepp);
        free(CoolTablesHost.GammaeH0);
        free(CoolTablesHost.GammaeHe0);
        free(CoolTablesHost.GammaeHep);
        free(CoolTablesHost.Betaff);
#ifdef COOL_METAL_LINES_BY_SPECIES
        free(CoolTablesHost.SpCoolTable0);
        free(CoolTablesHost.SpCoolTable1);
#endif
    }
    CoolTablesHost_owns_arrays = 0;
    CoolTablesHost = CoolTables;
}

/* CoolTables fields are accessed directly as CoolTables.Tmin, CoolTables.gJH0, etc.
   No convenience aliases — they caused linker symbol ownership bugs on CUDA. */
#endif /* !CHIMES */

/* Hand out the tables owned by this file, as data. Everything outside this
   file reaches them this way; nothing outside declares the instances. Call it
   on the host immediately before a dispatch, so the view carries whatever the
   tables hold at that moment. */
struct PhysicsTablesView gizmo_physics_tables_view(void)
{
    struct PhysicsTablesView view = {};
#if !defined(CHIMES)
    view.cooling = &CoolTables;
#endif
#ifdef HYDRO_MULTIFLUID_DM_COOLING
    view.dm_cooling = &DMCoolTables;
#endif
    return view;
}

#ifdef HYDRO_MULTIFLUID_DM_COOLING
/* DMCoolTables OWNER's builder bodies. The __managed__ instance is defined
   earlier in this file (above the eos_functions.h include); the integral
   chain helpers used here come from sidm/dm_fluid_functions.h via
   eos_functions.h's transitive include. */

/* dm cooling table builder. Mirrors InitCoolMemory + the cooling-table
   construction loop below for the SM cooling case. Single owner TU (cooling.cc)
   for the kokkos_malloc<SharedSpace>; called once at startup from begrun.cc. */
static int dm_InitCoolMemory_impl(void)
{
    const size_t N = (size_t)(NCOOLTAB_DM + 1);
    int all_tables_obtained = 1;
    #define DMCOOLMEM(name) do { \
        const size_t _dm_bytes = N * sizeof(double); \
        DMCoolTables.name = (double *) gizmo_gpu_alloc_shared(_dm_bytes, #name); \
        if(!DMCoolTables.name) { \
            all_tables_obtained = 0; \
            char _msg[256]; \
            snprintf(_msg, sizeof(_msg), \
                     "dm cooling tables: could not allocate %s (%.1f MB)", \
                     #name, (double)_dm_bytes / (1024.0 * 1024.0)); \
            gizmo_request_controlled_stop(7717, _msg, __FILE__, __LINE__, __FUNCTION__); \
        } else { \
            /* Advise device-preferred placement before first touch so small read-mostly tables favor HBM. */ \
            gizmo_gpu_place_shared_device(DMCoolTables.name, _dm_bytes, "DMCoolTables." #name); \
        } \
    } while(0)
    DMCOOLMEM(BetaH0);
    DMCOOLMEM(AlphaHp);
    DMCOOLMEM(AlphaHpRate);
    DMCOOLMEM(GammaeH0);
    DMCOOLMEM(Betaff);
    #undef DMCOOLMEM
    return all_tables_obtained;
}

static void dm_MakeCoolingTable_impl(void)
{
    DMCoolTables.Tmin = (All.MinGasTemp > 0.0) ? log10(All.MinGasTemp) : -1.0;
    DMCoolTables.deltaT = (DMCoolTables.Tmax - DMCoolTables.Tmin) / NCOOLTAB_DM;
    /* unit-conversion bookkeeping for recombination rate normalization */
    const double gtoGeV    = 1.0 / 1.79e-24;
    const double TtoGeV    = 1.0 / 1.16e13;
    const double InGeVcm   = 1.9733e-14;
    const double GeVtoergs = 0.001602;
    for(int i = 0; i <= NCOOLTAB_DM; i++) {
        double T = pow(10.0, DMCoolTables.Tmin + DMCoolTables.deltaT * i);
        double y2 = All.ADM_ElectronMass * pow(All.ADM_FineStructure, 2.0) * pow(C_LIGHT_CGS, 2.0)
                  / (2.0 * BOLTZMANN_CGS * T);
        DMCoolTables.BetaH0[i]      = 7.4e-18 * pow(All.ADM_FineStructure/0.01, 2.0) * sqrt(ELECTRON_MASS_SM_CGS/All.ADM_ElectronMass) * sqrt(1.0e5/T) * dm_g_integral(y2);
        DMCoolTables.Betaff[i]      = 3.7e-27 * (pow(All.ADM_FineStructure/0.01, 3.0) / pow(All.ADM_ElectronMass/ELECTRON_MASS_SM_CGS, 1.5)) * sqrt(T);
        DMCoolTables.AlphaHp[i]     = (pow(All.ADM_FineStructure, 5.0) / sqrt(pow(T,3.0) * All.ADM_ElectronMass))
                                      * sqrt(pow(2.0, 11.0) * M_PI / 27.0)
                                      * (C_LIGHT_CGS * pow(InGeVcm, 2.0) / sqrt(gtoGeV * pow(TtoGeV, 3.0)))
                                      * dm_recomb_rate_integral(y2);
        DMCoolTables.AlphaHpRate[i] = (pow(All.ADM_FineStructure, 5.0) / sqrt(T * All.ADM_ElectronMass))
                                      * sqrt(pow(2.0, 11.0) * M_PI / 27.0)
                                      * (C_LIGHT_CGS * pow(InGeVcm, 2.0) * GeVtoergs / sqrt(gtoGeV * TtoGeV))
                                      * dm_recomb_cool_integral(y2);
        DMCoolTables.GammaeH0[i]    = 2.2e-7 * pow(ELECTRON_MASS_SM_CGS/All.ADM_ElectronMass, 1.5) * sqrt(1.0e5/T) * dm_f_integral(y2);
    }
}

void InitCool_dm(void) { if(dm_InitCoolMemory_impl()) { dm_MakeCoolingTable_impl(); } }
#endif /* HYDRO_MULTIFLUID_DM_COOLING */

#if defined(CHIMES)
int ChimesEqmMode, ChimesUVBMode, ChimesInitIonState, N_chimes_full_output_freq, Chimes_incl_full_output = 1;
double chimes_rad_field_norm_factor, shielding_length_factor, cr_rate;
char ChimesDataPath[DEFAULT_PATH_BUFFERSIZE_TOUSE], ChimesEqAbundanceTable[DEFAULT_PATH_BUFFERSIZE_TOUSE], ChimesPhotoIonTable[DEFAULT_PATH_BUFFERSIZE_TOUSE];
struct gasVariables *ChimesGasVars;
struct globalVariables ChimesGlobalVars;
#ifdef CHIMES_METAL_DEPLETION
struct Chimes_depletion_data_structure *ChimesDepletionData;
#endif
#endif



/* All is redirected to a shared UVM allocation via gpu_all_mirror.h (included above). */

/* forward declarations for functions used before their definitions.
   KOKKOS_FUNCTION marks them __device__ __host__ so nvcc recognizes them as device-callable
   when they appear in call expressions within other KOKKOS_FUNCTION bodies in this TU.
   nvcc may issue advisory warning #20040 (consistent redeclaration) but this is harmless. */
/* CHIMES and Grackle solve the cooling in host-only external libraries. Their builds cool on the host loop alone, and the
   entry points that reach the library are compiled for the host only; every other build keeps them device-callable. SGChem
   joins them until its tables have a device copy and a device build has run it (cooling/sgchem/sgchem_gas.h). */
#if defined(CHIMES) || defined(COOL_GRACKLE) || defined(SGCHEM_ACTS_ON_GAS)
#define COOLING_SOLVE_IN_HOST_LIBRARY
#define COOLING_SOLVE_FUNCTION
#define COOLING_SOLVE_INLINE_FUNCTION inline
#define COOLING_DOCOOLING_FUNCTION
#else
#define COOLING_SOLVE_FUNCTION KOKKOS_FUNCTION
#define COOLING_SOLVE_INLINE_FUNCTION KOKKOS_FORCEINLINE_FUNCTION
#if defined(KOKKOS_ENABLE_HIP)
#define COOLING_DOCOOLING_FUNCTION KOKKOS_FORCEINLINE_FUNCTION
#else
#define COOLING_DOCOOLING_FUNCTION KOKKOS_FUNCTION
#endif
#endif
#if defined(KOKKOS_ENABLE_CUDA)
#define COOLING_NOINLINE_FUNCTION __noinline__ KOKKOS_FUNCTION
#else
#define COOLING_NOINLINE_FUNCTION KOKKOS_FUNCTION
#endif
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
#define COOLING_MOLEC_NOINLINE_FUNCTION __noinline__ KOKKOS_FUNCTION
#else
#define COOLING_MOLEC_NOINLINE_FUNCTION KOKKOS_FUNCTION
#endif
struct CoolingShockDebit {
    double energy = 0.;
    double heating_rate_before_debit = 0.;
};
/* Everything the cooling solve and the updates after it take from the preparation in do_the_cooling_for_particle. That
   preparation writes to the cell in ways that cannot be repeated (the recombination rescale, the first H2 half-step, the IR
   and hydro heating folded into DtInternalEnergy), so a solve resumed from this record continues after it, never before. */
struct CoolingReentry {
    double uold;
    double dtime;
#ifdef OUTPUT_ENERGY_STEP_TRACE
    double estep_u_in;
    double estep_du_hydro;
#endif
    CoolingShockDebit shock_debit;
#if !defined(COOLING_OPERATOR_SPLIT) && defined(TRANSPORT_SUBCYCLE_COOLING)
    double saved_dtu_subcycle;
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    double original_thermal_rate;
#ifdef RT_INFRARED
    double original_ir_heat;
#endif
#endif
    int i;
};
/* A device solve that has spent more than eval_budget temperature and abundance iterations stops before it commits anything and queues its
   record here, to be finished on the host (cooling_resume_abandoned). A solve that finds the queue full finishes where it is. */
struct CoolingAbandonQueue {
    struct CoolingReentry *records = nullptr;
    int *count = nullptr;
    int capacity = 0;
    int eval_budget = INT_MAX;
    int record_eval_bkt = 0;
#ifdef OTH_P0_SCOREBOARD
    int *eval_histogram = nullptr;
    const int *eligible_count = nullptr;
#endif
};
/* Device-resident pass-1->pass-2 compact stiff queue: fast-bucket/unhinted cells that
   exceed eval_budget in pass 1 bail before committing and finish in pass 2 on device
   with zero host sync, while already-known stiff cells keep full LPT overlap in pass 1. */
struct CoolingStiffQueue {
    struct CoolingReentry *records = nullptr;
    int *jslots = nullptr;
    int *count = nullptr;
    int capacity = 0;
    int eval_budget = 64;
    int known_stiff_min_bucket = 7;
};
KOKKOS_INLINE_FUNCTION
static unsigned char cooling_evals_to_bucket(int evals)
{
    if(evals <= 8)   {return 0;}
    if(evals <= 14)  {return 1;}
    if(evals <= 20)  {return 2;}
    if(evals <= 28)  {return 3;}
    if(evals <= 36)  {return 4;}
    if(evals <= 48)  {return 5;}
    if(evals <= 64)  {return 6;}
    if(evals <= 84)  {return 7;}
    if(evals <= 108) {return 8;}
    if(evals <= 136) {return 9;}
    if(evals <= 172) {return 10;}
    if(evals <= 216) {return 11;}
    if(evals <= 268) {return 12;}
    if(evals <= 320) {return 13;}
    return 14;
}
static constexpr double COOLING_SOLVE_ABANDONED = -1.0; /* DoCooling's return when it stops at its budget; energies are >= 0 */
struct CoolingFinalState {
    double temperature = 0.;
    double ne = 0.;
    double nHI = 0.;
    double nHII = 0.;
    double nHeI = 0.;
    double nHeII = 0.;
    double nHeIII = 0.;
    double lgm = -1.;
    double uold_pre = 0.;
#ifdef OUTPUT_ENERGY_STEP_TRACE
    double estep_u_in_pre = 0.;
#endif
    int has_uold_pre = 0;
    int valid = 0;
};
#if defined(COOL_MOLECFRAC_NONEQM) && !defined(GALSF_ISMDUSTCHEM_MODEL) && !defined(COOLING_SOLVE_IN_HOST_LIBRARY) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#define COOLING_SPLIT_MOLEC_SUPPORTED 1
#else
#define COOLING_SPLIT_MOLEC_SUPPORTED 0
#endif
#if defined(CHIMES) && !defined(COOLING_OPERATOR_SPLIT) && defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
static double chimes_heating_rate_conversion(double density_cgs)
{
    return density_cgs * (HYDROGEN_MASSFRAC / PROTONMASS_CGS);
}
#endif
template <bool SplitMolec = false>
static COOLING_SOLVE_INLINE_FUNCTION int do_the_cooling_for_particle_inline(int i, struct particle_data *pp, struct gas_cell_data *cell, struct CoolingAbandonQueue abandon = CoolingAbandonQueue(), struct CoolingFinalState *split_final_state_out = nullptr, int jslot = -1, struct CoolingStiffQueue stiff = CoolingStiffQueue());
COOLING_SOLVE_FUNCTION int do_the_cooling_for_particle(int i, struct particle_data *pp, struct gas_cell_data *cell, struct CoolingAbandonQueue abandon = CoolingAbandonQueue());
template <bool SplitMolec = false>
static COOLING_SOLVE_INLINE_FUNCTION int cooling_particle_solve(struct CoolingReentry &entry, struct particle_data *pp, struct gas_cell_data *cell, struct CoolingAbandonQueue abandon, struct CoolingFinalState *split_final_state_out = nullptr, int jslot = -1, struct CoolingStiffQueue stiff = CoolingStiffQueue());
static COOLING_DOCOOLING_FUNCTION double DoCooling_inline(double u_old, double rho, double dt, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell, CoolingShockDebit &shock_debit, struct CoolingFinalState *final_state_out = nullptr, int eval_budget = INT_MAX, int *evals_out = nullptr);
KOKKOS_FUNCTION double DoInstabilityCooling(double m_old, double u, double rho, double dt, double fac, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
KOKKOS_FUNCTION double CoolingRateFromU(double u, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
KOKKOS_FUNCTION double CoolingRate(double logT, double rho, double n_elec_guess, double *n_elec_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
COOLING_MOLEC_NOINLINE_FUNCTION static void update_explicit_molecular_fraction_impl(int i, double dtime_cgs, struct particle_data *pp, struct gas_cell_data *cell, const struct CoolingFinalState *final_state_opt);
/* Functions moved to cooling_functions.h for cross-TU GPU callability:
   find_abundances_and_rates, convert_u_to_temp, convert_temp_to_u,
   return_local_gammamultiplier, return_uvb_shieldfac, ThermalProperties.
   Include with NON-INLINE KOKKOS_INLINE_FUNCTION to produce externally-visible
   host symbols that non-GPU TUs (eos.cc, density.cc, etc.) can link against.
   On CUDA, __host__ __device__ (without inline) still allows the GPU kernel
   in this TU to call these functions. The compiler can still inline them
   within this TU even without the inline keyword. */
#undef KOKKOS_INLINE_FUNCTION
#ifdef GIZMO_GPU_COMPILER
#define KOKKOS_INLINE_FUNCTION __host__ __device__
#else
#define KOKKOS_INLINE_FUNCTION
#endif
KOKKOS_FUNCTION double return_electron_fraction_from_heavy_ions_cached(int target, double temperature, double density_cgs, double n_elec_HHe, struct particle_data *pp, struct gas_cell_data *cell, double zeta_cr_opt);
#define COOLING_ALLOW_HIP_INLINE_CONVERT_U
#include "cooling_functions.h"
#undef COOLING_ALLOW_HIP_INLINE_CONVERT_U

#if !defined(CHIMES)
/* Host-facing entry points, and the ones this file's own kernels use.
   The bodies live in cooling_functions.h and take the tables as data; this
   file owns the tables, so it is the one place allowed to name them. Every
   caller elsewhere -- on the host through these symbols, on the device by
   passing its own view -- goes through that single set of bodies. */
KOKKOS_INLINE_FUNCTION
struct PhysicsTablesView cooling_owner_tables_view(void)
{
    struct PhysicsTablesView view = {};
    view.cooling = &cooling_tables_active();
#ifdef HYDRO_MULTIFLUID_DM_COOLING
    view.dm_cooling = &DMCoolTables;
#endif
    return view;
}

KOKKOS_INLINE_FUNCTION
double return_local_gammamultiplier(int target, struct gas_cell_data *cell)
{
    struct PhysicsTablesView tables_view = cooling_owner_tables_view();
    return return_local_gammamultiplier_impl(target, cell, &tables_view);
}

KOKKOS_INLINE_FUNCTION
double find_abundances_and_rates(double logT, double rho, int target, double shieldfac, int return_cooling_mode, double *ne_guess, double *nH0_guess, double *nHp_guess, double *nHe0_guess, double *nHep_guess, double *nHepp_guess, double *mu_guess, double *LambdaExc_return, double *LambdaIon_return, double *LambdaRec_return, double *LambdaFF_return, struct particle_data *pp, struct gas_cell_data *cell)
{
    struct PhysicsTablesView tables_view = cooling_owner_tables_view();
    return find_abundances_and_rates_impl(logT, rho, target, shieldfac, return_cooling_mode, ne_guess, nH0_guess, nHp_guess, nHe0_guess, nHep_guess, nHepp_guess, mu_guess, LambdaExc_return, LambdaIon_return, LambdaRec_return, LambdaFF_return, pp, cell, &tables_view);
}

#if defined(EOS_SUBSTELLAR_ISM)
KOKKOS_INLINE_FUNCTION
double convert_temp_to_u(double temp, double rho, int target, double *cv, double *ne, double *nH0, double *nHp, double *nHe0, double *nHep, double *nHepp, double *mu, struct particle_data *pp, struct gas_cell_data *cell)
{
    struct PhysicsTablesView tables_view = cooling_owner_tables_view();
    return convert_temp_to_u_impl(temp, rho, target, cv, ne, nH0, nHp, nHe0, nHep, nHepp, mu, pp, cell, &tables_view);
}

KOKKOS_INLINE_FUNCTION
double convert_u_to_temp(double u, double rho, int target, double *ne, double *nH0, double *nHp, double *nHe0, double *nHep, double *nHepp, double *mu, struct particle_data *pp, struct gas_cell_data *cell)
{
    struct PhysicsTablesView tables_view = cooling_owner_tables_view();
    return convert_u_to_temp_impl(u, rho, target, ne, nH0, nHp, nHe0, nHep, nHepp, mu, pp, cell, &tables_view);
}
#else
KOKKOS_INLINE_FUNCTION
double convert_u_to_temp(double u, double rho, int target, double *ne_guess, double *nH0_guess, double *nHp_guess, double *nHe0_guess, double *nHep_guess, double *nHepp_guess, double *mu_guess, struct particle_data *pp, struct gas_cell_data *cell)
{
    struct PhysicsTablesView tables_view = cooling_owner_tables_view();
    return convert_u_to_temp_impl(u, rho, target, ne_guess, nH0_guess, nHp_guess, nHe0_guess, nHep_guess, nHepp_guess, mu_guess, pp, cell, &tables_view);
}
#endif /* EOS_SUBSTELLAR_ISM */

#endif /* !CHIMES */
#ifdef TWO_TEMPERATURE_PLASMA
#include "two_temperature_functions.h"
#endif
KOKKOS_FUNCTION double return_electron_fraction_from_heavy_ions(int target, double temperature, double density_cgs, double n_elec_HHe, struct particle_data *pp, struct gas_cell_data *cell);
/* get_equilibrium_dust_temperature_estimate: body in radiation/rt_functions.h */
KOKKOS_FUNCTION double gas_dust_heating_coeff(int i, double T, double Tdust, struct particle_data *pp, struct gas_cell_data *cell);
KOKKOS_FUNCTION MyFloat get_FUV_G0(int target, MyFloat shieldfac, int mode, struct particle_data *pp, struct gas_cell_data *cell);
KOKKOS_FUNCTION double evaluate_Compton_heating_cooling_rate(int target, double T, double nHcgs, double n_elec, double shielding_factor_for_exgalbg, struct gas_cell_data *cell);
KOKKOS_FUNCTION double get_background_radiation_temperature_for_emission_corrections(int target, struct gas_cell_data *cell);
KOKKOS_FUNCTION void update_explicit_molecular_fraction(int i, double dtime_cgs, struct particle_data *pp, struct gas_cell_data *cell);
KOKKOS_FUNCTION double molecfrac_rootfind_function(double fH2, double x00, double x01, double x_b_0, double x_c, double y_a, double G_LW_dt_unshielded);
KOKKOS_FUNCTION double GetLambdaSpecies(long kspecies, long NCOOLTAB_LOCAL, long ki, long kip, long kj, double dki, double dkj, double tmin, double tdiff);
double chimes_convert_u_to_temp(double u, double rho, int target, struct particle_data *pp, struct gas_cell_data *cell);

#if defined(GALSF_ISMDUSTCHEM_MODEL)
static inline void finish_cooling_host_deferred_dust_updates(int i, double dtime, struct particle_data *pp, struct gas_cell_data *cell)
{
    update_dust_processes(i, dtime*UNIT_TIME_IN_MYR*0.001, pp, cell);
#ifdef COOL_MOLECFRAC_NONEQM
    update_explicit_molecular_fraction(i, 0.5*dtime*UNIT_TIME_IN_CGS, pp, cell); // if we're doing the H2 explicitly with this particular model, we update it in two half-steps before and after the main cooling step
#endif

#if defined(GALSF_FB_FIRE_RT_HIIHEATING) /* count off time which has passed since ionization 'clock' */
    if(cell[i].DelayTimeHII > 0) {
        cell[i].DelayTimeHII -= dtime;
#if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION))
        if(cell[i].DelayTimeHII <= 0) {cell[i].DelayTimeHII = -DMAX(fabs(cell[i].DelayTimeHII),fabs(dtime));} // in new versions, allow this to run over to a negative number as a flag to reset the value at the beginning of the -next- timestep
#endif
    }
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
    if(cell[i].DelayTimeHII < 0) {cell[i].DelayTimeHII = 0;} // older versions simply dont allow negative values here
#endif
#endif
}
#endif

#ifndef GPU_COOLING_IN_PLACE_BATCH_CELLS
#define GPU_COOLING_IN_PLACE_BATCH_CELLS 2097152   /* Wave 0 MI250X stiff-cell batching: up to 2M in-place active cells per cooling launch; machine blocks or Config.sh may override */
#endif
#if GPU_COOLING_IN_PLACE_BATCH_CELLS <= 0
#error "GPU_COOLING_IN_PLACE_BATCH_CELLS must be a positive number of cells"
#endif

static constexpr int COOL_IDX_RETAIN_CAP = 2 * 1024 * 1024; /* 8 MiB per index buffer */
static std::vector<int> g_cool_host_indices;

static CoolingRankTotals cool_rank_totals = {};
static double cool_step_start = 0.;

extern "C" void cooling_set_step_start(double step_start)
{
    cool_step_start = step_start;
}

static long long cool_ab_elig_cum = 0, cool_ab_queued_cum = 0, cool_ab_ovf_cum = 0;
static long long cool_cr_ab_queued_cum = 0, cool_cr_ab_ovf_cum = 0;
static double cool_cr_replay_s_cum = 0.0;

extern "C" void cooling_get_abandon_totals(long long *elig, long long *queued, long long *ovf)
{
    if(elig) {*elig = cool_ab_elig_cum;}
    if(queued) {*queued = cool_ab_queued_cum;}
    if(ovf) {*ovf = cool_ab_ovf_cum;}
}

extern "C" void cooling_get_cr_replay_totals(long long *queued, long long *ovf, double *replay_s)
{
    if(queued) {*queued = cool_cr_ab_queued_cum;}
    if(ovf) {*ovf = cool_cr_ab_ovf_cum;}
    if(replay_s) {*replay_s = cool_cr_replay_s_cum;}
}

extern "C" void cooling_get_rank_totals(CoolingRankTotals *totals)
{
    *totals = cool_rank_totals;
}

struct CoolingSplitTimer {
    bool rank_zero = ThisTask == 0;
    const double enter = my_second();
    double phase_start = enter;
    enum Phase {List, Gpu, Host} phase = List;
    inline static double list_s = 0.;
    inline static unsigned long long calls = 0, gpu_calls = 0, host_calls = 0;

    void advance(Phase next)
    {
        const double now = my_second();
        const double elapsed = timediff(phase_start, now);
        if(phase == Gpu) {cool_rank_totals.cool_gpu_s_cum += elapsed;}
        else if(phase == Host) {cool_rank_totals.cool_host_s_cum += elapsed;}
        else {list_s += elapsed;}
        phase_start = now;
        phase = next;
    }

    ~CoolingSplitTimer()
    {
        if(g_cool_host_indices.capacity() > COOL_IDX_RETAIN_CAP) {std::vector<int>().swap(g_cool_host_indices);}
        advance(phase);
        cool_rank_totals.cool_total_s_cum += timediff(enter, phase_start);
        cool_rank_totals.pre_cool_s_cum += timediff(cool_step_start, enter);
        if(rank_zero && ++calls % 100 == 0) {
            /* The collective stop poll is in run.cc, after this routine returns. */
            printf("..cool_split (rank0, calls=%llu) list_filter_s=%.6f gpu_launch_wait_s=%.6f "
                   "host_solve_s=%.6f stop_poll_s=NA n_gpu_calls=%llu n_host_calls=%llu\n",
                   calls, list_s, cool_rank_totals.cool_gpu_s_cum, cool_rank_totals.cool_host_s_cum, gpu_calls, host_calls);
        }
    }
};

/* this is the 'parent' loop to do the cell cooling+chemistry. this is now openmp-parallelized, since the semi-implicit iteration can be a non-negligible cost.
   From the device-offload count up, the active cells go to the device in batches: where the device reads the particle storage in
   place, the kernels work on P and CellP directly through a list of the active cells (kernel slot -> cell; the per-slot timestep
   array is indexed by slot); otherwise each batch is gathered into compact copies indexed 0..batch-1 and scattered back. Below that
   count the host cools the cells in place. */
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
// False means the spectral integration was deferred before any cell writes.
static COOLING_SOLVE_INLINE_FUNCTION bool cooling_apply_cr_losses(int i, struct particle_data *pp, struct gas_cell_data *cell, int max_cr_substeps = 0)
{
#ifdef HYDRO_MULTIFLUID_DM
    if(pp[i].FluidType == FLUID_DM) {return true;}
#endif
    double dtime = get_particle_timestep_in_physical(i, pp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
    dtime *= All.Transport_Subcycle_dt_fraction;
#endif
    if(dtime > 0 && cell[i].Mass > 0 && pp[i].Type == 0) {
        const double nHcgs = cell[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS;
#ifdef CRFLUID_EVOLVE_SPECTRUM
        return CR_cooling_and_losses_multibin(i, cell[i].Ne, nHcgs, dtime * UNIT_TIME_IN_CGS,
                                             0, pp, cell, max_cr_substeps);
#else
        CR_cooling_and_losses(i, cell[i].Ne, nHcgs, dtime * UNIT_TIME_IN_CGS, pp, cell);
#endif
    }
    (void)max_cr_substeps;
    return true;
}
#endif

#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
#if defined(GALSF_ISMDUSTCHEM_MODEL)
static double *g_cool_dtime_buf = NULL;
static int     g_cool_dtime_cap = 0;
#endif
static int    *g_cool_map_buf   = NULL;
static int     g_cool_map_cap   = 0;
static int    *g_cool_idx_pin   = NULL;
static int     g_cool_idx_pin_cap = 0;
using CoolDevIndices = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using CoolHostIndices = Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using CoolPinnedIndices = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

static int cooling_idx_capacity(int want)
{
    if(want > COOL_IDX_RETAIN_CAP) {return want;}
    int cap = 1;
    while(cap < want) {cap *= 2;}
    return cap;
}

static bool cooling_reserve_device_indices(int *&ptr, int &capacity, int want, const char *label)
{
    if(capacity >= want) {return true;}
    int cap = cooling_idx_capacity(want);
    int *next = (int *)gizmo_gpu_alloc_device((size_t)cap * sizeof(int), label);
    if(!next && cap != want) {
        cap = want;
        next = (int *)gizmo_gpu_alloc_device((size_t)cap * sizeof(int), label);
    }
    if(!next) {return false;}
    /* Each cooling index user has finished its queue before returning. */
    gizmo_gpu_free_device_unfenced(ptr);
    ptr = next;
    capacity = cap;
    return true;
}

static void cooling_upload_indices(const Kokkos::DefaultExecutionSpace &exec, int *dst, const int *src, int n)
{
    if(n <= COOL_IDX_RETAIN_CAP && n > g_cool_idx_pin_cap) {
        const int cap = cooling_idx_capacity(n);
        int *next = (int *)gizmo_gpu_alloc_pinned_host((size_t)cap * sizeof(int), "cool_idx_pin");
        if(next) {
            gizmo_gpu_free_pinned_host(g_cool_idx_pin);
            g_cool_idx_pin = next;
            g_cool_idx_pin_cap = cap;
        }
    }
    const CoolDevIndices d_idx(dst, (size_t)n);
    if(n <= g_cool_idx_pin_cap) {
        memcpy(g_cool_idx_pin, src, (size_t)n * sizeof(int));
        Kokkos::deep_copy(exec, d_idx, CoolPinnedIndices(g_cool_idx_pin, (size_t)n));
    } else {
        Kokkos::deep_copy(exec, d_idx, CoolHostIndices(src, (size_t)n));
    }
}

static void cooling_drain_index_queue(const Kokkos::DefaultExecutionSpace &exec)
{
    try {exec.fence("cool_index_recovery");}
    catch(...) {
        gizmo_fatal_hard_exit_reviewed(90009003, "cooling index transfer recovery fence failed",
                                     __FILE__, __LINE__, __FUNCTION__);
    }
}
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES) && !defined(KOKKOS_ENABLE_HIP)
static int    *g_cr_bucket_map  = NULL;
static int     g_cr_bucket_cap  = 0;
static int    *g_cr_bucket_cnt  = NULL;
#endif
static int *g_cool_bkt_map = nullptr;
static int g_cool_bkt_cap = 0;
static constexpr int COOL_BKT_COUNT = 16;
static int *g_cool_bkt_hist = NULL; /* persistent 16*256 int histogram for thermal warp bucketing (16 KiB) */

#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES) && !defined(KOKKOS_ENABLE_HIP)
static bool cooling_prepare_cr_buckets(const Kokkos::DefaultExecutionSpace &ex, int count,
                                       struct particle_data *kp, struct gas_cell_data *kc,
                                       const int *kmap,
                                       const int **maps, int *counts)
{
    for(int b = 0; b < 4; b++) {maps[b] = nullptr; counts[b] = 0;}
    if(count < 256) {return false;}
    if(g_cr_bucket_cap < count) {
        if(g_cr_bucket_map) {gizmo_gpu_free_device(g_cr_bucket_map);}
        g_cr_bucket_map = (int *)gizmo_gpu_alloc_device((size_t)count * 4 * sizeof(int), "cr_bucket_map");
        g_cr_bucket_cap = g_cr_bucket_map ? count : 0;
    }
    if(!g_cr_bucket_cnt) {g_cr_bucket_cnt = (int *)gizmo_gpu_alloc_device(4 * sizeof(int), "cr_bucket_cnt");}
    if(!g_cr_bucket_map || !g_cr_bucket_cnt) {return false;}
    try {
        Kokkos::deep_copy(ex, Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cr_bucket_cnt, 4), 0);
        int *bucket_map = g_cr_bucket_map, *bucket_cnt = g_cr_bucket_cnt;
        Kokkos::parallel_for("cr_classify", Kokkos::RangePolicy<>(ex, 0, count), KOKKOS_LAMBDA(int slot) {
            const int j = kmap ? kmap[slot] : slot;
            if(kp[j].Type != 0 || kp[j].Mass <= 0) {return;}
#ifdef HYDRO_MULTIFLUID_DM
            if(kp[j].FluidType == FLUID_DM) {return;}
#endif
            const double dtime = get_particle_timestep_in_physical(j, kp)
#ifdef TRANSPORT_SUBCYCLE_COOLING
                * All.Transport_Subcycle_dt_fraction
#endif
                ;
            if(!(dtime > 0.) || !(kc[j].Mass > 0.)) {return;}
            const int b = CR_cooling_work_bucket(j, kc[j].Ne,
                kc[j].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS,
                dtime * UNIT_TIME_IN_CGS, kc);
            if(b >= 0) {bucket_map[(size_t)b * (size_t)count + (size_t)Kokkos::atomic_fetch_add(bucket_cnt + b, 1)] = j;}
        });
        Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_counts(counts, 4);
        Kokkos::deep_copy(ex, h_counts,
            Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_cr_bucket_cnt, 4));
        ex.fence("cr_classify_counts");
        for(int b = 0; b < 4; b++) {maps[b] = g_cr_bucket_map + (size_t)b * (size_t)count;}
        return true;
    } catch(const std::exception &) {return false;}
}
#endif

#if COOLING_SPLIT_MOLEC_SUPPORTED
static struct CoolingFinalState *g_cool_final_states = nullptr;
static int g_cool_final_states_cap = 0;

static struct CoolingFinalState *cooling_reserve_final_states(int needed)
{
    if(needed <= 0) {return g_cool_final_states;}
    if(needed <= g_cool_final_states_cap && g_cool_final_states) {return g_cool_final_states;}
    const int cap = cooling_idx_capacity(needed);
    auto *buf = static_cast<struct CoolingFinalState *>(
        gizmo_gpu_alloc_device((size_t)cap * sizeof(struct CoolingFinalState), "cool_final_states"));
    if(!buf) {return nullptr;}
    if(g_cool_final_states) {gizmo_gpu_free_device_unfenced(g_cool_final_states);}
    g_cool_final_states = buf;
    g_cool_final_states_cap = cap;
    return g_cool_final_states;
}
#endif

static void cooling_trim_oversized_idx_buffers(void)
{
    if(g_cool_map_cap > COOL_IDX_RETAIN_CAP) {
        gizmo_gpu_free_device_unfenced(g_cool_map_buf);
        g_cool_map_buf = NULL; g_cool_map_cap = 0;
    }
    if(g_cool_bkt_cap > COOL_IDX_RETAIN_CAP) {
        gizmo_gpu_free_device_unfenced(g_cool_bkt_map);
        g_cool_bkt_map = nullptr; g_cool_bkt_cap = 0;
    }
#if COOLING_SPLIT_MOLEC_SUPPORTED
    if(g_cool_final_states_cap > COOL_IDX_RETAIN_CAP) {
        gizmo_gpu_free_device_unfenced(g_cool_final_states);
        g_cool_final_states = nullptr; g_cool_final_states_cap = 0;
    }
#endif
}

KOKKOS_INLINE_FUNCTION
static int cooling_bucket_key(int p_idx, const gas_cell_data *kc_b,
                              double u_scale, double nh_scale)
{
    /* Shared 16-bucket LPT key space (0 = stiffest/cold+dense first, 15 = cheapest/hot+diffuse last):
     * hinted cells use persistent CellP[].CoolingEvalBucket (15 - hb), while unhinted (0xFF) cells
     * fall back to 4 u_cgs x 4 n_H bands. Scheduling-only hint; zero physics effect. */
    const unsigned char hb = kc_b[p_idx].CoolingEvalBucket;
    if(hb < (unsigned char)COOL_BKT_COUNT) {return (COOL_BKT_COUNT - 1) - (int)hb;} /* LPT: stiffest first */
    const double u_cgs = (double) kc_b[p_idx].InternalEnergy * u_scale;
    const int ub = (u_cgs < 2.0e10) ? 0 : ((u_cgs < 2.0e11) ? 1 : ((u_cgs < 2.0e12) ? 2 : 3));
    const double nh = (double) kc_b[p_idx].Density * nh_scale;
    const int nb = (nh >= 1000.0) ? 0 : ((nh >= 10.0) ? 1 : ((nh >= 0.1) ? 2 : 3));
    return ub * 4 + nb; /* cold+dense first (0), hot+diffuse last (15) */
}

/* History-guided 16-bucket LPT (stiffest-first) thermal bucketing on the caller's queue.
 * The native route supplies a device-side eligible count so sorting and the split solve need no host poll. */
static const int *cooling_bucket_active(const Kokkos::DefaultExecutionSpace &exec,
                                        const int *src_map, int capacity, const int *device_count,
                                        const gas_cell_data *kc_b)
{
    constexpr int min_rows = 2048;
    if(capacity < min_rows || gizmo_gpu_default_space_is_host()
       || !gizmo_particle_storage_device_reads_in_place()) {return src_map;}
    if(g_cool_bkt_cap < capacity
       && !gizmo_device_has_room((size_t)cooling_idx_capacity(capacity) * sizeof(int), 0.5)) {return src_map;}
    if(!cooling_reserve_device_indices(g_cool_bkt_map, g_cool_bkt_cap, capacity, "cool_bkt_map")) {return src_map;}
    constexpr int max_chunks = 256;
    if(!g_cool_bkt_hist) {
        g_cool_bkt_hist = (int *)gizmo_gpu_alloc_device((size_t)COOL_BKT_COUNT * max_chunks * sizeof(int), "cool_bkt_hist");
    }
    if(!g_cool_bkt_hist) {return src_map;}
    constexpr int kTeamSize = 256;
    const int n_chunks = std::min(max_chunks, 1 + (capacity - 1) / 4096);
    const int chunk_sz = 1 + (capacity - 1) / n_chunks;
    int *dst_map = g_cool_bkt_map;
    int *hist = g_cool_bkt_hist;
    const double u_scale = UNIT_SPECEGY_IN_CGS;
    const double nh_scale = All.cf_a3inv * UNIT_DENSITY_IN_NHCGS;
    using CoolTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
    using CoolTeamMem = CoolTeamPolicy::member_type;
    try {
        /* Pass 1: count per-chunk stiffness buckets in team shared memory (direct LDS atomics, zero local array spill). */
        Kokkos::parallel_for("cool_bkt_count",
            CoolTeamPolicy(exec, n_chunks, kTeamSize).set_scratch_size(0, Kokkos::PerTeam(COOL_BKT_COUNT * sizeof(int))),
            KOKKOS_LAMBDA(const CoolTeamMem &team) {
                if(device_count && *device_count < min_rows) {return;}
                int *s_cnt = (int *) team.team_shmem().get_shmem(COOL_BKT_COUNT * sizeof(int));
                const int t = team.team_rank();
                const int tsz = team.team_size();
                for(int b = t; b < COOL_BKT_COUNT; b += tsz) {s_cnt[b] = 0;}
                team.team_barrier();
                const int c = team.league_rank();
                const int lo = c * chunk_sz;
                const int hi_raw = lo + chunk_sz;
                const int live = device_count ? *device_count : capacity;
                const int hi = (hi_raw < live) ? hi_raw : live;
                for(int idx = lo + t; idx < hi; idx += tsz) {
                    const int p_idx = src_map[idx];
                    const int b = cooling_bucket_key(p_idx, kc_b, u_scale, nh_scale);
                    Kokkos::atomic_add(&s_cnt[b], 1);
                }
                team.team_barrier();
                for(int b = t; b < COOL_BKT_COUNT; b += tsz) {hist[b * n_chunks + c] = s_cnt[b];}
            });
        /* Pass 2: parallel per-bucket exclusive prefix sum over 16 * n_chunks <= 4096 entries. */
        Kokkos::parallel_for("cool_bkt_prefix",
            CoolTeamPolicy(exec, 1, 64).set_scratch_size(0, Kokkos::PerTeam(COOL_BKT_COUNT * sizeof(int))),
            KOKKOS_LAMBDA(const CoolTeamMem &team) {
                if(device_count && *device_count < min_rows) {return;}
                int *s_tot = (int *) team.team_shmem().get_shmem(COOL_BKT_COUNT * sizeof(int));
                const int t = team.team_rank();
                const int tsz = team.team_size();
                for(int b = t; b < COOL_BKT_COUNT; b += tsz) {
                    int sum = 0;
                    for(int c = 0; c < n_chunks; c++) {sum += hist[b * n_chunks + c];}
                    s_tot[b] = sum;
                }
                team.team_barrier();
                if(t == 0) {
                    int run = 0;
                    for(int b = 0; b < COOL_BKT_COUNT; b++) {
                        const int v = s_tot[b];
                        s_tot[b] = run;
                        run += v;
                    }
                }
                team.team_barrier();
                for(int b = t; b < COOL_BKT_COUNT; b += tsz) {
                    int run = s_tot[b];
                    for(int c = 0; c < n_chunks; c++) {
                        const int v = hist[b * n_chunks + c];
                        hist[b * n_chunks + c] = run;
                        run += v;
                    }
                }
            });
        /* Pass 3: order-preserving chunked scatter into g_cool_bkt_map. */
        const size_t sc_bytes = (size_t)(COOL_BKT_COUNT + kTeamSize + kTeamSize) * sizeof(int);
        Kokkos::parallel_for("cool_bkt_scatter",
            CoolTeamPolicy(exec, n_chunks, kTeamSize).set_scratch_size(0, Kokkos::PerTeam(sc_bytes)),
            KOKKOS_LAMBDA(const CoolTeamMem &team) {
                if(device_count && *device_count < min_rows) {
                    const int lo = team.league_rank() * chunk_sz;
                    const int hi = (lo + chunk_sz < *device_count) ? lo + chunk_sz : *device_count;
                    for(int k = lo + team.team_rank(); k < hi; k += team.team_size()) {dst_map[k] = src_map[k];}
                    return;
                }
                int *s_mem = (int *) team.team_shmem().get_shmem(sc_bytes);
                int *s_base = s_mem;
                int *s_bkt  = s_mem + COOL_BKT_COUNT;
                int *s_pos  = s_mem + COOL_BKT_COUNT + kTeamSize;
                const int c = team.league_rank();
                const int t = team.team_rank();
                const int tsz = team.team_size();
                for(int b = t; b < COOL_BKT_COUNT; b += tsz) {s_base[b] = hist[b * n_chunks + c];}
                team.team_barrier();
                const int lo = c * chunk_sz;
                const int hi_raw = lo + chunk_sz;
                const int live = device_count ? *device_count : capacity;
                const int hi = (hi_raw < live) ? hi_raw : live;
                for(int base = lo; base < hi; base += tsz) {
                    const int idx = base + t;
                    int p_idx = -1, b = -1;
                    if(idx < hi) {
                        p_idx = src_map[idx];
                        b = cooling_bucket_key(p_idx, kc_b, u_scale, nh_scale);
                    }
                    s_bkt[t] = b;
                    team.team_barrier();
                    const int tile_n = ((hi - base) < tsz) ? (hi - base) : tsz;
                    for(int bk = t; bk < COOL_BKT_COUNT; bk += tsz) {
                        int cur = s_base[bk];
                        for(int j = 0; j < tile_n; j++) {
                            if(s_bkt[j] == bk) {s_pos[j] = cur++;}
                        }
                        s_base[bk] = cur;
                    }
                    team.team_barrier();
                    if(idx < hi) {dst_map[s_pos[t]] = p_idx;}
                    team.team_barrier();
                }
            });
        if(!gizmo_gpu_check_last_error("cool_bkt_scatter", capacity, 0)) {return dst_map;}
    } catch(const std::exception &) {
        cooling_drain_index_queue(exec);
    }
    return src_map;
}

/* Compact cooling staging eligibility: covers standard FIRE/MHD/RT/cooling configs
 * (including EOS_SUBSTELLAR_ISM, COOL_LOW_TEMPERATURES, COOL_METAL_LINES_BY_SPECIES,
 * COOL_MOLECFRAC_NONEQM, SIMPLE_STEADYSTATE_CHEMISTRY, RT_INFRARED, RT_CHEM_PHOTOION,
 * RADTRANSFER/RT_COMOVING, GALSF). Exotic modules fall back cleanly to ParticleStagingBatch. */
#if defined(COOLING) \
    && !defined(COOL_GRACKLE) \
    && !defined(CHIMES) \
    && !defined(GALSF_ISMDUSTCHEM_MODEL) \
    && !defined(ELASTIC_STATE_DEPENDENT_STRENGTH) \
    && !defined(EOS_ELASTIC) \
    && !defined(EOS_TILLOTSON) \
    && !defined(EOS_ANEOS) \
    && !defined(EOS_HELMHOLTZ) \
    && !defined(EOS_TABULATED) \
    && !defined(EOS_DAMAGE_POROSITY) \
    && !defined(EOS_ELASTIC_MELT) \
    && !defined(EOS_TRUELOVE_PRESSURE) \
    && !defined(TRUELOVE_CRITERION_PRESSURE) \
    && !defined(EOS_ENFORCE_ADIABAT) \
    && !defined(EOS_MHD_CORE_BAROTROPIC) \
    && !defined(EOS_GMC_BAROTROPIC) \
    && !defined(HYDRO_GENERATE_TARGET_MESH) \
    && !defined(GENERAL_RELATIVITY) \
    && !defined(HYDRO_PRESSURE_SPH) \
    && !defined(HYDRO_MESHLESS_FINITE_VOLUME) \
    && !defined(HYDRO_MULTIFLUID_DM) \
    && !defined(COSMIC_RAY_FLUID) \
    && !defined(COSMIC_RAY_SUBGRID_LEBRON) \
    && !defined(GRAIN_FLUID) \
    && !defined(RT_OPACITY_FROM_EXPLICIT_GRAINS) \
    && !defined(CBE_INTEGRATOR_RADIATION) \
    && !defined(CBE_INTEGRATOR_ON_GAS_MESH) \
    && !defined(TWO_TEMPERATURE_PLASMA) \
    && !defined(MHD_BATTERY_MECHANISMS) \
    && !defined(GIZMO_TRACK_ELECTRON_STATE) \
    && !defined(SINK_THERMALFEEDBACK) \
    && !defined(RT_EVOLVE_INTENSITIES) \
    && !defined(RT_RADPRESSURE_IN_HYDRO) \
    && !defined(RT_USE_TREECOL_FOR_NH) \
    && !defined(RT_CHEM_PHOTOION_HE) \
    && !defined(NUCLEAR_NETWORK_NEUTRINOS) \
    && !defined(GALSF_EFFECTIVE_EQS) \
    && !defined(OUTPUT_COOLRATE_DETAIL) \
    && !defined(OUTPUT_DUST_TEMPERATURE)
#define COOLING_COMPACT_STAGING_SUPPORTED 1
#else
#define COOLING_COMPACT_STAGING_SUPPORTED 0
#endif

#if COOLING_COMPACT_STAGING_SUPPORTED
#ifdef METALS
/* Stage all NUM_METAL_SPECIES so SIMPLE_STEADYSTATE_CHEMISTRY (C/O species) and
 * Get_CosmicRayIonizationRate_cgs (Metallicity[10] when NUM_METAL_SPECIES > 10)
 * always see exact host values regardless of COOL_METAL_LINES_BY_SPECIES. */
static constexpr int COOL_COMPACT_NMETALS = NUM_METAL_SPECIES;
#endif
#if !defined(COOLING_OPERATOR_SPLIT) || ((GALSF_FB_FIRE_STELLAREVOLUTION <= 2) && defined(GALSF_FB_FIRE_RT_HIIHEATING))
#define COOL_COMPACT_NEEDS_DTU 1
#else
#define COOL_COMPACT_NEEDS_DTU 0
#endif
#if defined(COOL_LOW_TEMPERATURES) || defined(COOL_MOLECFRAC_NONEQM) || (defined(COOL_MOLECFRAC) && (COOL_MOLECFRAC == 5))
#define COOL_COMPACT_NEEDS_GRADV 1
#else
#define COOL_COMPACT_NEEDS_GRADV 0
#endif

struct CoolingCompactIn {
    integertime p_dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
    MyDouble p_dilation;
#endif
#ifndef COOLING_OPERATOR_SPLIT
    MyFloat p_divvel;
#endif
    MyFloat p_kernel_radius;
    MyFloat p_numngb;
    Vec3<MyFloat> p_gradrho;
#ifdef METALS
    MyFloat p_metals[COOL_COMPACT_NMETALS];
#endif
#if !defined(COOL_MOLECFRAC_NONEQM) && (defined(RT_PHOTOELECTRIC) || defined(RT_LYMAN_WERNER))
    MyDouble p_mass;
#endif
#if defined(RADTRANSFER) && !defined(RT_COMOVING)
    Vec3<MyDouble> p_vel;
    Vec3<MyDouble> p_dp;
    Vec3<MyDouble> c_velpred;
#endif
    MyDouble c_mass;
    MyDouble c_density;
    MyDouble c_u;
    MyDouble c_upred;
    MyDouble c_pressure;
#if COOL_COMPACT_NEEDS_DTU
    MyDouble c_dtu;
#endif
#ifndef COOLING_OPERATOR_SPLIT
    int      c_opsplit;
#endif
    MyFloat c_ne;
    MyFloat c_hi;
    MyFloat c_temp;
    MyFloat c_gamma;
    MyFloat c_mu;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    MyFloat c_u_anchor;
#endif
#if defined(COOL_LOW_TEMPERATURES) || !defined(RT_INFRARED)
    Vec3<MyDouble> c_grad_rho;
#endif
#if COOL_COMPACT_NEEDS_GRADV
    Mat3<MyDouble> c_grad_vel;
#endif
#ifdef MAGNETIC
    Vec3<MyDouble> c_bpred;
#endif
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM)
    MyFloat c_fmol;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    MyFloat c_fmol_neut;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    MyFloat c_delay_hii;
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    MyFloat c_rad_flux_uv;
    MyFloat c_rad_flux_euv;
#endif
#ifdef SINK_COMPTON_HEATING
    MyFloat c_rad_flux_agn;
#endif
#if defined(RADTRANSFER) || defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
    MyFloat c_rad_e[N_RT_FREQ_BINS];
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_ENERGY)
    MyFloat c_rad_e_pred[N_RT_FREQ_BINS];
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMOVING)
    Vec3<MyFloat> c_rad_flux[N_RT_FREQ_BINS];
    Vec3<MyFloat> c_rad_flux_pred[N_RT_FREQ_BINS];
#endif
#ifdef RT_CHEM_PHOTOION
    MyFloat c_hii;
#endif
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
    MyDouble c_u_ir_pending;
#endif
#ifdef RT_INFRARED
    MyFloat c_t_rad;
    MyFloat c_t_dust;
    MyFloat c_t_rad_cw;
#endif
};

struct CoolingCompactOut {
#if defined(RADTRANSFER) && !defined(RT_COMOVING)
    Vec3<MyDouble> p_vel;
    Vec3<MyDouble> p_dp;
    Vec3<MyDouble> c_velpred;
#endif
    MyDouble c_u;
    MyDouble c_upred;
    MyDouble c_pressure;
#if COOL_COMPACT_NEEDS_DTU
    MyDouble c_dtu;
#endif
    MyFloat c_ne;
    MyFloat c_hi;
    MyFloat c_temp;
    MyFloat c_gamma;
    MyFloat c_mu;
#ifdef EOS_GENERAL
    MyFloat c_csnd;
#endif
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    MyFloat c_u_anchor;
#endif
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM)
    MyFloat c_fmol;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    MyFloat c_fmol_neut;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    MyFloat c_delay_hii;
#endif
#ifdef RADTRANSFER
    MyFloat c_rad_e[N_RT_FREQ_BINS];
#ifdef RT_EVOLVE_ENERGY
    MyFloat c_rad_e_pred[N_RT_FREQ_BINS];
#endif
#if defined(RT_EVOLVE_FLUX) && defined(RT_COMOVING)
    MyFloat c_rad_flux_scale[N_RT_FREQ_BINS];
#elif defined(RT_EVOLVE_FLUX)
    Vec3<MyFloat> c_rad_flux[N_RT_FREQ_BINS];
    Vec3<MyFloat> c_rad_flux_pred[N_RT_FREQ_BINS];
#endif
#endif
#ifdef RT_CHEM_PHOTOION
    MyFloat c_hii;
#endif
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
    MyDouble c_u_ir_pending;
#endif
#ifdef RT_INFRARED
    MyFloat c_t_rad;
    MyFloat c_t_dust;
    MyFloat c_t_rad_cw;
#endif
};

struct CoolingCompactPool {
    int cap = 0;
    int pipe_slots = 0;
    int host_pinned = 0;
    CoolingCompactIn  *host_in[2]  = {nullptr, nullptr};
    CoolingCompactOut *host_out[2] = {nullptr, nullptr};
    CoolingCompactIn  *dev_in      = nullptr;
    CoolingCompactOut *dev_out     = nullptr;
    struct particle_data *dev_P    = nullptr;
    struct gas_cell_data *dev_Cell = nullptr;
};
static CoolingCompactPool g_cool_compact;

static void cooling_compact_pool_release(int already_fenced = 0)
{
    if(!already_fenced && (g_cool_compact.dev_in || g_cool_compact.dev_out || g_cool_compact.dev_P || g_cool_compact.dev_Cell)) {
        try { Kokkos::fence("cool_cmp_rel"); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "cooling_compact_pool_release: fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
    }
    if(g_cool_compact.dev_Cell) {gizmo_gpu_free_device_unfenced(g_cool_compact.dev_Cell); g_cool_compact.dev_Cell = nullptr;}
    if(g_cool_compact.dev_P)    {gizmo_gpu_free_device_unfenced(g_cool_compact.dev_P);    g_cool_compact.dev_P    = nullptr;}
    if(g_cool_compact.dev_out)  {gizmo_gpu_free_device_unfenced(g_cool_compact.dev_out);  g_cool_compact.dev_out  = nullptr;}
    if(g_cool_compact.dev_in)   {gizmo_gpu_free_device_unfenced(g_cool_compact.dev_in);   g_cool_compact.dev_in   = nullptr;}
    for(int s = 0; s < 2; s++) {
        if(g_cool_compact.host_out[s]) {
            if(g_cool_compact.host_pinned) {gizmo_gpu_free_pinned_host(g_cool_compact.host_out[s]);} else {free(g_cool_compact.host_out[s]);}
            g_cool_compact.host_out[s] = nullptr;
        }
        if(g_cool_compact.host_in[s]) {
            if(g_cool_compact.host_pinned) {gizmo_gpu_free_pinned_host(g_cool_compact.host_in[s]);} else {free(g_cool_compact.host_in[s]);}
            g_cool_compact.host_in[s] = nullptr;
        }
    }
    g_cool_compact.cap = 0;
    g_cool_compact.pipe_slots = 0;
    g_cool_compact.host_pinned = 0;
}

static int cooling_compact_pool_acquire(int want_cap, int want_pipe)
{
    const int need_slots = want_pipe ? 2 : 1;
    if(g_cool_compact.cap >= want_cap && g_cool_compact.pipe_slots >= need_slots
       && g_cool_compact.dev_in && g_cool_compact.dev_out && g_cool_compact.dev_P && g_cool_compact.dev_Cell
       && g_cool_compact.host_in[0] && g_cool_compact.host_out[0]
       && (!want_pipe || (g_cool_compact.host_in[1] && g_cool_compact.host_out[1]))) {
        return 1;
    }
    cooling_compact_pool_release();
    const size_t n = (size_t) want_cap;
    const size_t dev_bytes = n * (sizeof(CoolingCompactIn) + sizeof(CoolingCompactOut)
                                  + sizeof(struct particle_data) + sizeof(struct gas_cell_data));
    if(!gizmo_device_has_room(dev_bytes, 0.75)) {return 0;}
    g_cool_compact.dev_in   = (CoolingCompactIn *)      gizmo_gpu_alloc_device(n * sizeof(CoolingCompactIn), "cool_compact_dev_in");
    g_cool_compact.dev_out  = (CoolingCompactOut *)     gizmo_gpu_alloc_device(n * sizeof(CoolingCompactOut), "cool_compact_dev_out");
    g_cool_compact.dev_P    = (struct particle_data *)  gizmo_gpu_alloc_device(n * sizeof(struct particle_data), "cool_compact_dev_P");
    g_cool_compact.dev_Cell = (struct gas_cell_data *)  gizmo_gpu_alloc_device(n * sizeof(struct gas_cell_data), "cool_compact_dev_Cell");
    if(!g_cool_compact.dev_in || !g_cool_compact.dev_out || !g_cool_compact.dev_P || !g_cool_compact.dev_Cell) {
        cooling_compact_pool_release();
        return 0;
    }
    /* Zero scratch dev_P / dev_Cell ONCE at allocation time (not byte-by-byte on every batch):
     * non-live fields are never written by do_the_cooling_for_particle and stay 0 across calls. */
    {
        struct particle_data *kp0 = g_cool_compact.dev_P;
        struct gas_cell_data *kc0 = g_cool_compact.dev_Cell;
        Kokkos::DefaultExecutionSpace zexec;
        int init_err = 0;
        try {
            Kokkos::parallel_for("cool_compact_zero_init", Kokkos::RangePolicy<>(zexec, 0, want_cap), KOKKOS_LAMBDA(int j) {
                kp0[j] = particle_data{};
                kc0[j] = gas_cell_data{};
            });
        } catch(const std::exception &) {
            init_err = 1;
        }
        try { zexec.fence("cool_cmp_zinit"); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "cooling_compact_pool_acquire: zero-init fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        }
        const int gpu_err = gizmo_gpu_check_last_error("cool_compact_zero_init", want_cap, 0);
        if(init_err || gpu_err) {
            if(!gpu_err) {
                gizmo_request_controlled_stop(90009001, "cooling_compact_pool_acquire: scratch zero-init launch failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            cooling_compact_pool_release(1);
            return -1;
        }
    }
    /* Prefer pinned host staging for async DMA; fall back to pageable malloc if pinned alloc is refused. */
    int pin_ok = 1;
    for(int s = 0; s < need_slots; s++) {
        g_cool_compact.host_in[s]  = (CoolingCompactIn *)  gizmo_gpu_alloc_pinned_host(n * sizeof(CoolingCompactIn), "cool_compact_host_in");
        g_cool_compact.host_out[s] = (CoolingCompactOut *) gizmo_gpu_alloc_pinned_host(n * sizeof(CoolingCompactOut), "cool_compact_host_out");
        if(!g_cool_compact.host_in[s] || !g_cool_compact.host_out[s]) {pin_ok = 0; break;}
    }
    if(pin_ok) {
        g_cool_compact.host_pinned = 1;
    } else {
        for(int s = 0; s < need_slots; s++) {
            if(g_cool_compact.host_in[s])  {gizmo_gpu_free_pinned_host(g_cool_compact.host_in[s]);  g_cool_compact.host_in[s]  = nullptr;}
            if(g_cool_compact.host_out[s]) {gizmo_gpu_free_pinned_host(g_cool_compact.host_out[s]); g_cool_compact.host_out[s] = nullptr;}
        }
        g_cool_compact.host_pinned = 0;
        for(int s = 0; s < need_slots; s++) {
            g_cool_compact.host_in[s]  = (CoolingCompactIn *)  malloc(n * sizeof(CoolingCompactIn));
            g_cool_compact.host_out[s] = (CoolingCompactOut *) malloc(n * sizeof(CoolingCompactOut));
            if(!g_cool_compact.host_in[s] || !g_cool_compact.host_out[s]) {
                cooling_compact_pool_release();
                return 0;
            }
        }
    }
    g_cool_compact.cap = want_cap;
    g_cool_compact.pipe_slots = need_slots;
    return 1;
}

static void cooling_compact_pack_host(CoolingCompactIn *dst, const int *idx, int count,
                                      const struct particle_data *pp, const struct gas_cell_data *cell)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(count >= 1024)
#endif
    for(int j = 0; j < count; j++) {
        const int i = idx[j];
        const struct particle_data &pi = pp[i];
        const struct gas_cell_data &ci = cell[i];
        CoolingCompactIn &r = dst[j];
        r.p_dt_step = pi.dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
        r.p_dilation = pi.TimestepDilationFactor;
#endif
#ifndef COOLING_OPERATOR_SPLIT
        r.p_divvel = pi.Particle_DivVel;
#endif
        r.p_kernel_radius = pi.KernelRadius;
        r.p_numngb        = pi.NumNgb;
        r.p_gradrho       = pi.GradRho;
#ifdef METALS
        for(int m = 0; m < COOL_COMPACT_NMETALS; m++) {r.p_metals[m] = pi.Metallicity[m];}
#endif
#if !defined(COOL_MOLECFRAC_NONEQM) && (defined(RT_PHOTOELECTRIC) || defined(RT_LYMAN_WERNER))
        r.p_mass = pi.Mass;
#endif
#if defined(RADTRANSFER) && !defined(RT_COMOVING)
        r.p_vel     = pi.Vel;
        r.p_dp      = pi.dp;
        r.c_velpred = ci.VelPred;
#endif
        r.c_mass     = ci.Mass;
        r.c_density  = ci.Density;
        r.c_u        = ci.InternalEnergy;
        r.c_upred    = ci.InternalEnergyPred;
        r.c_pressure = ci.Pressure;
#if COOL_COMPACT_NEEDS_DTU
        r.c_dtu     = ci.DtInternalEnergy;
#endif
#ifndef COOLING_OPERATOR_SPLIT
        r.c_opsplit = ci.CoolingIsOperatorSplitThisTimestep;
#endif
        r.c_ne    = ci.Ne;
        r.c_hi    = ci.HI;
        r.c_temp  = ci.Temperature;
        r.c_gamma = ci.Gamma;
        r.c_mu    = ci.MeanMolecularWeight;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        r.c_u_anchor = ci.u_anchor;
#endif
#if defined(COOL_LOW_TEMPERATURES) || !defined(RT_INFRARED)
        r.c_grad_rho = ci.Gradients.Density;
#endif
#if COOL_COMPACT_NEEDS_GRADV
        r.c_grad_vel = ci.Gradients.Velocity;
#endif
#ifdef MAGNETIC
        r.c_bpred = ci.BPred;
#endif
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM)
        r.c_fmol = ci.MolecularMassFraction;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
        r.c_fmol_neut = ci.MolecularMassFraction_perNeutralH;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
        r.c_delay_hii = ci.DelayTimeHII;
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
        r.c_rad_flux_uv  = ci.Rad_Flux_UV;
        r.c_rad_flux_euv = ci.Rad_Flux_EUV;
#endif
#ifdef SINK_COMPTON_HEATING
        r.c_rad_flux_agn = ci.Rad_Flux_AGN;
#endif
#if defined(RADTRANSFER) || defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {r.c_rad_e[k] = ci.Rad_E_gamma[k];}
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_ENERGY)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {r.c_rad_e_pred[k] = ci.Rad_E_gamma_Pred[k];}
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_FLUX) && !defined(RT_COMOVING)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
            r.c_rad_flux[k]      = ci.Rad_Flux[k];
            r.c_rad_flux_pred[k] = ci.Rad_Flux_Pred[k];
        }
#endif
#ifdef RT_CHEM_PHOTOION
        r.c_hii = ci.HII;
#endif
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
        r.c_u_ir_pending = ci.InternalEnergy_FromIR_Pending;
#endif
#ifdef RT_INFRARED
        r.c_t_rad    = ci.Radiation_Temperature;
        r.c_t_dust   = ci.Dust_Temperature;
        r.c_t_rad_cw = ci.Radiation_Temperature_CoolingWeighted;
#endif
    }
}

static void cooling_compact_unpack_host(const CoolingCompactOut *src, const int *idx, int count,
                                        struct particle_data *pp, struct gas_cell_data *cell)
{
    (void) pp;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(count >= 1024)
#endif
    for(int j = 0; j < count; j++) {
        const int i = idx[j];
        const CoolingCompactOut &r = src[j];
        struct gas_cell_data &ci = cell[i];
#if defined(RADTRANSFER) && !defined(RT_COMOVING)
        pp[i].Vel  = r.p_vel;
        pp[i].dp   = r.p_dp;
        ci.VelPred = r.c_velpred;
#endif
        ci.InternalEnergy     = r.c_u;
        ci.InternalEnergyPred = r.c_upred;
        ci.Pressure           = r.c_pressure;
#if COOL_COMPACT_NEEDS_DTU
        ci.DtInternalEnergy = r.c_dtu;
#endif
        ci.Ne                  = r.c_ne;
        ci.HI                  = r.c_hi;
        ci.Temperature         = r.c_temp;
        ci.Gamma               = r.c_gamma;
        ci.MeanMolecularWeight = r.c_mu;
#ifdef EOS_GENERAL
        ci.SoundSpeed = r.c_csnd;
#endif
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        ci.u_anchor = r.c_u_anchor;
#endif
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM)
        ci.MolecularMassFraction = r.c_fmol;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
        ci.MolecularMassFraction_perNeutralH = r.c_fmol_neut;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
        ci.DelayTimeHII = r.c_delay_hii;
#endif
#ifdef RADTRANSFER
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {ci.Rad_E_gamma[k] = r.c_rad_e[k];}
#ifdef RT_EVOLVE_ENERGY
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {ci.Rad_E_gamma_Pred[k] = r.c_rad_e_pred[k];}
#endif
#if defined(RT_EVOLVE_FLUX) && defined(RT_COMOVING)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
            const MyFloat sf = r.c_rad_flux_scale[k];
            if(sf != (MyFloat) 1.0) {
                ci.Rad_Flux[k]      *= sf;
                ci.Rad_Flux_Pred[k] *= sf;
            }
        }
#elif defined(RT_EVOLVE_FLUX)
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
            ci.Rad_Flux[k]      = r.c_rad_flux[k];
            ci.Rad_Flux_Pred[k] = r.c_rad_flux_pred[k];
        }
#endif
#endif
#ifdef RT_CHEM_PHOTOION
        ci.HII = r.c_hii;
#endif
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
        ci.InternalEnergy_FromIR_Pending = r.c_u_ir_pending;
#endif
#ifdef RT_INFRARED
        ci.Radiation_Temperature                 = r.c_t_rad;
        ci.Dust_Temperature                      = r.c_t_dust;
        ci.Radiation_Temperature_CoolingWeighted = r.c_t_rad_cw;
#endif
    }
}
#endif /* COOLING_COMPACT_STAGING_SUPPORTED */

static int peek_gpu_launch_error(const char *tag, char *err_buf, size_t err_cap,
                                const char **failed_tag_out)
{
#if defined(__CUDACC__)
    const cudaError_t err = cudaPeekAtLastError();
    if(err != cudaSuccess) {
        if(failed_tag_out) {*failed_tag_out = tag;}
        snprintf(err_buf, err_cap, "cooling: kernel '%s' launch refused: %s",
                 tag, cudaGetErrorString(err));
        return 0;
    }
#elif defined(__HIPCC__)
    const hipError_t err = hipPeekAtLastError();
    if(err != hipSuccess) {
        if(failed_tag_out) {*failed_tag_out = tag;}
        snprintf(err_buf, err_cap, "cooling: kernel '%s' launch refused: %s",
                 tag, hipGetErrorString(err));
        return 0;
    }
#else
    (void)tag; (void)err_buf; (void)err_cap; (void)failed_tag_out;
#endif
    return 1;
}

struct CoolingCRAbandonQueue {
    int *ids = nullptr;
    int *count = nullptr;
    int capacity = 0;
};

/* Each substep walks the loss modes and ordered bins of one species. */
static constexpr int COOLING_CR_DEVICE_SUBSTEP_BUDGET = 64;

static int launch_cooling_pair_async(const Kokkos::DefaultExecutionSpace &ex, int count,
                                    struct particle_data *kp, struct gas_cell_data *kc,
                                    const int *kmap, double *kdt, struct EosTableView eos_tab,
                                    char *err_buf, size_t err_cap, const char **failed_tag_out,
                                    unsigned char *eligible = nullptr, CoolingAbandonQueue abandon = CoolingAbandonQueue(),
                                    const int *packed_count = nullptr, const int *const *cr_maps = nullptr,
                                    const int *cr_counts = nullptr,
                                    CoolingCRAbandonQueue cr_abandon = CoolingCRAbandonQueue(),
                                    CoolingStiffQueue stiff = CoolingStiffQueue())
{
    (void)kdt; (void)cr_maps; (void)cr_counts; (void)cr_abandon;
    /* Abandonment requires an eligibility mask so post_cooling_molec and post_cooling_tail skip queued cells. */
    if(abandon.records != nullptr && eligible == nullptr) {
        if(failed_tag_out) {*failed_tag_out = "cooling_loop";}
        snprintf(err_buf, err_cap, "cooling: abandon queue requires eligibility mask");
        return 0;
    }
    const bool use_stiff_pass2 = (abandon.records != nullptr && eligible != nullptr
                                  && stiff.records != nullptr && stiff.jslots != nullptr
                                  && stiff.count != nullptr && stiff.capacity > 0
                                  && count >= 4096);
    const CoolingStiffQueue pass1_stiff = use_stiff_pass2 ? stiff : CoolingStiffQueue();
#if COOLING_SPLIT_MOLEC_SUPPORTED
    constexpr bool kSplitMolec = true;
    struct CoolingFinalState *final_states = (count > 0) ? cooling_reserve_final_states(count) : nullptr;
    if(count > 0 && !final_states) {
        if(failed_tag_out) {*failed_tag_out = "pre_cooling_molec";}
        snprintf(err_buf, err_cap, "cooling: final_states device buffer allocation failed");
        return 0;
    }
    try {
        Kokkos::parallel_for("pre_cooling_molec", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, count), KOKKOS_LAMBDA(int j) {
            final_states[j].valid = 0;
            final_states[j].has_uold_pre = 0;
            if((packed_count && j >= *packed_count) || gizmo_gpu_device_has_error()) {return;}
            const int i = kmap ? kmap[j] : j;
#ifdef HYDRO_MULTIFLUID_DM
            if(kp[i].FluidType == FLUID_DM) {return;}
#endif
            double dtime = get_particle_timestep_in_physical(i, kp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
            dtime *= All.Transport_Subcycle_dt_fraction;
#endif
            if((dtime > 0) && (kc[i].Mass > 0) && (kp[i].Type == 0)) {
                final_states[j].uold_pre = DMAX(All.MinEgySpec, kc[i].InternalEnergy);
#ifdef OUTPUT_ENERGY_STEP_TRACE
                final_states[j].estep_u_in_pre = kc[i].InternalEnergy;
#endif
                final_states[j].has_uold_pre = 1;
#if defined(GALSF_FB_FIRE_RT_HIIHEATING) && !(GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                if(kc[i].DelayTimeHII < 0) {
                    kc[i].DelayTimeHII = 0;
#ifndef CHIMES
                    kc[i].InternalEnergy *= MEAN_MOLECULAR_WEIGHT_IONIZED / MEAN_MOLECULAR_WEIGHT_ATOMIC;
                    kc[i].MeanMolecularWeight = MEAN_MOLECULAR_WEIGHT_ATOMIC;
                    kc[i].Ne = DMIN(kc[i].Ne, 0.01);
                    kc[i].InternalEnergyPred = kc[i].InternalEnergy;
                    kc[i].HI = DMAX(0, DMIN(1, 1. - kc[i].Ne / 1.2));
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
                    kc[i].u_anchor = kc[i].InternalEnergy;
#endif
#endif
                }
#endif
                update_explicit_molecular_fraction_impl(i, 0.5 * dtime * UNIT_TIME_IN_CGS, kp, kc, nullptr);
            }
        });
    } catch(const std::exception &e) {
        if(failed_tag_out) {*failed_tag_out = "pre_cooling_molec";}
        snprintf(err_buf, err_cap, "cooling: kernel 'pre_cooling_molec' launch failed: %s", e.what());
        return 0;
    }
    if(!peek_gpu_launch_error("pre_cooling_molec", err_buf, err_cap, failed_tag_out)) { return 0; }
#else
    constexpr bool kSplitMolec = false;
    struct CoolingFinalState *final_states = nullptr;
#endif
#if defined(KOKKOS_ENABLE_HIP)
    using CoolingMainPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
    using CoolingMainPolicy = Kokkos::RangePolicy<>;
#endif
    try {
        Kokkos::parallel_for("cooling_loop", CoolingMainPolicy(ex, 0, count), KOKKOS_LAMBDA(int j) {
            if((packed_count && j >= *packed_count) || gizmo_gpu_device_has_error()) {return;}
            /* a queued cell is finished in pass 2 or on the host, after its own tail below would have run: unmark it here */
            const int queued = do_the_cooling_for_particle_inline<kSplitMolec>(
                kmap ? kmap[j] : j, kp, kc, abandon, final_states ? &final_states[j] : nullptr, j, pass1_stiff);
            if(eligible) {eligible[j] = !queued;}
        });
    } catch(const std::exception &e) {
        if(failed_tag_out) {*failed_tag_out = "cooling_loop";}
        snprintf(err_buf, err_cap, "cooling: kernel 'cooling_loop' launch failed: %s", e.what());
        return 0;
    }
    if(!peek_gpu_launch_error("cooling_loop", err_buf, err_cap, failed_tag_out)) { return 0; }
    if(use_stiff_pass2) {
        const int pass2_threads = std::min(count, 32768);
        try {
            Kokkos::parallel_for("cooling_loop_stiff", CoolingMainPolicy(ex, 0, pass2_threads), KOKKOS_LAMBDA(int tid) {
                if(gizmo_gpu_device_has_error()) {return;}
                const int raw_n = *stiff.count;
                const int n_stiff = (raw_n < stiff.capacity) ? raw_n : stiff.capacity;
                for(int s = tid; s < n_stiff; s += pass2_threads) {
                    if(gizmo_gpu_device_has_error()) {return;}
                    CoolingReentry entry = stiff.records[s];
                    const int jslot = stiff.jslots[s];
                    const int queued = cooling_particle_solve<kSplitMolec>(
                        entry, kp, kc, abandon, final_states ? &final_states[jslot] : nullptr);
                    eligible[jslot] = !queued;
                }
            });
        } catch(const std::exception &e) {
            if(failed_tag_out) {*failed_tag_out = "cooling_loop_stiff";}
            snprintf(err_buf, err_cap, "cooling: kernel 'cooling_loop_stiff' launch failed: %s", e.what());
            return 0;
        }
        if(!peek_gpu_launch_error("cooling_loop_stiff", err_buf, err_cap, failed_tag_out)) { return 0; }
    }
#if COOLING_SPLIT_MOLEC_SUPPORTED
    try {
        Kokkos::parallel_for("post_cooling_molec", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(ex, 0, count), KOKKOS_LAMBDA(int jslot) {
            if((packed_count && jslot >= *packed_count) || (eligible && !eligible[jslot]) || gizmo_gpu_device_has_error()) {return;}
            const int i = kmap ? kmap[jslot] : jslot;
#ifdef HYDRO_MULTIFLUID_DM
            if(kp[i].FluidType == FLUID_DM) {return;}
#endif
            double dtime = get_particle_timestep_in_physical(i, kp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
            dtime *= All.Transport_Subcycle_dt_fraction;
#endif
            if((dtime > 0) && (kc[i].Mass > 0) && (kp[i].Type == 0)) {
                update_explicit_molecular_fraction_impl(i, 0.5 * dtime * UNIT_TIME_IN_CGS, kp, kc,
                                                        final_states ? &final_states[jslot] : nullptr);
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
                if(kc[i].DelayTimeHII > 0) {
                    kc[i].DelayTimeHII -= dtime;
#if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION))
                    if(kc[i].DelayTimeHII <= 0) {kc[i].DelayTimeHII = -DMAX(fabs(kc[i].DelayTimeHII), fabs(dtime));}
#endif
                }
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                if(kc[i].DelayTimeHII < 0) {kc[i].DelayTimeHII = 0;}
#endif
#endif
            }
        });
    } catch(const std::exception &e) {
        if(failed_tag_out) {*failed_tag_out = "post_cooling_molec";}
        snprintf(err_buf, err_cap, "cooling: kernel 'post_cooling_molec' launch failed: %s", e.what());
        return 0;
    }
    if(!peek_gpu_launch_error("post_cooling_molec", err_buf, err_cap, failed_tag_out)) { return 0; }
#endif
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
#if defined(KOKKOS_ENABLE_HIP)
    constexpr bool use_cr_buckets = false;
#else
    const bool use_cr_buckets = cr_maps && cr_counts;
    if(use_cr_buckets) {
        // The staged path has its own per-bucket maps. Native batches use the
        // packed thermal slots below, so they share the thermal completion mask.
        try {
            for(int bucket = 0; bucket < 4; bucket++) {
                const int bucket_count = cr_counts[bucket];
                if(bucket_count <= 0) {continue;}
                const int *bucket_map = cr_maps[bucket];
                Kokkos::parallel_for("cr_cooling_bucket", Kokkos::RangePolicy<>(ex, 0, bucket_count), KOKKOS_LAMBDA(int jslot) {
                    if(!gizmo_gpu_device_has_error()) {cooling_apply_cr_losses(bucket_map[jslot], kp, kc);}
                });
            }
        } catch(const std::exception &e) {
            if(failed_tag_out) {*failed_tag_out = "cr_cooling_bucket";}
            snprintf(err_buf, err_cap, "cooling: kernel 'cr_cooling_bucket' launch failed: %s", e.what());
            return 0;
        }
        if(!peek_gpu_launch_error("cr_cooling_bucket", err_buf, err_cap, failed_tag_out)) {return 0;}
    }
#endif
    const char *tail_tag = use_cr_buckets ? "post_cooling_tail" : "cr_cooling_loop";
#else
    const char *tail_tag = "post_cooling_tail";
#endif
    /* CR and the final tail observe the completed thermal state in stream order. */
#if defined(KOKKOS_ENABLE_HIP) && defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
    using CoolingTailPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
    using CoolingTailPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
#endif
    try {
        Kokkos::parallel_for(tail_tag, CoolingTailPolicy(ex, 0, count), KOKKOS_LAMBDA(int jslot) {
            if((packed_count && jslot >= *packed_count) || (eligible && !eligible[jslot]) || gizmo_gpu_device_has_error()) {return;}
            const int j = kmap ? kmap[jslot] : jslot;
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
            if(!use_cr_buckets) {
                int budget = cr_abandon.ids ? COOLING_CR_DEVICE_SUBSTEP_BUDGET : 0;
                while(!cooling_apply_cr_losses(j, kp, kc, budget)) {
                    const int slot = Kokkos::atomic_fetch_add(cr_abandon.count, 1);
                    if(slot < cr_abandon.capacity) {cr_abandon.ids[slot] = j; return;}
                    // The rejected call made no writes, so a full queue can finish here.
                    budget = 0;
                }
            }
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
            cr_shock_finish_cooling(j, kp, kc);
#endif
            set_eos_pressure_impl(j, kp, kc, &eos_tab);
            if(gizmo_gpu_device_has_error()) { return; }
#ifdef ELASTIC_STATE_DEPENDENT_STRENGTH
            elastic_project_after_eos_P(j, kc, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            double dtime_cell = 0.0;
            if(kdt != NULL) {
                dtime_cell = kdt[jslot];
            } else {
                dtime_cell = get_particle_timestep_in_physical(j, kp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
                dtime_cell *= All.Transport_Subcycle_dt_fraction;
#endif
            }
            if((dtime_cell > 0) && (kc[j].Mass > 0) && (kp[j].Type == 0)) {
                update_dust_processes(j, dtime_cell * UNIT_TIME_IN_MYR * 0.001, kp, kc);
                if(gizmo_gpu_device_has_error()) { return; }
#ifdef COOL_MOLECFRAC_NONEQM
                update_explicit_molecular_fraction(j, 0.5 * dtime_cell * UNIT_TIME_IN_CGS, kp, kc);
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
                if(kc[j].DelayTimeHII > 0) {
                    kc[j].DelayTimeHII -= dtime_cell;
                #if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION))
                    if(kc[j].DelayTimeHII <= 0) {kc[j].DelayTimeHII = -DMAX(fabs(kc[j].DelayTimeHII), fabs(dtime_cell));}
                #endif
                }
              #if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                if(kc[j].DelayTimeHII < 0) {kc[j].DelayTimeHII = 0;}
              #endif
#endif /* GALSF_FB_FIRE_RT_HIIHEATING */
            }
#endif /* GALSF_ISMDUSTCHEM_MODEL */
        });
    } catch(const std::exception &e) {
        if(failed_tag_out) {*failed_tag_out = tail_tag;}
        snprintf(err_buf, err_cap, "cooling: kernel '%s' launch failed: %s", tail_tag, e.what());
        return 0;
    }
    if(!peek_gpu_launch_error(tail_tag, err_buf, err_cap, failed_tag_out)) { return 0; }
    return 1;
}

// The mask and scalar buffers are reused only after the outer stop poll.
static unsigned char *cool_native_mask = nullptr;
static int cool_native_mask_capacity = 0;
static int *cool_native_ids = nullptr;
static int cool_native_ids_capacity = 0;
static int *cool_native_count = nullptr;
static int *cool_native_count_host = nullptr;
#ifdef OTH_P0_SCOREBOARD
static constexpr int COOLING_NATIVE_COUNT_WORDS = 6;  // eligible rows plus five eval bins
#else
static constexpr int COOLING_NATIVE_COUNT_WORDS = 1;
#endif
static GizmoGpuEvent cool_native_start, cool_native_end;
static int cool_native_pending = 0;
static bool cool_native_events_ready = false;
static bool cool_native_end_recorded = false;
static bool cool_native_solve = false;
/* Device solves that run past this many temperature and abundance iterations are queued and finished on the host (cooling_resume_abandoned):
   a stiff cell holds its GPU lane, and with it the whole call, for far longer than the same solve takes on a CPU core.
   On 16N CAAR 4096+, 90.8% finish in <=64 evals and 99.4% in <=200; eval_bkt sorting isolates medium tails, while 350 beats 160 by 11.9 s (6225955). */
static constexpr int COOLING_DEVICE_EVAL_BUDGET = 350;
static constexpr int COOLING_STIFF_PASS1_BUDGET = 64;
static constexpr int COOLING_STIFF_KNOWN_MIN_BUCKET = 7;
static constexpr int COOLING_STIFF_CAPACITY = 262144; /* 262144 * (sizeof(CoolingReentry) + sizeof(int)) */
static constexpr int COOLING_ABANDON_CAPACITY = 65536;
static constexpr int COOLING_NATIVE_SMALL_LIMIT = 4096;
static CoolingReentry *cool_abandon_records = nullptr;
static int *cool_abandon_count = nullptr;
static int *cool_abandon_count_host = nullptr;
static bool cool_abandon_ready = false;
static CoolingReentry *cool_stiff_records = nullptr;
static int *cool_stiff_jslots = nullptr;
static int *cool_stiff_count = nullptr;
static bool cool_stiff_ready = false;
static void cooling_resume_abandoned(const CoolingReentry *records, int count);
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
static CoolingCRAbandonQueue cool_cr_abandon;
static int *cool_cr_abandon_count_host = nullptr;
static bool cool_cr_abandon_ready = false;
static void cooling_finish_cell_on_host(int i);
#endif

static bool cooling_native_storage()
{
    return !gizmo_gpu_memory_is_host_coherent()
        && gizmo_particle_storage_device_reads_in_place()
        && !gizmo_gpu_default_space_is_host();
}

static char cool_native_submit_error[512];

#ifdef OTH_P0_SCOREBOARD
static void cooling_record_native_band(int rows, double elapsed, int thermal_queue, int cr_queue)
{
    struct Band {
        unsigned long long calls = 0, rows = 0, thermal_queue = 0, cr_queue = 0;
        unsigned long long evals[5] = {};
        double gpu_s = 0;
    };
    static Band bands[6];
    static unsigned long long calls = 0;
    const int band = rows == 0 ? 0 : rows <= 64 ? 1 : rows <= 256 ? 2 :
                     rows <= 1024 ? 3 : rows < COOLING_NATIVE_SMALL_LIMIT ? 4 : 5;
    Band &sample = bands[band];
    ++sample.calls;
    sample.rows += rows;
    sample.thermal_queue += thermal_queue;
    sample.cr_queue += cr_queue;
    if(elapsed >= 0) {sample.gpu_s += elapsed;}
    for(int bin = 0; bin < 5; ++bin) {sample.evals[bin] += cool_native_count_host[1 + bin];}
    if(++calls % 100 != 0 || ThisTask != 0) {return;}
    const char *const labels[] = {"0", "1-64", "65-256", "257-1024", "1025-4095", "4096+"};
    for(int b = 0; b < 6; ++b) {
        const Band &s = bands[b];
        if(!s.calls) {continue;}
        printf("[COOL_NATIVE_BAND] rank=%d step=%lld rows_band=%s calls=%llu rows=%llu gpu_s=%.6f "
               "thermal_requested=%llu cr_requested=%llu eval_samples=%llu,%llu,%llu,%llu,%llu\n",
               ThisTask, (long long)All.NumCurrentTiStep, labels[b], s.calls, s.rows, s.gpu_s,
               s.thermal_queue, s.cr_queue, s.evals[0], s.evals[1], s.evals[2], s.evals[3], s.evals[4]);
    }
}
#endif

static void cooling_native_submit_failure(const char *reason)
{
    // Preserve the solver's failure code if a later submission sees its error.
    snprintf(cool_native_submit_error, sizeof(cool_native_submit_error), "%s", reason);
}

KOKKOS_INLINE_FUNCTION
static bool cooling_native_candidate(int i, int owned, const particle_data *p, const gas_cell_data *cell)
{
    (void)cell;  // Some configurations need only particle type and mass.
    if(gizmo_gpu_device_has_error() || i < 0 || i >= owned || p[i].Type != 0 || p[i].Mass <= 0) {return false;}
#ifdef EOS_TYPES_DEFAULTGAS_AND_SOLIDS
    if(eos_branch_of(cell[i].CompositionType) != EOS_BRANCH_NONE) {return false;}
#endif
#ifdef GALSF_EFFECTIVE_EQS
    if(cell[i].Density * All.cf_a3inv > All.PhysDensThresh &&
       (All.ComovingIntegrationOn == 0 || cell[i].Density >= All.OverDensThresh)) {return false;}
#endif
    return true;
}

KOKKOS_INLINE_FUNCTION
static void cooling_reset_native_counts(const CoolingAbandonQueue &thermal, const CoolingCRAbandonQueue &cr,
                                        const CoolingStiffQueue &stiff, int *counts)
{
    if(thermal.count) {*thermal.count = 0;}
    if(cr.count) {*cr.count = 0;}
    if(stiff.count) {*stiff.count = 0;}
    for(int bin = 1; bin < COOLING_NATIVE_COUNT_WORDS; ++bin) {counts[bin] = 0;}
}

static void cooling_native_launch(const StepActiveDeviceView &active, long long active_gas_est, double enter, bool compact_small)
{
    if(!active.count) {return;}
    if(cool_native_pending) {
        cooling_native_submit_failure("cooling: previous native launch still awaits its stop poll");
        return;
    }
    if(active.count > cool_native_mask_capacity) {
        const int capacity = cooling_idx_capacity(active.count);
        auto *mask = static_cast<unsigned char *>(gizmo_gpu_alloc_device(capacity, "cool_native_eligibility"));
        if(!mask) {
            gizmo_request_controlled_stop(7717, "cooling: eligibility mask allocation failed", __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        if(cool_native_mask) {gizmo_gpu_free_device_unfenced(cool_native_mask);}
        cool_native_mask = mask;
        cool_native_mask_capacity = capacity;
    }
    if(!cooling_reserve_device_indices(cool_native_ids, cool_native_ids_capacity, active.count, "cool_native_ids")) {
        gizmo_request_controlled_stop(7717, "cooling: compact active ID allocation failed", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    constexpr size_t count_bytes = COOLING_NATIVE_COUNT_WORDS * sizeof(int);
    if(!cool_native_count) {cool_native_count = static_cast<int *>(gizmo_gpu_alloc_device(count_bytes, "cool_native_count"));}
    if(!cool_native_count_host) {cool_native_count_host = static_cast<int *>(gizmo_gpu_alloc_pinned_host(count_bytes, "cool_native_count_host"));}
    if(!cool_native_count || !cool_native_count_host) {
        gizmo_request_controlled_stop(7717, "cooling: eligibility count allocation failed", __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(!cool_abandon_ready) {
        /* Without the queue every solve finishes on the device, as it would with a full queue. */
        cool_abandon_records = static_cast<CoolingReentry *>(gizmo_gpu_alloc_device(COOLING_ABANDON_CAPACITY * sizeof(CoolingReentry), "cool_abandon_records"));
        cool_abandon_count = static_cast<int *>(gizmo_gpu_alloc_device(sizeof(int), "cool_abandon_count"));
        cool_abandon_count_host = static_cast<int *>(gizmo_gpu_alloc_pinned_host(sizeof(int), "cool_abandon_count_host"));
        if(!(cool_abandon_records && cool_abandon_count && cool_abandon_count_host)) {
            if(cool_abandon_records) {gizmo_gpu_free_device(cool_abandon_records); cool_abandon_records = nullptr;}
            if(cool_abandon_count) {gizmo_gpu_free_device(cool_abandon_count); cool_abandon_count = nullptr;}
            if(cool_abandon_count_host) {gizmo_gpu_free_pinned_host(cool_abandon_count_host); cool_abandon_count_host = nullptr;}
        }
        cool_abandon_ready = true;
    }
    CoolingAbandonQueue abandon;
    if(cool_abandon_records && cool_abandon_count && cool_abandon_count_host) {
        abandon.records = cool_abandon_records;
        abandon.count = cool_abandon_count;
        abandon.capacity = COOLING_ABANDON_CAPACITY;
        abandon.eval_budget = COOLING_DEVICE_EVAL_BUDGET;
#ifdef OTH_P0_SCOREBOARD
        abandon.eval_histogram = cool_native_count + 1;
        abandon.eligible_count = cool_native_count;
#endif
        *cool_abandon_count_host = 0;
    }
    if(!cool_stiff_ready) {
        cool_stiff_records = static_cast<CoolingReentry *>(gizmo_gpu_alloc_device((size_t)COOLING_STIFF_CAPACITY * sizeof(CoolingReentry), "cool_stiff_records"));
        cool_stiff_jslots = static_cast<int *>(gizmo_gpu_alloc_device((size_t)COOLING_STIFF_CAPACITY * sizeof(int), "cool_stiff_jslots"));
        cool_stiff_count = static_cast<int *>(gizmo_gpu_alloc_device(sizeof(int), "cool_stiff_count"));
        if(!(cool_stiff_records && cool_stiff_jslots && cool_stiff_count)) {
            if(cool_stiff_records) {gizmo_gpu_free_device(cool_stiff_records); cool_stiff_records = nullptr;}
            if(cool_stiff_jslots) {gizmo_gpu_free_device(cool_stiff_jslots); cool_stiff_jslots = nullptr;}
            if(cool_stiff_count) {gizmo_gpu_free_device(cool_stiff_count); cool_stiff_count = nullptr;}
        }
        cool_stiff_ready = true;
    }
    CoolingStiffQueue stiff;
    if(cool_stiff_records && cool_stiff_jslots && cool_stiff_count) {
        stiff.records = cool_stiff_records;
        stiff.jslots = cool_stiff_jslots;
        stiff.count = cool_stiff_count;
        stiff.capacity = COOLING_STIFF_CAPACITY;
        stiff.eval_budget = COOLING_STIFF_PASS1_BUDGET;
        stiff.known_stiff_min_bucket = COOLING_STIFF_KNOWN_MIN_BUCKET;
    }
    CoolingCRAbandonQueue cr_abandon;
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
    if(!cool_cr_abandon_ready) {
        cool_cr_abandon.ids = static_cast<int *>(gizmo_gpu_alloc_device(COOLING_ABANDON_CAPACITY * sizeof(int), "cool_cr_abandon_ids"));
        cool_cr_abandon.count = static_cast<int *>(gizmo_gpu_alloc_device(sizeof(int), "cool_cr_abandon_count"));
        if(cool_cr_abandon.ids && cool_cr_abandon.count) {
            cool_cr_abandon_count_host = static_cast<int *>(gizmo_gpu_alloc_pinned_host(sizeof(int), "cool_cr_abandon_count_host"));
            if(cool_cr_abandon_count_host) {
                gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, sizeof(int));
                cool_cr_abandon.capacity = COOLING_ABANDON_CAPACITY;
            }
        }
        if(!cool_cr_abandon.capacity) {
            if(cool_cr_abandon.ids) {gizmo_gpu_free_device(cool_cr_abandon.ids); cool_cr_abandon.ids = nullptr;}
            if(cool_cr_abandon.count) {gizmo_gpu_free_device(cool_cr_abandon.count); cool_cr_abandon.count = nullptr;}
            if(cool_cr_abandon_count_host) {gizmo_gpu_free_pinned_host(cool_cr_abandon_count_host); cool_cr_abandon_count_host = nullptr;}
        }
        cool_cr_abandon_ready = true;
    }
    if(cool_cr_abandon.capacity) {
        cr_abandon = cool_cr_abandon;
        *cool_cr_abandon_count_host = 0;
    }
#endif
    if(!cool_native_events_ready) {
        if(cool_native_start.create_timed() || cool_native_end.create_timed()) {
            gizmo_request_controlled_stop(90009001, "cooling: failed to allocate completion events", __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        cool_native_events_ready = true;
    }

    using namespace particle_arena;
    constexpr FieldMask writes = fields(FG_THERM_COOL) | fields(FG_HYDRO_PRIM) |
        fields(FG_HYDRO_ACCUM) | fields(FG_RT) | fields(FG_GEOM);
    GIZMO_GPU_ENSURE_ALL_FRESH();
    const Kokkos::DefaultExecutionSpace exec;
    const auto eos = eos_tables_view();
    auto phase = device_begin(fields(FG_TIMEBIN) | fields(FG_GRAD), writes, "cooling_native");
    auto *kp = phase.p;
    auto *kc = phase.cell;
    const int owned = NumPart;
    const int *ids = active.ids;
    auto *mask = cool_native_mask;
    int *packed_ids = cool_native_ids;
    int *packed_count = cool_native_count;
    cool_native_pending = active.count;
    cool_native_solve = true;
    cool_native_end_recorded = false;
    cool_rank_totals.pre_cool_s_cum += timediff(cool_step_start, enter);
    try {
        using DeviceCount = Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using HostCount = Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using DeviceCounts = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        using HostCounts = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        char error[512];
        const char *failed_tag = nullptr;
        if(cool_native_start.record(exec)) {
            cooling_native_submit_failure("cooling: failed to record start event");
        } else {
#if !(defined(GALSF_FB_TURNOFF_COOLING) && defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT))
            if(compact_small) {
                Kokkos::parallel_scan("cool_native_small_compact", Kokkos::RangePolicy<>(exec, 0, active.count),
                    KOKKOS_LAMBDA(const int k, int &count, bool final) {
                        const int i = ids[k];
                        bool keep = cooling_native_candidate(i, owned, kp, kc);
#ifdef GALSF_FB_TURNOFF_COOLING
                        keep = keep && !(kc[i].DelayTimeCoolingSNe > 0);
#endif
                        if(final) {
                            if(k == 0) {cooling_reset_native_counts(abandon, cr_abandon, stiff, packed_count);}
                            if(keep) {packed_ids[count] = i;}
                            if(k == active.count - 1) {*packed_count = count + keep;}
                        }
                        count += keep;
                    });
            } else
#endif
            {
                Kokkos::parallel_for("cool_native_eligibility", Kokkos::RangePolicy<>(exec, 0, active.count),
                    KOKKOS_LAMBDA(int k) {
                        if(k == 0) {cooling_reset_native_counts(abandon, cr_abandon, stiff, packed_count);}
                        mask[k] = 0;
                        const int i = ids[k];
                        if(!cooling_native_candidate(i, owned, kp, kc)) {return;}
#ifdef GALSF_FB_TURNOFF_COOLING
                        if(kc[i].DelayTimeCoolingSNe > 0) {
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
                            kc[i].InternalEnergy += kc[i].InternalEnergy_FromIR_Pending;
                            kc[i].InternalEnergyPred += kc[i].InternalEnergy_FromIR_Pending;
                            kc[i].InternalEnergy_FromIR_Pending = 0;
                            set_eos_pressure_impl(i, kp, kc, &eos);
#endif
                            return;
                        }
#endif
                        mask[k] = 1;
                    });
                Kokkos::parallel_scan("cool_native_compact", Kokkos::RangePolicy<>(exec, 0, active.count),
                    KOKKOS_LAMBDA(int k, int &count, bool final) {
                        const int keep = mask[k];
                        if(final && keep) {packed_ids[count] = ids[k];}
                        count += keep;
                        if(final && k == active.count - 1) {*packed_count = count;}
                    });
            }
            const bool compact_ok = peek_gpu_launch_error("cool_native_compact", error, sizeof(error), &failed_tag);
            if(compact_ok && abandon.records != nullptr) {
                abandon.record_eval_bkt = 1;
            }
            const int *solve_ids = compact_ok && active_gas_est >= 2048
                ? cooling_bucket_active(exec, packed_ids, active.count, packed_count, kc) : packed_ids;
            if(!compact_ok
               || !launch_cooling_pair_async(exec, active.count, kp, kc, solve_ids, nullptr, eos,
                                             error, sizeof(error), &failed_tag, mask, abandon, packed_count,
                                             nullptr, nullptr, cr_abandon, stiff)) {
                cooling_native_submit_failure(error);
            } else {
                Kokkos::deep_copy(exec, HostCounts(cool_native_count_host, COOLING_NATIVE_COUNT_WORDS),
                                  DeviceCounts(cool_native_count, COOLING_NATIVE_COUNT_WORDS));
                if(abandon.count) {Kokkos::deep_copy(exec, HostCount(cool_abandon_count_host), DeviceCount(abandon.count));}
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
                if(cr_abandon.count) {Kokkos::deep_copy(exec, HostCount(cool_cr_abandon_count_host), DeviceCount(cr_abandon.count));}
#endif
            }
        }
        cool_native_end_recorded = cool_native_end.record(exec) == 0;
        if(!cool_native_end_recorded) {cooling_native_submit_failure("cooling: failed to record completion event");}
    } catch(const std::exception &e) {
        cooling_native_submit_failure(e.what());
    }
    device_end(phase);
}

#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY) && !defined(COOL_GRACKLE) && !defined(CHIMES)
/* OTH-08 + OTH-10: O(N_active) scoped host-DRAM acquire/solve/scatter for small-N host
 * cooling and GPU abandon replay on discrete-HBM GPU builds (!host_coherent).
 * Filters eligible active gas cells on device from active.ids, gathers only the eligible
 * rows (~51 cells on M13) into pinned host DRAM, runs thermal/H2 + spectral CR + EOS
 * completely in CPU DRAM/L1/L2 cache against CoolTablesHost, and scatters back on device
 * so canonical HBM P[]/CellP[] pages never XNACK-migrate to host DRAM. */
static constexpr int COOL_SCOPED_MAX_CAP = COOLING_NATIVE_SMALL_LIMIT;

struct CoolScopedStage {
    int                  *d_mask;      int mask_cap;
    int                  *d_ids;       int id_cap;
    int                  *d_cnt;
    int                  *h_cnt;
    struct particle_data *d_p;
    struct gas_cell_data *d_c;
    struct particle_data *h_p;
    struct gas_cell_data *h_c;
    int                   row_cap;
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
    int                  *h_ids;
#endif
    GizmoGpuEvent         scatter_event;
    bool                  scatter_event_ready;
    bool                  scatter_pending;
    int                   scatter_n;
    unsigned long long calls;
    unsigned long long rows_sum;
    double             gather_s;
    double             thermal_s;
    double             cr_s;
    double             finish_s;
    double             scatter_s;
};
static CoolScopedStage g_cool_sc = {};

static void cooling_scoped_drain_scatter(void)
{
    if(!g_cool_sc.scatter_pending) {return;}
    const int n_done = g_cool_sc.scatter_n;
    if(g_cool_sc.scatter_event_ready && g_cool_sc.scatter_event.query() == GIZMO_GPU_EVENT_COMPLETE) {
        g_cool_sc.scatter_pending = false;
        g_cool_sc.scatter_n = 0;
        if(gizmo_gpu_check_last_error("cool_sc_scatter", n_done, 0) != 0) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "cooling_scoped_drain_scatter: async scatter execution fault after cooling stop poll",
                __FILE__, __LINE__, __FUNCTION__);
        }
        return;
    }
    try {
        Kokkos::DefaultExecutionSpace().fence("cool_sc_scatter_drain");
    } catch(const std::exception &) {
        gizmo_fatal_hard_exit_reviewed(90009003, "cooling_scoped_drain_scatter: fence failed",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    g_cool_sc.scatter_pending = false;
    g_cool_sc.scatter_n = 0;
    if(gizmo_gpu_check_last_error("cool_sc_scatter", n_done, 0) != 0) {
        gizmo_fatal_hard_exit_reviewed(90009003,
            "cooling_scoped_drain_scatter: async scatter execution fault after cooling stop poll",
            __FILE__, __LINE__, __FUNCTION__);
    }
}

static void cooling_scoped_stage_release(void)
{
    cooling_scoped_drain_scatter();
    if(g_cool_sc.scatter_event_ready) {g_cool_sc.scatter_event.destroy(); g_cool_sc.scatter_event_ready = false;}
    if(g_cool_sc.d_mask) {gizmo_gpu_free_device_unfenced(g_cool_sc.d_mask); g_cool_sc.d_mask = nullptr; g_cool_sc.mask_cap = 0;}
    if(g_cool_sc.d_ids)  {gizmo_gpu_free_device_unfenced(g_cool_sc.d_ids);  g_cool_sc.d_ids = nullptr;  g_cool_sc.id_cap = 0;}
    if(g_cool_sc.d_cnt)  {gizmo_gpu_free_device_unfenced(g_cool_sc.d_cnt);  g_cool_sc.d_cnt = nullptr;}
    if(g_cool_sc.h_cnt)  {gizmo_gpu_free_pinned_host(g_cool_sc.h_cnt);      g_cool_sc.h_cnt = nullptr;}
    if(g_cool_sc.d_p)    {gizmo_gpu_free_device_unfenced(g_cool_sc.d_p);    g_cool_sc.d_p = nullptr;}
    if(g_cool_sc.d_c)    {gizmo_gpu_free_device_unfenced(g_cool_sc.d_c);    g_cool_sc.d_c = nullptr;}
    if(g_cool_sc.h_p)    {gizmo_gpu_free_pinned_host(g_cool_sc.h_p);        g_cool_sc.h_p = nullptr;}
    if(g_cool_sc.h_c)    {gizmo_gpu_free_pinned_host(g_cool_sc.h_c);        g_cool_sc.h_c = nullptr;}
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
    if(g_cool_sc.h_ids)  {gizmo_gpu_free_pinned_host(g_cool_sc.h_ids);      g_cool_sc.h_ids = nullptr;}
#endif
    g_cool_sc.row_cap = 0;
}

static bool cooling_scoped_reserve_scan(int active_n)
{
    if(active_n <= 0) {return false;}
    if(!g_cool_sc.d_cnt) {
        g_cool_sc.d_cnt = (int *)gizmo_gpu_alloc_device(sizeof(int), "cool_sc_cnt");
        if(!g_cool_sc.d_cnt) {return false;}
    }
    if(!g_cool_sc.h_cnt) {
        g_cool_sc.h_cnt = (int *)gizmo_gpu_alloc_pinned_host(sizeof(int), "cool_sc_hcnt");
        if(!g_cool_sc.h_cnt) {return false;}
    }
    if(g_cool_sc.mask_cap < active_n) {
        int cap = 256;
        while(cap < active_n && cap < (1 << 20)) {cap *= 2;}
        if(cap < active_n) {cap = active_n;}
        int *nm = (int *)gizmo_gpu_alloc_device((size_t)cap * sizeof(int), "cool_sc_mask");
        if(!nm && cap != active_n) {
            cap = active_n;
            nm = (int *)gizmo_gpu_alloc_device((size_t)cap * sizeof(int), "cool_sc_mask");
        }
        if(!nm) {return false;}
        cooling_scoped_drain_scatter();
        if(g_cool_sc.d_mask) {gizmo_gpu_free_device_unfenced(g_cool_sc.d_mask);}
        g_cool_sc.d_mask = nm;
        g_cool_sc.mask_cap = cap;
    }
    if(g_cool_sc.id_cap < active_n) {
        int cap = 256;
        while(cap < active_n && cap < (1 << 20)) {cap *= 2;}
        if(cap < active_n) {cap = active_n;}
        int *ni = (int *)gizmo_gpu_alloc_device((size_t)cap * sizeof(int), "cool_sc_ids");
        if(!ni && cap != active_n) {
            cap = active_n;
            ni = (int *)gizmo_gpu_alloc_device((size_t)cap * sizeof(int), "cool_sc_ids");
        }
        if(!ni) {return false;}
        cooling_scoped_drain_scatter();
        if(g_cool_sc.d_ids) {gizmo_gpu_free_device_unfenced(g_cool_sc.d_ids);}
        g_cool_sc.d_ids = ni;
        g_cool_sc.id_cap = cap;
    }
    return true;
}

static bool cooling_scoped_reserve_rows(int need_rows)
{
    if(need_rows <= 0 || need_rows > COOL_SCOPED_MAX_CAP) {return false;}
    if(g_cool_sc.row_cap >= need_rows) {return true;}
    int cap = 128;
    while(cap < need_rows && cap < COOL_SCOPED_MAX_CAP) {cap *= 2;}
    if(cap > COOL_SCOPED_MAX_CAP) {cap = COOL_SCOPED_MAX_CAP;}
    if(cap < need_rows) {cap = need_rows;}
    const size_t p_bytes = (size_t)cap * sizeof(struct particle_data);
    const size_t c_bytes = (size_t)cap * sizeof(struct gas_cell_data);
    if(!gizmo_device_has_room(p_bytes + c_bytes, 0.5)) {
        cap = need_rows;
        const size_t p2 = (size_t)cap * sizeof(struct particle_data);
        const size_t c2 = (size_t)cap * sizeof(struct gas_cell_data);
        if(!gizmo_device_has_room(p2 + c2, 0.5)) {return false;}
    }
    const size_t pb = (size_t)cap * sizeof(struct particle_data);
    const size_t cb = (size_t)cap * sizeof(struct gas_cell_data);
    auto *ndp = (struct particle_data *)gizmo_gpu_alloc_device(pb, "cool_sc_dp");
    auto *ndc = ndp ? (struct gas_cell_data *)gizmo_gpu_alloc_device(cb, "cool_sc_dc") : nullptr;
    auto *nhp = ndc ? (struct particle_data *)gizmo_gpu_alloc_pinned_host(pb, "cool_sc_hp") : nullptr;
    auto *nhc = nhp ? (struct gas_cell_data *)gizmo_gpu_alloc_pinned_host(cb, "cool_sc_hc") : nullptr;
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
    int *nhi = nhc ? (int *)gizmo_gpu_alloc_pinned_host((size_t)cap * sizeof(int), "cool_sc_hids") : nullptr;
    const bool ok = (nhi != nullptr);
#else
    const bool ok = (nhc != nullptr);
#endif
    if(!ok) {
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
        if(nhi) {gizmo_gpu_free_pinned_host(nhi);}
#endif
        if(nhc) {gizmo_gpu_free_pinned_host(nhc);}
        if(nhp) {gizmo_gpu_free_pinned_host(nhp);}
        if(ndc) {gizmo_gpu_free_device_unfenced(ndc);}
        if(ndp) {gizmo_gpu_free_device_unfenced(ndp);}
        return false;
    }
    cooling_scoped_drain_scatter();
    if(g_cool_sc.d_p) {gizmo_gpu_free_device_unfenced(g_cool_sc.d_p);}
    if(g_cool_sc.d_c) {gizmo_gpu_free_device_unfenced(g_cool_sc.d_c);}
    if(g_cool_sc.h_p) {gizmo_gpu_free_pinned_host(g_cool_sc.h_p);}
    if(g_cool_sc.h_c) {gizmo_gpu_free_pinned_host(g_cool_sc.h_c);}
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
    if(g_cool_sc.h_ids) {gizmo_gpu_free_pinned_host(g_cool_sc.h_ids);}
    g_cool_sc.h_ids = nhi;
#endif
    g_cool_sc.d_p = ndp;
    g_cool_sc.d_c = ndc;
    g_cool_sc.h_p = nhp;
    g_cool_sc.h_c = nhc;
    g_cool_sc.row_cap = cap;
    return true;
}

static bool cooling_scoped_replay_rows(const int *orig_ids, int count, CoolingReentry *reentries, bool do_thermal);
#endif

#ifdef GALSF_FB_FIRE_RT_LONGRANGE
static unsigned char *g_selfshield_frz_pin = nullptr;
static unsigned char *g_selfshield_frz_dev = nullptr;
static size_t g_selfshield_frz_cap = 0;
static void *g_selfshield_done_event = nullptr;
static bool g_selfshield_done_event_recorded = false;
static int g_selfshield_pending_count = 0;

void selfshield_finish_async(void)
{
    if(g_selfshield_pending_count <= 0) {return;}
    const bool done = g_selfshield_done_event_recorded && g_selfshield_done_event
        && gizmo_gpu_stream_event_query(g_selfshield_done_event) == 1;
    g_selfshield_done_event_recorded = false;
    if(!done)
    {
        try {Kokkos::DefaultExecutionSpace().fence("selfshield_uv_flux_drain");}
        catch(...)
        {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "selfshield_finish_async: drain fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
    }
    if(gizmo_gpu_check_last_error("selfshield_uv_flux", g_selfshield_pending_count, 0))
    {
        gizmo_request_controlled_stop(7711, "selfshield_local_incident_uv_flux: device kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
    g_selfshield_pending_count = 0;
}

static void selfshield_gpu_buffers_release(void)
{
    selfshield_finish_async();
    if(g_selfshield_done_event) {gizmo_gpu_stream_event_destroy(g_selfshield_done_event); g_selfshield_done_event = nullptr;}
    if(g_selfshield_frz_dev) {gizmo_gpu_free_device_unfenced(g_selfshield_frz_dev); g_selfshield_frz_dev = nullptr;}
    if(g_selfshield_frz_pin) {gizmo_gpu_free_pinned_host(g_selfshield_frz_pin); g_selfshield_frz_pin = nullptr;}
    g_selfshield_frz_cap = 0;
}
#endif

static void cooling_gpu_buffers_release(void)
{
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
    selfshield_gpu_buffers_release();
#endif
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY) && !defined(COOL_GRACKLE) && !defined(CHIMES)
    cooling_scoped_stage_release();
#endif
#if !defined(CHIMES)
    cooling_tables_free_host();
#endif
    cool_native_start.destroy();
    cool_native_end.destroy();
    if(cool_native_mask) {gizmo_gpu_free_device_unfenced(cool_native_mask);}
    gizmo_gpu_free_device_unfenced(cool_native_ids);
    if(cool_native_count) {gizmo_gpu_free_device_unfenced(cool_native_count);}
    if(cool_native_count_host) {gizmo_gpu_free_pinned_host(cool_native_count_host);}
    if(cool_abandon_records) {gizmo_gpu_free_device_unfenced(cool_abandon_records);}
    if(cool_abandon_count) {gizmo_gpu_free_device_unfenced(cool_abandon_count);}
    if(cool_abandon_count_host) {gizmo_gpu_free_pinned_host(cool_abandon_count_host);}
    if(cool_stiff_records) {gizmo_gpu_free_device_unfenced(cool_stiff_records); cool_stiff_records = nullptr;}
    if(cool_stiff_jslots) {gizmo_gpu_free_device_unfenced(cool_stiff_jslots); cool_stiff_jslots = nullptr;}
    if(cool_stiff_count) {gizmo_gpu_free_device_unfenced(cool_stiff_count); cool_stiff_count = nullptr;}
    cool_stiff_ready = false;
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
    if(cool_cr_abandon.ids) {gizmo_gpu_free_device_unfenced(cool_cr_abandon.ids);}
    if(cool_cr_abandon.count) {gizmo_gpu_free_device_unfenced(cool_cr_abandon.count);}
    if(cool_cr_abandon_count_host) {
        gizmo_gpu_free_pinned_host(cool_cr_abandon_count_host);
        gizmo_mem_account_add(GIZMO_MEM_PINNED_HOST, -static_cast<long long>(sizeof(int)));
    }
#endif
#if COOLING_COMPACT_STAGING_SUPPORTED
    cooling_compact_pool_release();
#endif
    if(g_cool_map_buf)   {gizmo_gpu_free_device_unfenced(g_cool_map_buf); g_cool_map_buf = NULL; g_cool_map_cap = 0;}
    if(g_cool_bkt_map)   {gizmo_gpu_free_device_unfenced(g_cool_bkt_map); g_cool_bkt_map = nullptr; g_cool_bkt_cap = 0;}
#if COOLING_SPLIT_MOLEC_SUPPORTED
    if(g_cool_final_states) {gizmo_gpu_free_device_unfenced(g_cool_final_states); g_cool_final_states = nullptr; g_cool_final_states_cap = 0;}
#endif
    if(g_cool_bkt_hist)  {gizmo_gpu_free_device_unfenced(g_cool_bkt_hist); g_cool_bkt_hist = nullptr;}
    if(g_cool_idx_pin)   {gizmo_gpu_free_pinned_host(g_cool_idx_pin); g_cool_idx_pin = NULL; g_cool_idx_pin_cap = 0;}
    std::vector<int>().swap(g_cool_host_indices);
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES) && !defined(KOKKOS_ENABLE_HIP)
    if(g_cr_bucket_map)  {gizmo_gpu_free_device(g_cr_bucket_map);  g_cr_bucket_map = NULL; g_cr_bucket_cap = 0;}
    if(g_cr_bucket_cnt)  {gizmo_gpu_free_device(g_cr_bucket_cnt);  g_cr_bucket_cnt = NULL;}
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    if(g_cool_dtime_buf) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_cool_dtime_buf); g_cool_dtime_buf = NULL; g_cool_dtime_cap = 0;}
#endif
}
#endif

void cooling_poll_device(void)
{
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
    if(!cool_native_pending) {return;}
    bool completed = false;
    bool drained = false;
    if(cool_native_end_recorded) {
        completed = cool_native_end.synchronize() == 0;
        drained = completed;
        if(!drained) {
            try {
                Kokkos::DefaultExecutionSpace().fence("cool_native_sync_recovery");
                drained = true;
            } catch(const std::exception &) {}
        }
    } else {
        try {
            Kokkos::DefaultExecutionSpace().fence("cool_native_failed_submission");
            drained = true;
        } catch(const std::exception &) {}
    }
    if(!drained) {
        gizmo_fatal_hard_exit_reviewed(90009003, "cooling: device queue did not drain during poll",
                                       __FILE__, __LINE__, __FUNCTION__);
    }
    const char *tag = cool_native_solve ? "cooling_native" : "cool_subcycle_zero_dtu";
    const int error = gizmo_gpu_check_last_error(tag, cool_native_pending);
    if(!error) {
        if(cool_native_submit_error[0] || !completed) {
            gizmo_request_controlled_stop(90009001, cool_native_submit_error[0] ?
                                           cool_native_submit_error : "cooling: asynchronous device failure",
                                           __FILE__, __LINE__, __FUNCTION__);
        } else if(cool_native_solve) {
            cool_rank_totals.cool_act_cells_cum += *cool_native_count_host;
            const double elapsed = GizmoGpuEvent::elapsed_seconds(cool_native_start, cool_native_end);
            if(elapsed >= 0) {
                gizmo_particle_storage_note_consumer_time(1, elapsed);
                cool_rank_totals.cool_gpu_s_cum += elapsed;
                cool_rank_totals.cool_total_s_cum += elapsed;
            }
            /* Cells whose device solve ran past its budget: their tails were skipped, nothing of the solve was committed. */
            static long long tail_calls = 0, tail_abandoned = 0, tail_overflow = 0, tail_elig = 0;
            static int tail_max = 0;
            static double tail_pass2_s = 0.;
            static std::vector<CoolingReentry> abandoned;
            const int elig_now = cool_native_count_host ? *cool_native_count_host : 0;
            const int queued = cool_abandon_count_host ? *cool_abandon_count_host : 0;
#ifdef OTH_P0_SCOREBOARD
            int queued_cr_sample = 0;
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
            if(cool_cr_abandon_count_host) {queued_cr_sample = *cool_cr_abandon_count_host;}
#endif
            cooling_record_native_band(elig_now, elapsed, queued, queued_cr_sample);
#endif
            const int n_ab = std::min(queued, COOLING_ABANDON_CAPACITY);
            if(n_ab > 0) {
                const double t0 = my_second();
                try {
                    abandoned.resize(n_ab);
                    if(gizmo_gpu_copy_from_device_staged(abandoned.data(), cool_abandon_records, size_t(n_ab) * sizeof(CoolingReentry))) {
                        cooling_resume_abandoned(abandoned.data(), n_ab);
                    } else {
                        gizmo_request_controlled_stop(90009001, "cooling: abandoned-solve copy failed", __FILE__, __LINE__, __FUNCTION__);
                    }
                } catch(const std::bad_alloc &) {
                    gizmo_request_controlled_stop(90009001, "cooling: abandoned-solve host buffer allocation failed", __FILE__, __LINE__, __FUNCTION__);
                }
                const double dt_pass2 = timediff(t0, my_second());
                tail_pass2_s += dt_pass2;
                cool_rank_totals.cool_pass2_s_cum += dt_pass2;
                if(dt_pass2 > cool_rank_totals.cool_pass2_s_max_call) {
                    cool_rank_totals.cool_pass2_s_max_call = dt_pass2;
                }
                cool_rank_totals.cool_total_s_cum += dt_pass2;
            }
            static long long cr_abandoned = 0, cr_overflow = 0;
            static double tail_cr_s = 0.;
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
            const int cr_queued = cool_cr_abandon_count_host ? *cool_cr_abandon_count_host : 0;
            const int n_cr = std::min(cr_queued, cool_cr_abandon.capacity);
            if(n_cr > 0) {
                const double t0 = my_second();
                try {
                    static std::vector<int> cr_ids;
                    cr_ids.resize(n_cr);
                    if(gizmo_gpu_copy_from_device_staged(cr_ids.data(), cool_cr_abandon.ids, size_t(n_cr) * sizeof(int))) {
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY) && !defined(COOL_GRACKLE) && !defined(CHIMES)
                        const bool staged_cr = (cooling_native_storage() && !gizmo_gpu_memory_is_host_coherent()
                                                && cooling_scoped_replay_rows(cr_ids.data(), n_cr, nullptr, false));
                        if(!staged_cr)
#endif
                        {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_cr > 1)
#endif
                            for(int r = 0; r < n_cr; ++r) {
                                if(gizmo_controlled_stop_local_reason()) {continue;}
                                const int i = cr_ids[r];
                                cooling_apply_cr_losses(i, P, CellP);
                                cooling_finish_cell_on_host(i);
                            }
                        }
                    } else {
                        gizmo_request_controlled_stop(90009001, "cooling: abandoned CR copy failed", __FILE__, __LINE__, __FUNCTION__);
                    }
                } catch(const std::bad_alloc &) {
                    gizmo_request_controlled_stop(90009001, "cooling: abandoned CR host buffer allocation failed", __FILE__, __LINE__, __FUNCTION__);
                }
                const double replay_s = timediff(t0, my_second());
                tail_cr_s += replay_s;
                cool_cr_replay_s_cum += replay_s;
                cool_rank_totals.cool_total_s_cum += replay_s;
            }
            cr_abandoned += n_cr;
            cr_overflow += cr_queued - n_cr;
            cool_cr_ab_queued_cum += n_cr;
            cool_cr_ab_ovf_cum += cr_queued - n_cr;
#endif
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
            if(elig_now > 0) {host_walk_shadow_update_device_indices(cool_native_ids, elig_now);}
#endif
            cool_ab_elig_cum += elig_now;
            cool_ab_queued_cum += n_ab;
            cool_ab_ovf_cum += queued - n_ab;
            tail_elig += elig_now;
            tail_abandoned += n_ab;
            tail_overflow += queued - n_ab;
            tail_max = std::max(tail_max, n_ab);
            if(ThisTask == 0 && ++tail_calls % 100 == 0) {
                const double ab_frac = (tail_elig > 0) ? ((double)tail_abandoned / (double)tail_elig) : 0.;
                printf("..cool_tail (rank0, calls=%lld) elig=%lld n_ab_sum=%lld frac=%.3e n_ab_max=%d pass2_s=%.6f cr_replay_s=%.6f ab_overflow=%lld thermal_abandoned=%lld cr_abandoned=%lld cr_overflow=%lld\n",
                       tail_calls, tail_elig, tail_abandoned, ab_frac, tail_max, tail_pass2_s, tail_cr_s, tail_overflow,
                       tail_abandoned, cr_abandoned, cr_overflow);
            }
        }
    }
    cool_native_pending = 0;
    cooling_trim_oversized_idx_buffers();
    cool_native_submit_error[0] = '\0';
#endif
}

#if defined(TRANSPORT_SUBCYCLE_COOLING)
void cooling_subcycle_finish(void)
{
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
#ifndef COOLING_OPERATOR_SPLIT
    if(cooling_native_storage()) {
        StepActiveDeviceView active;
        if(!step_borrow_active_device(active)) {
            gizmo_request_controlled_stop(7726, "cooling finish: missing native active publication", __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        if(!active.count) {return;}
        if(cool_native_pending) {
            cooling_native_submit_failure("cooling finish: solve still awaits its stop poll");
            return;
        }
        using namespace particle_arena;
        auto phase = device_begin(fields(FG_GEOM) | fields(FG_THERM_COOL), fields(FG_HYDRO_ACCUM), "cool_subcycle_zero_dtu");
        const auto *kp = phase.p;
        auto *kc = phase.cell;
        const int *ids = active.ids;
        const Kokkos::DefaultExecutionSpace exec;
        cool_native_pending = active.count;
        cool_native_solve = false;
        cool_native_end_recorded = false;
        try {
            Kokkos::parallel_for("cool_subcycle_zero_dtu", Kokkos::RangePolicy<>(exec, 0, active.count),
                                 KOKKOS_LAMBDA(int k) {
                const int i = ids[k];
                if(kp[i].Type == 0 && kp[i].Mass > 0 && kc[i].CoolingIsOperatorSplitThisTimestep == 0) {
                    kc[i].DtInternalEnergy = 0;
                }
            });
            char error[512];
            if(!peek_gpu_launch_error("cool_subcycle_zero_dtu", error, sizeof(error), nullptr)) {
                cooling_native_submit_failure(error);
            }
            // A nonempty solve may never have run on this rank.
            if(!cool_native_events_ready) {
                cool_native_events_ready = !cool_native_start.create_timed() && !cool_native_end.create_timed();
            }
            cool_native_end_recorded = cool_native_events_ready && !cool_native_end.record(exec);
            if(!cool_native_end_recorded) {cooling_native_submit_failure("cooling finish: failed to record completion event");}
        } catch(const std::exception &e) {
            cooling_native_submit_failure(e.what());
        }
        device_end(phase);
        return;
    }
#endif
#endif
#ifndef COOLING_OPERATOR_SPLIT
    step_materialize_active();
    const int n_all = (int) ActiveParticleList.size();
    if(n_all > 0) {
        const int *act = ActiveParticleList.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_all))
#endif
        for(int a = 0; a < n_all; a++) {
            const int idx = act[a];
            if(P[idx].Type == 0 && P[idx].Mass > 0 && CellP[idx].CoolingIsOperatorSplitThisTimestep == 0) {
                CellP[idx].DtInternalEnergy = 0;
            }
        }
    }
#endif /* !COOLING_OPERATOR_SPLIT */
}
#endif /* TRANSPORT_SUBCYCLE_COOLING */

/* The owner-side EOS, shock and dust updates that follow a host solve of cell i. */
static void cooling_finish_cell_on_host_at(int i, struct particle_data *pp, struct gas_cell_data *cell)
{
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    cr_shock_finish_cooling(i, pp, cell);
#endif
    refresh_eos_and_project_at(i, pp, cell, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    double dtime = get_particle_timestep_in_physical(i, pp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
    dtime *= All.Transport_Subcycle_dt_fraction; /* cooling is called N times in the subcycle loop, each with dt/N */
#endif
    if((dtime>0)&&(cell[i].Mass>0)&&(pp[i].Type==0)) {finish_cooling_host_deferred_dust_updates(i, dtime, pp, cell);}
#endif
}

static void cooling_finish_cell_on_host(int i)
{
    cooling_finish_cell_on_host_at(i, P, CellP);
}

#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY) && !defined(COOL_GRACKLE) && !defined(CHIMES)
static bool cooling_scoped_replay_rows(const int *orig_ids, int count, CoolingReentry *reentries, bool do_thermal)
{
    if(count <= 0 || count > COOL_SCOPED_MAX_CAP || !orig_ids) {return false;}
    cooling_scoped_drain_scatter();
    if(!cooling_scoped_reserve_scan(count) || !cooling_scoped_reserve_rows(count)) {return false;}
    cooling_tables_sync_host_scalars();
    using namespace particle_arena;
    constexpr FieldMask all_fields = fields(FG_COLD_ALL);
    using DevIds  = Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using HostIds = Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DevP    = Kokkos::View<struct particle_data*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DevC    = Kokkos::View<struct gas_cell_data*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinP    = Kokkos::View<struct particle_data*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinC    = Kokkos::View<struct gas_cell_data*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const Kokkos::DefaultExecutionSpace exec;
    bool gather_ok = false;
    {
        auto phase = device_begin(all_fields, 0, "cool_scoped_replay_gather");
        const auto *kp = phase.p;
        const auto *kc = phase.cell;
        int *d_ids = g_cool_sc.d_ids;
        auto *d_p  = g_cool_sc.d_p;
        auto *d_c  = g_cool_sc.d_c;
        try {
            Kokkos::deep_copy(exec, DevIds(d_ids, (size_t)count), HostIds(orig_ids, (size_t)count));
            Kokkos::parallel_for("cool_sc_rep_gather", Kokkos::RangePolicy<>(exec, 0, count),
                KOKKOS_LAMBDA(const int r) {
                    const int i = d_ids[r];
                    d_p[r] = kp[i];
                    d_c[r] = kc[i];
                });
            Kokkos::deep_copy(exec, PinP(g_cool_sc.h_p, (size_t)count), DevP(d_p, (size_t)count));
            Kokkos::deep_copy(exec, PinC(g_cool_sc.h_c, (size_t)count), DevC(d_c, (size_t)count));
            exec.fence("cool_sc_rep_gather");
            g_cool_sc.scatter_pending = false;
            gather_ok = !gizmo_gpu_check_last_error("cool_sc_rep_gather", count);
        } catch(const std::exception &) {
            try { exec.fence("cool_sc_rep_gather_rec"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "cooling_scoped_replay_rows: gather recovery fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            gather_ok = false;
        }
        device_end(phase);
    }
    if(!gather_ok) {return false;}

    auto *hp = g_cool_sc.h_p;
    auto *hc = g_cool_sc.h_c;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(count > 1)
#endif
    for(int r = 0; r < count; ++r) {
        if(gizmo_controlled_stop_local_reason()) {continue;}
        if(do_thermal) {
            CoolingReentry entry = reentries[r];
            entry.i = r;
            if(cooling_particle_solve(entry, hp, hc, CoolingAbandonQueue()) == 0 && !gizmo_controlled_stop_local_reason()) {
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
                cooling_apply_cr_losses(r, hp, hc);
#endif
                cooling_finish_cell_on_host_at(r, hp, hc);
            }
        } else {
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
            cooling_apply_cr_losses(r, hp, hc);
#endif
            cooling_finish_cell_on_host_at(r, hp, hc);
        }
    }

    {
        auto phase = device_begin(0, all_fields, "cool_scoped_replay_scatter");
        auto *kp = phase.p;
        auto *kc = phase.cell;
        const int *d_ids = g_cool_sc.d_ids;
        auto *d_p  = g_cool_sc.d_p;
        auto *d_c  = g_cool_sc.d_c;
        try {
            Kokkos::deep_copy(exec, DevP(d_p, (size_t)count), PinP(hp, (size_t)count));
            Kokkos::deep_copy(exec, DevC(d_c, (size_t)count), PinC(hc, (size_t)count));
            Kokkos::parallel_for("cool_sc_rep_scatter", Kokkos::RangePolicy<>(exec, 0, count),
                KOKKOS_LAMBDA(const int r) {
                    const int i = d_ids[r];
                    kp[i] = d_p[r];
                    kc[i] = d_c[r];
                });
            exec.fence("cool_sc_rep_scatter");
            (void) gizmo_gpu_check_last_error("cool_sc_rep_scatter", count);
        } catch(const std::exception &) {
            try { exec.fence("cool_sc_rep_scatter_rec"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "cooling_scoped_replay_rows: scatter recovery fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, "cooling_scoped_replay_rows: scatter failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        device_end(phase);
    }
    return true;
}

static bool cooling_scoped_host_solve_native(const StepActiveDeviceView &active, long long active_gas_est, double enter)
{
    if(active.count <= 0) {return true;}
    /* Reserve row capacity BEFORE cool_sc_elig mutates delayed-cooling IR cells so a
     * capacity/OOM refusal declines cleanly pre-write with zero partial state mutation. */
    if(active_gas_est > COOL_SCOPED_MAX_CAP) {return false;}
    cooling_scoped_drain_scatter();
#if defined(GALSF_FB_TURNOFF_COOLING) && defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
    // Eligibility can fold IR heat. Reserve the true upper bound before any cell changes.
    if(active.count > COOL_SCOPED_MAX_CAP) {return false;}
    const int reserve_rows = active.count;
#else
    const int reserve_rows = std::min(active.count, std::max(1, (int)active_gas_est));
#endif
    if(!cooling_scoped_reserve_scan(active.count) || !cooling_scoped_reserve_rows(reserve_rows)) {return false;}
    cooling_tables_sync_host_scalars();
    GIZMO_GPU_ENSURE_ALL_FRESH();

    using namespace particle_arena;
    constexpr FieldMask all_fields = fields(FG_COLD_ALL);
    using DevCnt = Kokkos::View<int, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinCnt = Kokkos::View<int, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DevP   = Kokkos::View<struct particle_data*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using DevC   = Kokkos::View<struct gas_cell_data*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinP   = Kokkos::View<struct particle_data*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinC   = Kokkos::View<struct gas_cell_data*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    const double t0 = my_second();
    const Kokkos::DefaultExecutionSpace exec;
    const auto eos = eos_tables_view();
    (void) eos;
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
    /* Compute once before gather and reuse through scatter so gather D2H, scatter
     * sync, and host shadow update stay consistent across the entire solve. */
    const bool need_shadow_sync = (host_walk_shadow_is_populated() != 0);
#else
    const bool need_shadow_sync = false;
#endif
    int n_elig = 0;
    /* The count and the gathered prefix can share one fence. Only the CPU
     * solver needs the exact count. A larger-than-expected list reuses the
     * completed selection and gathers again after sizing the scratch. */
    const auto submit_gather = [&](int rows, const particle_data *kp, const gas_cell_data *kc) {
        const int *ids = g_cool_sc.d_ids;
        const int *count = g_cool_sc.d_cnt;
        auto *d_p = g_cool_sc.d_p;
        auto *d_c = g_cool_sc.d_c;
        Kokkos::parallel_for("cool_sc_gather", Kokkos::RangePolicy<>(exec, 0, rows),
            KOKKOS_LAMBDA(const int j) {
                if(j >= *count || gizmo_gpu_device_has_error()) {return;}
                const int i = ids[j];
                d_p[j] = kp[i];
                d_c[j] = kc[i];
            });
        Kokkos::deep_copy(exec, PinP(g_cool_sc.h_p, (size_t)rows), DevP(d_p, (size_t)rows));
        Kokkos::deep_copy(exec, PinC(g_cool_sc.h_c, (size_t)rows), DevC(d_c, (size_t)rows));
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
        if(need_shadow_sync) {
            using DevIds = Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using PinIds = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            Kokkos::deep_copy(exec, PinIds(g_cool_sc.h_ids, (size_t)rows), DevIds(ids, (size_t)rows));
        }
#endif
    };

    bool gather_ok = false;
    {
        auto phase = device_begin(0, all_fields, "cool_scoped_elig");
        auto *kp = phase.p;
        auto *kc = phase.cell;
        const int owned = NumPart;
        const int *ids = active.ids;
        int *mask = g_cool_sc.d_mask;
        int *packed_ids = g_cool_sc.d_ids;
        int *packed_cnt = g_cool_sc.d_cnt;
        auto *d_p = g_cool_sc.d_p;
        auto *d_c = g_cool_sc.d_c;
        constexpr int kFusedMaxActive = 512;
        try {
            if(!gizmo_gpu_default_space_is_host() && active.count <= kFusedMaxActive) {
                const int team_sz = (active.count <= 64) ? 64 : 256;
                using ScTeamPolicy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
                using ScTeamMem = ScTeamPolicy::member_type;
                const size_t shmem_b = (size_t)(team_sz + 1) * sizeof(int);
                const int act_n = active.count;
                Kokkos::parallel_for("cool_sc_elig_gather",
                    ScTeamPolicy(exec, 1, team_sz).set_scratch_size(0, Kokkos::PerTeam(shmem_b)),
                    KOKKOS_LAMBDA(const ScTeamMem &team) {
                        int *s_mem = (int *) team.team_shmem().get_shmem(shmem_b);
                        int *s_flag = s_mem;
                        int *s_tile_tot = s_mem + team_sz;
                        const int t = team.team_rank();
                        const int tsz = team.team_size();
                        int run_before = 0;
                        for(int base = 0; base < act_n; base += tsz) {
                            const int k = base + t;
                            int elig = 0;
                            int i = -1;
                            if(k < act_n) {
                                i = ids[k];
                                if(cooling_native_candidate(i, owned, kp, kc)) {
                                    bool ok_cell = true;
#ifdef GALSF_FB_TURNOFF_COOLING
                                    if(kc[i].DelayTimeCoolingSNe > 0) {
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
                                        kc[i].InternalEnergy += kc[i].InternalEnergy_FromIR_Pending;
                                        kc[i].InternalEnergyPred += kc[i].InternalEnergy_FromIR_Pending;
                                        kc[i].InternalEnergy_FromIR_Pending = 0;
                                        set_eos_pressure_impl(i, kp, kc, &eos);
#endif
                                        ok_cell = false;
                                    }
#endif
                                    if(ok_cell) {elig = 1;}
                                }
                            }
                            s_flag[t] = elig;
                            team.team_barrier();
                            const int tile_n = ((act_n - base) < tsz) ? (act_n - base) : tsz;
                            if(t == 0) {
                                int off = 0;
                                for(int j = 0; j < tile_n; j++) {
                                    const int f = s_flag[j];
                                    s_flag[j] = off;
                                    off += f;
                                }
                                *s_tile_tot = off;
                            }
                            team.team_barrier();
                            if(elig) {
                                const int slot = run_before + s_flag[t];
                                packed_ids[slot] = i;
                                if(slot < reserve_rows) {
                                    d_p[slot] = kp[i];
                                    d_c[slot] = kc[i];
                                }
                            }
                            run_before += *s_tile_tot;
                            team.team_barrier();
                        }
                        if(t == 0) {*packed_cnt = run_before;}
                    });
                Kokkos::deep_copy(exec, PinCnt(g_cool_sc.h_cnt), DevCnt(packed_cnt));
                Kokkos::deep_copy(exec, PinP(g_cool_sc.h_p, (size_t)reserve_rows), DevP(d_p, (size_t)reserve_rows));
                Kokkos::deep_copy(exec, PinC(g_cool_sc.h_c, (size_t)reserve_rows), DevC(d_c, (size_t)reserve_rows));
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
                if(need_shadow_sync) {
                    using DevIds = Kokkos::View<const int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    using PinIds = Kokkos::View<int*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    Kokkos::deep_copy(exec, PinIds(g_cool_sc.h_ids, (size_t)reserve_rows), DevIds(packed_ids, (size_t)reserve_rows));
                }
#endif
                exec.fence("cool_sc_gather");
                g_cool_sc.scatter_pending = false;
                gather_ok = !gizmo_gpu_check_last_error("cool_sc_gather", active.count);
                if(gather_ok) {n_elig = *g_cool_sc.h_cnt;}
            } else {
                Kokkos::parallel_scan("cool_sc_compact", Kokkos::RangePolicy<>(exec, 0, active.count),
                    KOKKOS_LAMBDA(const int k, int &count, bool final) {
                        const int i = ids[k];
                        int keep = 0;
                        if(cooling_native_candidate(i, owned, kp, kc)) {
#ifdef GALSF_FB_TURNOFF_COOLING
                            if(kc[i].DelayTimeCoolingSNe > 0) {
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
                                if(final) {
                                    kc[i].InternalEnergy += kc[i].InternalEnergy_FromIR_Pending;
                                    kc[i].InternalEnergyPred += kc[i].InternalEnergy_FromIR_Pending;
                                    kc[i].InternalEnergy_FromIR_Pending = 0;
                                    set_eos_pressure_impl(i, kp, kc, &eos);
                                }
#endif
                            } else {
                                keep = 1;
                            }
#else
                            keep = 1;
#endif
                        }
                        if(final && keep) {packed_ids[count] = i;}
                        count += keep;
                        if(final && k == active.count - 1) {*packed_cnt = count;}
                    });
                (void)mask;
                Kokkos::deep_copy(exec, PinCnt(g_cool_sc.h_cnt), DevCnt(packed_cnt));
                submit_gather(reserve_rows, kp, kc);
                exec.fence("cool_sc_gather");
                g_cool_sc.scatter_pending = false;
                gather_ok = !gizmo_gpu_check_last_error("cool_sc_gather", active.count);
                if(gather_ok) {n_elig = *g_cool_sc.h_cnt;}
            }
        } catch(const std::exception &) {
            try { exec.fence("cool_sc_gather_rec"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "cooling_scoped_host_solve_native: gather recovery fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            gather_ok = false;
        }
        device_end(phase);
    }
    if(!gather_ok) {
#if defined(GALSF_FB_TURNOFF_COOLING) && defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
        gizmo_request_controlled_stop(90009001, "cooling_scoped_host_solve_native: selection or gather failed after potential IR mutation",
                                      __FILE__, __LINE__, __FUNCTION__);
        return true;
#else
        return false;
#endif
    }
    if(n_elig == 0) {
        const double done_t = my_second();
        cool_rank_totals.cool_total_s_cum += timediff(enter, done_t);
        cool_rank_totals.pre_cool_s_cum   += timediff(cool_step_start, enter);
        return true;
    }
    if(n_elig > reserve_rows) {
        if(n_elig > COOL_SCOPED_MAX_CAP || !cooling_scoped_reserve_rows(n_elig)) {
#if defined(GALSF_FB_TURNOFF_COOLING) && defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
            gizmo_request_controlled_stop(90009001, "cooling_scoped_host_solve_native: row reserve failed after potential IR mutation",
                                          __FILE__, __LINE__, __FUNCTION__);
            return true;
#else
            return false;
#endif
        }
        auto phase = device_begin(all_fields, 0, "cool_scoped_gather");
        try {
            submit_gather(n_elig, phase.p, phase.cell);
            exec.fence("cool_sc_gather");
            gather_ok = !gizmo_gpu_check_last_error("cool_sc_gather", n_elig);
        } catch(const std::exception &) {
            try { exec.fence("cool_sc_gather_rec"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "cooling_scoped_host_solve_native: gather recovery fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            gather_ok = false;
        }
        device_end(phase);
        if(!gather_ok) {
#if defined(GALSF_FB_TURNOFF_COOLING) && defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
            gizmo_request_controlled_stop(90009001, "cooling_scoped_host_solve_native: gather failed after potential IR mutation",
                                          __FILE__, __LINE__, __FUNCTION__);
            return true;
#else
            return false;
#endif
        }
    }
    OTH_CONTROL_SITE(CoolingScopedHostFallback);

    const double t1 = my_second();
    auto *hp = g_cool_sc.h_p;
    auto *hc = g_cool_sc.h_c;
#ifdef _OPENMP
    const int eos_chunk = gizmo_omp_particle_chunk((long long) n_elig);
    const int cool_chunk =
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
        std::min(16, eos_chunk);
#else
        eos_chunk;
#endif
#pragma omp parallel for schedule(dynamic, cool_chunk)
#endif
    for(int j = 0; j < n_elig; ++j) {
        do_the_cooling_for_particle(j, hp, hc);
    }
    const double t2 = my_second();
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
#if defined(_OPENMP) && defined(CRFLUID_EVOLVE_SPECTRUM)
    std::vector<int> cr_order;
    if(n_elig >= 64 && omp_get_max_threads() > 1 && !gizmo_controlled_stop_local_reason()) {
        try {
            std::vector<unsigned char> work((size_t)n_elig);
            // Estimate from the cooled cell, which supplies Ne and the thermal state
            // to the ordered spectral solve. Bucket zero includes empty spectra.
#pragma omp parallel for schedule(static)
            for(int j = 0; j < n_elig; ++j) {
                double dtime = get_particle_timestep_in_physical(j, hp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
                dtime *= All.Transport_Subcycle_dt_fraction;
#endif
                const int bucket = 1 + CR_cooling_work_bucket(j, hc[j].Ne,
                    hc[j].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS,
                    dtime * UNIT_TIME_IN_CGS, hc);
                work[j] = (unsigned char)bucket;
            }
            int counts[5] = {};
            for(unsigned char bucket : work) {counts[bucket]++;}
            int starts[5] = {}, nonempty = 0;
            for(int b = 4; b >= 0; --b) {
                if(b < 4) {starts[b] = starts[b + 1] + counts[b + 1];}
                nonempty += counts[b] > 0;
            }
            if(nonempty > 1) {
                cr_order.resize((size_t)n_elig);
                for(int j = 0; j < n_elig; ++j) {cr_order[starts[work[j]]++] = j;}
            }
        } catch(const std::bad_alloc &) {
            cr_order.clear(); // original dynamic schedule
        }
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(n_elig > 1)
#endif
    for(int j = 0; j < n_elig; ++j) {
#if defined(_OPENMP) && defined(CRFLUID_EVOLVE_SPECTRUM)
        const int row = cr_order.empty() ? j : cr_order[j];
#else
        const int row = j;
#endif
        if(!gizmo_controlled_stop_local_reason()) {cooling_apply_cr_losses(row, hp, hc);}
    }
#endif
    const double t3 = my_second();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, eos_chunk) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_elig))
#endif
    for(int j = 0; j < n_elig; ++j) {
        cooling_finish_cell_on_host_at(j, hp, hc);
    }
    const double t4 = my_second();

    {
        auto phase = device_begin(0, all_fields, "cool_scoped_scatter");
        auto *kp = phase.p;
        auto *kc = phase.cell;
        const int *d_ids = g_cool_sc.d_ids;
        auto *d_p = g_cool_sc.d_p;
        auto *d_c = g_cool_sc.d_c;
        try {
            Kokkos::deep_copy(exec, DevP(d_p, (size_t)n_elig), PinP(hp, (size_t)n_elig));
            Kokkos::deep_copy(exec, DevC(d_c, (size_t)n_elig), PinC(hc, (size_t)n_elig));
            Kokkos::parallel_for("cool_sc_scatter", Kokkos::RangePolicy<>(exec, 0, n_elig),
                KOKKOS_LAMBDA(const int j) {
                    const int i = d_ids[j];
                    kp[i] = d_p[j];
                    kc[i] = d_c[j];
                });
            if(need_shadow_sync) {
                exec.fence("cool_sc_scatter");
                g_cool_sc.scatter_pending = false;
                g_cool_sc.scatter_n = 0;
                if(gizmo_gpu_check_last_error("cool_sc_scatter", n_elig, 0) != 0) {
                    gizmo_request_controlled_stop(90009001, "cooling_scoped_host_solve_native: scatter failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            } else {
                char sc_err[256];
                if(!peek_gpu_launch_error("cool_sc_scatter", sc_err, sizeof(sc_err), nullptr)) {
                    try { exec.fence("cool_sc_scatter_err"); } catch(...) {}
                    gizmo_request_controlled_stop(90009001, sc_err, __FILE__, __LINE__, __FUNCTION__);
                } else {
                    if(!g_cool_sc.scatter_event_ready) {
                        g_cool_sc.scatter_event_ready = (g_cool_sc.scatter_event.create() == 0);
                    }
                    if(g_cool_sc.scatter_event_ready && g_cool_sc.scatter_event.record(exec) == 0) {
                        g_cool_sc.scatter_pending = true;
                        g_cool_sc.scatter_n = n_elig;
                    } else {
                        exec.fence("cool_sc_scatter");
                        g_cool_sc.scatter_pending = false;
                        g_cool_sc.scatter_n = 0;
                        if(gizmo_gpu_check_last_error("cool_sc_scatter", n_elig, 0) != 0) {
                            gizmo_request_controlled_stop(90009001, "cooling_scoped_host_solve_native: scatter failed",
                                                          __FILE__, __LINE__, __FUNCTION__);
                        }
                    }
                }
            }
        } catch(const std::exception &) {
            try { exec.fence("cool_sc_scatter_rec"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "cooling_scoped_host_solve_native: scatter recovery fence failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, "cooling_scoped_host_solve_native: scatter failed",
                                          __FILE__, __LINE__, __FUNCTION__);
        }
        device_end(phase);
    }
    const double t5 = my_second();

    cool_rank_totals.cool_act_cells_cum += n_elig;
    cool_rank_totals.cool_host_s_cum    += timediff(t0, t5);
    cool_rank_totals.cool_total_s_cum   += timediff(enter, t5);
    cool_rank_totals.pre_cool_s_cum     += timediff(cool_step_start, enter);
    gizmo_particle_storage_note_consumer_time(0, timediff(t0, t5));
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
    if(need_shadow_sync && gizmo_controlled_stop_local_reason() == nullptr) {
        host_walk_shadow_update_indices(g_cool_sc.h_ids, n_elig);
    }
#endif

    g_cool_sc.calls++;
    g_cool_sc.rows_sum  += (unsigned long long) n_elig;
    g_cool_sc.gather_s  += timediff(t0, t1);
    g_cool_sc.thermal_s += timediff(t1, t2);
    g_cool_sc.cr_s      += timediff(t2, t3);
    g_cool_sc.finish_s  += timediff(t3, t4);
    g_cool_sc.scatter_s += timediff(t4, t5);
    if(ThisTask == 0 && (g_cool_sc.calls % 100ULL == 0ULL)) {
        printf("..cool_scoped (rank0, calls=%llu) rows=%llu gather_s=%.6f thermal_s=%.6f cr_s=%.6f finish_s=%.6f scatter_s=%.6f\n",
               g_cool_sc.calls, g_cool_sc.rows_sum, g_cool_sc.gather_s, g_cool_sc.thermal_s,
               g_cool_sc.cr_s, g_cool_sc.finish_s, g_cool_sc.scatter_s);
    }
    return true;
}
#endif

void cooling_scoped_finish_scatter(void)
{
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY) && !defined(COOL_GRACKLE) && !defined(CHIMES)
    cooling_scoped_drain_scatter();
#endif
}

#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
/* Finish on the host the device solves that stopped at their budget: the same solve, resumed from the queued record at the
   point the device left it, then the updates the device would have run after it. Only the queued rows are touched. */
static void cooling_resume_abandoned(const CoolingReentry *records, int count)
{
#if !defined(COOL_GRACKLE) && !defined(CHIMES)
    if(count > 0 && cooling_native_storage() && !gizmo_gpu_memory_is_host_coherent()) {
        int done = 0;
        bool all_ok = true;
        try {
            static std::vector<int> ab_ids;
            static std::vector<CoolingReentry> ab_re;
            while(done < count) {
                const int chunk = std::min(count - done, COOL_SCOPED_MAX_CAP);
                ab_ids.resize((size_t) chunk);
                ab_re.assign(records + done, records + done + chunk);
                for(int r = 0; r < chunk; ++r) {ab_ids[(size_t) r] = records[done + r].i;}
                if(!cooling_scoped_replay_rows(ab_ids.data(), chunk, ab_re.data(), true)) {
                    all_ok = false;
                    break;
                }
                done += chunk;
            }
        } catch(const std::bad_alloc &) {
            all_ok = false;
        }
        if(all_ok && done == count) {return;}
        /* Continue remaining unprocessed rows on host fallback only if a chunk failed. */
        records += done;
        count -= done;
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(count > 1)
#endif
    for(int r = 0; r < count; ++r) {
        if(gizmo_controlled_stop_local_reason()) {continue;}
        CoolingReentry entry = records[r];
        if(cooling_particle_solve(entry, P, CellP, CoolingAbandonQueue()) == 0 && !gizmo_controlled_stop_local_reason()) {
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
            cooling_apply_cr_losses(entry.i, P, CellP);
#endif
            cooling_finish_cell_on_host(entry.i);
        }
    }
}
#endif

void cooling_parent_routine(void)
{
    if(gizmo_controlled_stop_local_reason() != NULL) {return;}
    PRINT_STATUS("Cooling and Chemistry update");
#if !defined(CHIMES)
    cooling_tables_sync_host_scalars();
#endif
    const double enter = my_second();
    const int *active_ids = nullptr;
    size_t n_act_all = 0;
    bool native_cpu = false;
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
    static std::vector<int> native_cpu_ids;
#endif
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
    if(cooling_native_storage()) {
        StepActiveDeviceView active;
        if(!step_borrow_active_device(active)) {
            gizmo_request_controlled_stop(7726, "cooling: missing native active publication", __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        if(!active.count) {return;}
        long long active_gas_est = 0;
        for(int b = 0; b < TIMEBINS; ++b) {if(TimeBinActive[b]) {active_gas_est += TimeBinCountGas[b];}}
        /* Small active counts (<4096) stay on the scoped host route until
         * wavefront-compacted / low-latency GPU cooling closes OTH-02/OTH-08:
         * 1-64 row M13 calls hit ~14 ms/call on GPU vs <0.1 ms on host (6225852). */
        bool compact_small = false;
#if !defined(COOL_GRACKLE) && !defined(CHIMES)
        compact_small = active_gas_est < COOLING_NATIVE_SMALL_LIMIT;
#endif
        if(gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, active_gas_est)) {
            cooling_native_launch(active, active_gas_est, enter, compact_small);
            return;
        }
#if !defined(COOL_GRACKLE) && !defined(CHIMES)
        if(!gizmo_gpu_memory_is_host_coherent() && cooling_scoped_host_solve_native(active, active_gas_est, enter)) {
            return;
        }
#endif
        gpu_finish_second_halfstep_kick();
        OTH_CONTROL_SITE(CoolingNativeCpuFallback);
        try {
            native_cpu_ids.resize(active.count);
        } catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(7717, "cooling: small active ID allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        if(!gizmo_gpu_copy_from_device_staged(native_cpu_ids.data(), active.ids, active.count * sizeof(int))) {
            gizmo_request_controlled_stop(7717, "cooling: small active ID copy failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        active_ids = native_cpu_ids.data();
        n_act_all = active.count;
        native_cpu = true;
    }
#endif
    if(!native_cpu) {
        step_materialize_active();
        active_ids = ActiveParticleList.data();
        n_act_all = ActiveParticleList.size();
    }
    CoolingSplitTimer split_timer{ThisTask == 0, enter};
    /* Step 1: Determine indices of active gas particles eligible for cooling. */
    auto &cool_indices = g_cool_host_indices;
    cool_indices.clear();
    int N_active = 0;
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
    /* Keep the full GPU offload crossover (GPUElementOffloadMinCount, default 4096)
     * for cooling_parent_routine: lowering it to 256 on discrete HBM caused a 4.77x
     * (+70.77 s) regression on FIRE-3 m13h206_m3e5_F3cr small/medium steps where stiff
     * non-eq H2/low-T cooling with 256..4095 cells underfills MI250X CUs (<1 wave/CU)
     * and stalls wavefronts compared to multi-threaded CPU OpenMP. */
    auto cool_gpu_takes = [&](long long cnt) -> int {
        if(cnt <= 0) {return 0;}
        return gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, cnt) ? 1 : 0;
    };
#endif
#if defined(_OPENMP) && !defined(GALSF_FB_TURNOFF_COOLING)
    if(n_act_all >= 512) {
        const int nthr = omp_get_max_threads();
        static std::vector<size_t> thr_cnt;
        try {
            cool_indices.resize(n_act_all);
            thr_cnt.resize((size_t) nthr);
        } catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(7717, "cooling_parent_routine: failed to allocate cool_indices",
                                          __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        std::fill(thr_cnt.begin(), thr_cnt.end(), 0);
        int *ci_ptr = cool_indices.data();
        const int *act_ptr = active_ids;
#pragma omp parallel for schedule(static, 1) num_threads(nthr)
        for(int t = 0; t < nthr; t++) {
            const size_t b0 = (n_act_all * (size_t) t) / (size_t) nthr;
            const size_t b1 = (n_act_all * (size_t) (t + 1)) / (size_t) nthr;
            size_t w = 0;
            for(size_t k = b0; k < b1; k++) {
                const int i = act_ptr[k];
                if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
#ifdef EOS_TYPES_DEFAULTGAS_AND_SOLIDS
                if(eos_branch_of(CellP[i].CompositionType) != EOS_BRANCH_NONE) {continue;}
#endif
#ifdef GALSF_EFFECTIVE_EQS
                if((CellP[i].Density*All.cf_a3inv > All.PhysDensThresh) && ((All.ComovingIntegrationOn==0) || (CellP[i].Density>=All.OverDensThresh))) {continue;}
#endif
                ci_ptr[b0 + w++] = i;
            }
            thr_cnt[(size_t) t] = w;
        }
        size_t tot = 0;
        for(int t = 0; t < nthr; t++) {
            const size_t b0 = (n_act_all * (size_t) t) / (size_t) nthr;
            const size_t w = thr_cnt[(size_t) t];
            if(w > 0 && tot != b0) {
                memmove(ci_ptr + tot, ci_ptr + b0, w * sizeof(int));
            }
            tot += w;
        }
        cool_indices.resize(tot);
    } else
#endif
    {
        try {
            cool_indices.reserve(n_act_all);
        } catch(const std::bad_alloc &) {
            gizmo_request_controlled_stop(7717, "cooling_parent_routine: failed to reserve cool_indices",
                                          __FILE__, __LINE__, __FUNCTION__);
            return;
        }
        for(size_t k = 0; k < n_act_all; ++k)
        {
            const int i = active_ids[k];
            if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
#ifdef EOS_TYPES_DEFAULTGAS_AND_SOLIDS
            if(eos_branch_of(CellP[i].CompositionType) != EOS_BRANCH_NONE) {continue;} /* a solid material of a gas+solid build is not gas: no gas cooling or chemistry (its hydro work is applied in the kick) */
#endif
#ifdef GALSF_EFFECTIVE_EQS
            if((CellP[i].Density*All.cf_a3inv > All.PhysDensThresh) && ((All.ComovingIntegrationOn==0) || (CellP[i].Density>=All.OverDensThresh))) {continue;} /* no cooling for effective-eos star-forming particles */
#endif
#ifdef GALSF_FB_TURNOFF_COOLING
            if(CellP[i].DelayTimeCoolingSNe > 0) { /* no cooling for particles marked in delayed cooling */
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
                CellP[i].InternalEnergy += CellP[i].InternalEnergy_FromIR_Pending; CellP[i].InternalEnergyPred += CellP[i].InternalEnergy_FromIR_Pending; CellP[i].InternalEnergy_FromIR_Pending = 0; set_eos_pressure(i, P, CellP); /* with cooling off there is nothing to balance the absorbed IR against: heat the gas directly */
#endif
                continue;}
#endif
            cool_indices.push_back(i);
        }
    }
    N_active = (int) cool_indices.size();
    cool_rank_totals.cool_act_cells_cum += N_active;
    if(N_active == 0) {
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
        cooling_trim_oversized_idx_buffers();
#endif
        return;
    }
    const double t_cool_adapt0 = my_second();
    int cool_ran_on_gpu = 0;
#if !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
  if(!native_cpu && cool_gpu_takes((long long) N_active)) {
    split_timer.advance(CoolingSplitTimer::Gpu);
    cool_ran_on_gpu = 1;
    GIZMO_GPU_ENSURE_ALL_FRESH(); /* device cooling reads All mirrors; tiny-N CPU path reads host All directly */
    static const int GPU_COOL_STAGED_BATCH_LADDER[] = {131072, 65536, 32768};
    const int in_place = gizmo_particle_storage_device_reads_in_place();
    int cool_batch = in_place ? GPU_COOLING_IN_PLACE_BATCH_CELLS : GPU_COOL_STAGED_BATCH_LADDER[0];
    int batch_cap = (N_active < cool_batch) ? N_active : cool_batch;
    const Kokkos::DefaultExecutionSpace exec;
    const struct EosTableView eos_tables = eos_tables_view();

#if COOLING_COMPACT_STAGING_SUPPORTED
    /* Fast path for staged GPU builds (!in_place): compact CoolingCompactIn/Out staging (~7-8x
     * less host gather/scatter and PCIe DMA than whole-struct ParticleStagingBatch, 0 writes to P[]
     * under RT_COMOVING or !RADTRANSFER), with automatic fallback to ParticleStagingBatch on OOM. */
    int ran_compact = 0;
    if(!in_place) {
        static const int compact_ladder[3] = {131072, 65536, 32768};
        const int start_tier = (N_active > 32768 && N_active <= 65536) ? 2 : ((N_active > 65536 && N_active <= 131072) ? 1 : 0);
        int c_batch = 0, c_cap = 0, c_pipe = 0, prev_c = -1;
        for(int tier = start_tier; tier < 3; tier++) {
            const int tb = compact_ladder[tier];
            const int tc = (N_active < tb) ? N_active : tb;
            if(tc <= 0 || tc == prev_c) {continue;}
            prev_c = tc;
            const int want_p = (N_active > tb) ? 1 : 0;
            const int acq_p = cooling_compact_pool_acquire(tc, want_p);
            if(acq_p > 0) {
                c_batch = tb; c_cap = tc; c_pipe = want_p; break;
            }
            if(acq_p < 0) {
                ran_compact = 1; c_cap = 0; break;
            }
            if(want_p) {
                const int acq_s = cooling_compact_pool_acquire(tc, 0);
                if(acq_s > 0) {
                    c_batch = tb; c_cap = tc; c_pipe = 0; break;
                }
                if(acq_s < 0) {
                    ran_compact = 1; c_cap = 0; break;
                }
            }
        }
        if(c_cap > 0) {
            ran_compact = 1;
            std::string cf_label;
            try { cf_label = c_pipe ? "cool_cmp_pipe" : "cool_cmp_batch"; }
            catch(const std::exception &e) {
                char msg[256];
                snprintf(msg, sizeof(msg), "cooling: fence label alloc failed: %s", e.what());
                gizmo_request_controlled_stop(7717, msg, __FILE__, __LINE__, __FUNCTION__);
                N_active = 0;
            }
            auto finish_compact_batch = [&](const char *tag, int count, int batch_start, int submit_ok, const char *err_buf) -> int {
                try { exec.fence(cf_label); }
                catch(const std::exception &e) {
                    char fence_msg[256];
                    snprintf(fence_msg, sizeof(fence_msg), "cooling: fence '%s' failed: %s", tag, e.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fence_msg, __FILE__, __LINE__, __FUNCTION__);
                }
                const int gpu_err = gizmo_gpu_check_last_error(tag, count, batch_start);
                if(!submit_ok || gpu_err) {
                    if(!gpu_err) {
                        gizmo_request_controlled_stop(90009001, (err_buf && err_buf[0]) ? err_buf : "cooling: compact transfer or launch failed",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                    return 0;
                }
                return 1;
            };
            using UmDevIn   = Kokkos::View<CoolingCompactIn*,  GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using UmDevOut  = Kokkos::View<CoolingCompactOut*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using UmPinIn   = Kokkos::View<CoolingCompactIn*,  GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using UmPinOut  = Kokkos::View<CoolingCompactOut*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using UmHostIn  = Kokkos::View<CoolingCompactIn*,  Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using UmHostOut = Kokkos::View<CoolingCompactOut*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

            auto submit_compact_batch = [&](int slot, int count, char *err_buf, size_t err_cap, const char **failed_tag_out) -> int {
                CoolingCompactIn  *d_in  = g_cool_compact.dev_in;
                CoolingCompactOut *d_out = g_cool_compact.dev_out;
                struct particle_data *kp = g_cool_compact.dev_P;
                struct gas_cell_data *kc = g_cool_compact.dev_Cell;
                try {
                    if(g_cool_compact.host_pinned) {
                        Kokkos::deep_copy(exec, UmDevIn(d_in, (size_t) count), UmPinIn(g_cool_compact.host_in[slot], (size_t) count));
                    } else {
                        Kokkos::deep_copy(exec, UmDevIn(d_in, (size_t) count), UmHostIn(g_cool_compact.host_in[slot], (size_t) count));
                    }
                } catch(const std::exception &e) {
                    if(failed_tag_out) {*failed_tag_out = "cool_compact_h2d";}
                    snprintf(err_buf, err_cap, "cooling: compact H2D failed: %s", e.what());
                    return 0;
                }
                try {
                    Kokkos::parallel_for("cool_compact_unpack", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int j) {
                        const CoolingCompactIn &r = d_in[j];
                        kp[j].Type = 0;
                        kp[j].dt_step = r.p_dt_step;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
                        kp[j].TimestepDilationFactor = r.p_dilation;
#endif
#ifndef COOLING_OPERATOR_SPLIT
                        kp[j].Particle_DivVel = r.p_divvel;
#endif
                        kp[j].KernelRadius = r.p_kernel_radius;
                        kp[j].NumNgb       = r.p_numngb;
                        kp[j].GradRho      = r.p_gradrho;
#ifdef METALS
                        for(int m = 0; m < COOL_COMPACT_NMETALS; m++) {kp[j].Metallicity[m] = r.p_metals[m];}
#endif
#if !defined(COOL_MOLECFRAC_NONEQM) && (defined(RT_PHOTOELECTRIC) || defined(RT_LYMAN_WERNER))
                        kp[j].Mass = r.p_mass;
#endif
#if defined(RADTRANSFER) && !defined(RT_COMOVING)
                        kp[j].Vel     = r.p_vel;
                        kp[j].dp      = r.p_dp;
                        kc[j].VelPred = r.c_velpred;
#endif
                        kc[j].Mass               = r.c_mass;
                        kc[j].Density            = r.c_density;
                        kc[j].InternalEnergy     = r.c_u;
                        kc[j].InternalEnergyPred = r.c_upred;
                        kc[j].Pressure           = r.c_pressure;
#if COOL_COMPACT_NEEDS_DTU
                        kc[j].DtInternalEnergy   = r.c_dtu;
#endif
#ifndef COOLING_OPERATOR_SPLIT
                        kc[j].CoolingIsOperatorSplitThisTimestep = r.c_opsplit;
#endif
                        kc[j].Ne                  = r.c_ne;
                        kc[j].HI                  = r.c_hi;
                        kc[j].Temperature         = r.c_temp;
                        kc[j].Gamma               = r.c_gamma;
                        kc[j].MeanMolecularWeight = r.c_mu;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
                        kc[j].u_anchor = r.c_u_anchor;
#endif
#if defined(COOL_LOW_TEMPERATURES) || !defined(RT_INFRARED)
                        kc[j].Gradients.Density = r.c_grad_rho;
#endif
#if COOL_COMPACT_NEEDS_GRADV
                        kc[j].Gradients.Velocity = r.c_grad_vel;
#endif
#ifdef MAGNETIC
                        kc[j].BPred = r.c_bpred;
#endif
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM)
                        kc[j].MolecularMassFraction = r.c_fmol;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
                        kc[j].MolecularMassFraction_perNeutralH = r.c_fmol_neut;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
                        kc[j].DelayTimeHII = r.c_delay_hii;
#endif
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
                        kc[j].Rad_Flux_UV  = r.c_rad_flux_uv;
                        kc[j].Rad_Flux_EUV = r.c_rad_flux_euv;
#endif
#ifdef SINK_COMPTON_HEATING
                        kc[j].Rad_Flux_AGN = r.c_rad_flux_agn;
#endif
#if defined(RADTRANSFER) || defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {kc[j].Rad_E_gamma[k] = r.c_rad_e[k];}
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_ENERGY)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {kc[j].Rad_E_gamma_Pred[k] = r.c_rad_e_pred[k];}
#endif
#if defined(RADTRANSFER) && defined(RT_EVOLVE_FLUX) && defined(RT_COMOVING)
                        /* Seed component 0 with 1.0 so unmodified do_the_cooling_for_particle's
                         * Rad_Flux[k] *= corrfac records the exact IEEE-754 scale factor for host unpack. */
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {kc[j].Rad_Flux[k][0] = (MyFloat) 1.0;}
#elif defined(RADTRANSFER) && defined(RT_EVOLVE_FLUX)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                            kc[j].Rad_Flux[k]      = r.c_rad_flux[k];
                            kc[j].Rad_Flux_Pred[k] = r.c_rad_flux_pred[k];
                        }
#endif
#ifdef RT_CHEM_PHOTOION
                        kc[j].HII = r.c_hii;
#endif
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
                        kc[j].InternalEnergy_FromIR_Pending = r.c_u_ir_pending;
#endif
#ifdef RT_INFRARED
                        kc[j].Radiation_Temperature                 = r.c_t_rad;
                        kc[j].Dust_Temperature                      = r.c_t_dust;
                        kc[j].Radiation_Temperature_CoolingWeighted = r.c_t_rad_cw;
#endif
                    });
                } catch(const std::exception &e) {
                    if(failed_tag_out) {*failed_tag_out = "cool_compact_unpack";}
                    snprintf(err_buf, err_cap, "cooling: cool_compact_unpack failed: %s", e.what());
                    return 0;
                }
                if(!peek_gpu_launch_error("cool_compact_unpack", err_buf, err_cap, failed_tag_out)) {return 0;}
#if COOLING_SPLIT_MOLEC_SUPPORTED
                constexpr bool kCompactSplitMolec = true;
                struct CoolingFinalState *compact_final_states = (count > 0) ? cooling_reserve_final_states(count) : nullptr;
                if(count > 0 && !compact_final_states) {
                    if(failed_tag_out) {*failed_tag_out = "pre_cooling_molec";}
                    snprintf(err_buf, err_cap, "cooling: final_states device buffer allocation failed");
                    return 0;
                }
                try {
                    Kokkos::parallel_for("pre_cooling_molec", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, count), KOKKOS_LAMBDA(int j) {
                        compact_final_states[j].valid = 0;
                        compact_final_states[j].has_uold_pre = 0;
                        if(gizmo_gpu_device_has_error()) {return;}
#ifdef HYDRO_MULTIFLUID_DM
                        if(kp[j].FluidType == FLUID_DM) {return;}
#endif
                        double dtime = get_particle_timestep_in_physical(j, kp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
                        dtime *= All.Transport_Subcycle_dt_fraction;
#endif
                        if((dtime > 0) && (kc[j].Mass > 0) && (kp[j].Type == 0)) {
                            compact_final_states[j].uold_pre = DMAX(All.MinEgySpec, kc[j].InternalEnergy);
#ifdef OUTPUT_ENERGY_STEP_TRACE
                            compact_final_states[j].estep_u_in_pre = kc[j].InternalEnergy;
#endif
                            compact_final_states[j].has_uold_pre = 1;
#if defined(GALSF_FB_FIRE_RT_HIIHEATING) && !(GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                            if(kc[j].DelayTimeHII < 0) {
                                kc[j].DelayTimeHII = 0;
#ifndef CHIMES
                                kc[j].InternalEnergy *= MEAN_MOLECULAR_WEIGHT_IONIZED / MEAN_MOLECULAR_WEIGHT_ATOMIC;
                                kc[j].MeanMolecularWeight = MEAN_MOLECULAR_WEIGHT_ATOMIC;
                                kc[j].Ne = DMIN(kc[j].Ne, 0.01);
                                kc[j].InternalEnergyPred = kc[j].InternalEnergy;
                                kc[j].HI = DMAX(0, DMIN(1, 1. - kc[j].Ne / 1.2));
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
                                kc[j].u_anchor = kc[j].InternalEnergy;
#endif
#endif
                            }
#endif
                            update_explicit_molecular_fraction_impl(j, 0.5 * dtime * UNIT_TIME_IN_CGS, kp, kc, nullptr);
                        }
                    });
                } catch(const std::exception &e) {
                    if(failed_tag_out) {*failed_tag_out = "pre_cooling_molec";}
                    snprintf(err_buf, err_cap, "cooling: kernel 'pre_cooling_molec' launch failed: %s", e.what());
                    return 0;
                }
                if(!peek_gpu_launch_error("pre_cooling_molec", err_buf, err_cap, failed_tag_out)) {return 0;}
#else
                constexpr bool kCompactSplitMolec = false;
                struct CoolingFinalState *compact_final_states = nullptr;
#endif
#if defined(KOKKOS_ENABLE_HIP)
                using CoolingCompactMainPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
                using CoolingCompactMainPolicy = Kokkos::RangePolicy<>;
#endif
                try {
                    Kokkos::parallel_for("cooling_loop", CoolingCompactMainPolicy(exec, 0, count), KOKKOS_LAMBDA(int j) {
                        if(gizmo_gpu_device_has_error()) { return; }
                        do_the_cooling_for_particle_inline<kCompactSplitMolec>(
                            j, kp, kc, CoolingAbandonQueue(),
                            compact_final_states ? &compact_final_states[j] : nullptr);
                    });
                } catch(const std::exception &e) {
                    if(failed_tag_out) {*failed_tag_out = "cooling_loop";}
                    snprintf(err_buf, err_cap, "cooling: kernel 'cooling_loop' launch failed: %s", e.what());
                    return 0;
                }
                if(!peek_gpu_launch_error("cooling_loop", err_buf, err_cap, failed_tag_out)) {return 0;}
#if COOLING_SPLIT_MOLEC_SUPPORTED
                try {
                    Kokkos::parallel_for("post_cooling_molec", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, count), KOKKOS_LAMBDA(int j) {
                        if(gizmo_gpu_device_has_error()) {return;}
#ifdef HYDRO_MULTIFLUID_DM
                        if(kp[j].FluidType == FLUID_DM) {return;}
#endif
                        double dtime = get_particle_timestep_in_physical(j, kp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
                        dtime *= All.Transport_Subcycle_dt_fraction;
#endif
                        if((dtime > 0) && (kc[j].Mass > 0) && (kp[j].Type == 0)) {
                            update_explicit_molecular_fraction_impl(j, 0.5 * dtime * UNIT_TIME_IN_CGS, kp, kc,
                                                                    compact_final_states ? &compact_final_states[j] : nullptr);
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
                            if(kc[j].DelayTimeHII > 0) {
                                kc[j].DelayTimeHII -= dtime;
#if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION))
                                if(kc[j].DelayTimeHII <= 0) {kc[j].DelayTimeHII = -DMAX(fabs(kc[j].DelayTimeHII), fabs(dtime));}
#endif
                            }
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                            if(kc[j].DelayTimeHII < 0) {kc[j].DelayTimeHII = 0;}
#endif
#endif
                        }
                    });
                } catch(const std::exception &e) {
                    if(failed_tag_out) {*failed_tag_out = "post_cooling_molec";}
                    snprintf(err_buf, err_cap, "cooling: kernel 'post_cooling_molec' launch failed: %s", e.what());
                    return 0;
                }
                if(!peek_gpu_launch_error("post_cooling_molec", err_buf, err_cap, failed_tag_out)) {return 0;}
#endif
                /* Fuse post_cooling_tail (set_eos_pressure_impl; ISMDUSTCHEM & ELASTIC are disabled
                 * by COOLING_COMPACT_STAGING_SUPPORTED) directly with compact output packing so
                 * each cell's kc[j] stays register/L1-hot with one fewer kernel launch. */
                try {
                    const struct EosTableView eos_tab = eos_tables;
                    Kokkos::parallel_for("cool_post_and_pack", Kokkos::RangePolicy<>(exec, 0, count), KOKKOS_LAMBDA(int j) {
                        if(gizmo_gpu_device_has_error()) { return; }
                        set_eos_pressure_impl(j, kp, kc, &eos_tab);
                        if(gizmo_gpu_device_has_error()) { return; }
                        CoolingCompactOut &r = d_out[j];
#if defined(RADTRANSFER) && !defined(RT_COMOVING)
                        r.p_vel     = kp[j].Vel;
                        r.p_dp      = kp[j].dp;
                        r.c_velpred = kc[j].VelPred;
#endif
                        r.c_u        = kc[j].InternalEnergy;
                        r.c_upred    = kc[j].InternalEnergyPred;
                        r.c_pressure = kc[j].Pressure;
#if COOL_COMPACT_NEEDS_DTU
                        r.c_dtu = kc[j].DtInternalEnergy;
#endif
                        r.c_ne    = kc[j].Ne;
                        r.c_hi    = kc[j].HI;
                        r.c_temp  = kc[j].Temperature;
                        r.c_gamma = kc[j].Gamma;
                        r.c_mu    = kc[j].MeanMolecularWeight;
#ifdef EOS_GENERAL
                        r.c_csnd = kc[j].SoundSpeed;
#endif
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
                        r.c_u_anchor = kc[j].u_anchor;
#endif
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM)
                        r.c_fmol = kc[j].MolecularMassFraction;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
                        r.c_fmol_neut = kc[j].MolecularMassFraction_perNeutralH;
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
                        r.c_delay_hii = kc[j].DelayTimeHII;
#endif
#ifdef RADTRANSFER
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {r.c_rad_e[k] = kc[j].Rad_E_gamma[k];}
#ifdef RT_EVOLVE_ENERGY
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {r.c_rad_e_pred[k] = kc[j].Rad_E_gamma_Pred[k];}
#endif
#if defined(RT_EVOLVE_FLUX) && defined(RT_COMOVING)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {r.c_rad_flux_scale[k] = kc[j].Rad_Flux[k][0];}
#elif defined(RT_EVOLVE_FLUX)
                        for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                            r.c_rad_flux[k]      = kc[j].Rad_Flux[k];
                            r.c_rad_flux_pred[k] = kc[j].Rad_Flux_Pred[k];
                        }
#endif
#endif
#ifdef RT_CHEM_PHOTOION
                        r.c_hii = kc[j].HII;
#endif
#if defined(RT_INFRARED) && !defined(COOLING_OPERATOR_SPLIT)
                        r.c_u_ir_pending = kc[j].InternalEnergy_FromIR_Pending;
#endif
#ifdef RT_INFRARED
                        r.c_t_rad    = kc[j].Radiation_Temperature;
                        r.c_t_dust   = kc[j].Dust_Temperature;
                        r.c_t_rad_cw = kc[j].Radiation_Temperature_CoolingWeighted;
#endif
                    });
                } catch(const std::exception &e) {
                    if(failed_tag_out) {*failed_tag_out = "cool_compact_pack";}
                    snprintf(err_buf, err_cap, "cooling: cool_compact_pack failed: %s", e.what());
                    return 0;
                }
                if(!peek_gpu_launch_error("cool_compact_pack", err_buf, err_cap, failed_tag_out)) {return 0;}
                try {
                    if(g_cool_compact.host_pinned) {
                        Kokkos::deep_copy(exec, UmPinOut(g_cool_compact.host_out[slot], (size_t) count), UmDevOut(d_out, (size_t) count));
                    } else {
                        Kokkos::deep_copy(exec, UmHostOut(g_cool_compact.host_out[slot], (size_t) count), UmDevOut(d_out, (size_t) count));
                    }
                } catch(const std::exception &e) {
                    if(failed_tag_out) {*failed_tag_out = "cool_compact_d2h";}
                    snprintf(err_buf, err_cap, "cooling: compact D2H failed: %s", e.what());
                    return 0;
                }
                return 1;
            };

            if(N_active > 0 && c_pipe) {
                const int n_batches = (N_active + c_batch - 1) / c_batch;
                int slot_start[2] = {0, 0}, slot_count[2] = {0, 0};
                slot_start[0] = 0;
                slot_count[0] = (N_active < c_batch) ? N_active : c_batch;
                cooling_compact_pack_host(g_cool_compact.host_in[0], cool_indices.data(), slot_count[0], P, CellP);
                int last_done_slot = -1;
                for(int b = 0; b < n_batches; b++) {
                    const int cur = b & 1, nxt = cur ^ 1;
                    char err_buf[256] = "";
                    const char *failed_tag = NULL;
                    const int submit_ok = submit_compact_batch(cur, slot_count[cur], err_buf, sizeof(err_buf), &failed_tag);
                    if(last_done_slot >= 0) {
                        cooling_compact_unpack_host(g_cool_compact.host_out[last_done_slot],
                                                    cool_indices.data() + slot_start[last_done_slot],
                                                    slot_count[last_done_slot], P, CellP);
                        last_done_slot = -1;
                    }
                    if(submit_ok && b + 1 < n_batches) {
                        const int nb_start = (b + 1) * c_batch;
                        int nb_n = N_active - nb_start;
                        if(nb_n > c_batch) {nb_n = c_batch;}
                        slot_start[nxt] = nb_start;
                        slot_count[nxt] = nb_n;
                        cooling_compact_pack_host(g_cool_compact.host_in[nxt], cool_indices.data() + nb_start, nb_n, P, CellP);
                    }
                    if(!finish_compact_batch(failed_tag ? failed_tag : "cooling_compact_pipe", slot_count[cur], slot_start[cur], submit_ok, err_buf)) {break;}
                    last_done_slot = cur;
                }
                if(last_done_slot >= 0) {
                    cooling_compact_unpack_host(g_cool_compact.host_out[last_done_slot],
                                                cool_indices.data() + slot_start[last_done_slot],
                                                slot_count[last_done_slot], P, CellP);
                }
            } else if(N_active > 0) {
                for(int batch_start = 0; batch_start < N_active; batch_start += c_batch) {
                    int batch_n = N_active - batch_start;
                    if(batch_n > c_batch) {batch_n = c_batch;}
                    cooling_compact_pack_host(g_cool_compact.host_in[0], cool_indices.data() + batch_start, batch_n, P, CellP);
                    char err_buf[256] = "";
                    const char *failed_tag = NULL;
                    const int submit_ok = submit_compact_batch(0, batch_n, err_buf, sizeof(err_buf), &failed_tag);
                    if(!finish_compact_batch(failed_tag ? failed_tag : "cooling_compact", batch_n, batch_start, submit_ok, err_buf)) {break;}
                    cooling_compact_unpack_host(g_cool_compact.host_out[0], cool_indices.data() + batch_start, batch_n, P, CellP);
                }
            }
            gpu_particles_arena_invalidate();
        }
    }
    if(!ran_compact)
#endif
    {
    /* Whole-struct staging fallback (or in-place GPU execution on coherent/device-resident particle storage). */
    struct ParticleStagingBatch batch[2] = {{}, {}};
    int buffers_ready = 0;
    int pipe_host = 0;
    const int *cool_map = NULL;   /* in place: the active cells, readable by the device */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    auto ensure_cool_dtime = [&](int want) -> int {
        if(want <= g_cool_dtime_cap && g_cool_dtime_buf) {return 1;}
        double *nb = (double *) gizmo_gpu_alloc_shared((size_t) want * sizeof(double), NULL);
        if(nb) {
            if(g_cool_dtime_buf) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_cool_dtime_buf);}
            g_cool_dtime_buf = nb; g_cool_dtime_cap = want;
            return 1;
        }
        return (g_cool_dtime_cap >= want && g_cool_dtime_buf) ? 1 : 0;
    };
#else
    auto ensure_cool_dtime = [&](int) -> int {return 1;};
#endif
    if(!in_place) {
        int prev_cap = -1;
        for(int tier = 0; tier < (int)(sizeof(GPU_COOL_STAGED_BATCH_LADDER) / sizeof(GPU_COOL_STAGED_BATCH_LADDER[0])); tier++) {
            const int try_batch = GPU_COOL_STAGED_BATCH_LADDER[tier];
            const int try_cap   = (N_active < try_batch) ? N_active : try_batch;
            if(try_cap == prev_cap) {continue;}
            prev_cap = try_cap;
            cool_batch = try_batch;
            batch_cap  = try_cap;
            if(!particle_staging_acquire(&batch[0], batch_cap)) {continue;}
            if(!ensure_cool_dtime(batch_cap)) {
                particle_staging_release(&batch[0]);
                particle_staging_pool_trim_if_idle();
                continue;
            }
            buffers_ready = 1;
            if(N_active > cool_batch) {
                if(particle_staging_acquire_host_partner(&batch[0], batch_cap, &batch[1])) {
                    if(ensure_cool_dtime(2 * batch_cap)) {pipe_host = 1;}
                    else {particle_staging_release_host_partner(&batch[1]);}
                }
            }
            break;
        }
    } else {
        buffers_ready = 1;
        if(cooling_reserve_device_indices(g_cool_map_buf, g_cool_map_cap, N_active, "cool_map_dev")) {
            cool_map = g_cool_map_buf;
        } else {
            buffers_ready = 0;
        }
    }
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    double *compact_dtime = (!in_place && buffers_ready && g_cool_dtime_cap >= batch_cap) ? g_cool_dtime_buf : NULL;
    const int dtime_ready = in_place ? 1 : (compact_dtime != NULL);
#else
    double *compact_dtime = NULL;
    const int dtime_ready = 1;
#endif
    if(!buffers_ready || !dtime_ready) {
        if(in_place && !cool_indices.empty()) {
            /* Device index allocation failed before any GPU launch: fall back cleanly to host OpenMP cooling. */
            cool_ran_on_gpu = 0;
            N_active = 0;
        } else {
            /* No batch buffers means this rank cools nothing this step. The count is
             * zeroed rather than returning, so the loop below runs zero batches and
             * any collective past it is still reached by every rank. */
            char msg[256];
            const size_t wanted = in_place ? ((size_t) N_active * sizeof(int) + (size_t) batch_cap * sizeof(double))
                                           : ((size_t) batch_cap * (2 * (sizeof(struct particle_data) + sizeof(struct gas_cell_data)) + sizeof(int) + sizeof(double)));   /* host + device copies, index, timestep */
            snprintf(msg, sizeof(msg),
                     "cooling: could not allocate the buffers for a batch of %d cells (%.1f MB); "
                     "no cooling is applied on this rank",
                     batch_cap, (double) wanted / (1024.0 * 1024.0));
            gizmo_request_controlled_stop(7717, msg, __FILE__, __LINE__, __FUNCTION__);
            N_active = 0;
        }
    }

    auto fill_dtime_slot = [&](double *dst_dt, const int *idx_arr, int cnt) {
#if defined(GALSF_ISMDUSTCHEM_MODEL)
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for(int j = 0; j < cnt; j++)
        {
            double dt = get_particle_timestep_in_physical(idx_arr[j], P);
#ifdef TRANSPORT_SUBCYCLE_COOLING
            dt *= All.Transport_Subcycle_dt_fraction; /* cooling fires N times in the subcycle loop, each with dt/N */
#endif
            dst_dt[j] = dt;
        }
#else
        (void) dst_dt; (void) idx_arr; (void) cnt;
#endif
    };

    /* Pre-construct the std::string label required by Kokkos::ExecutionSpace::fence(const std::string&)
     * before queueing GPU work so allocation cannot throw while kernels/copies are in flight. */
    std::string cool_fence_label;
    if(N_active > 0) {
        try { cool_fence_label = pipe_host ? "cool_pipe" : "cool_batch"; }
        catch(const std::exception &e) {
            char msg[256];
            snprintf(msg, sizeof(msg), "cooling: fence label alloc failed: %s", e.what());
            gizmo_request_controlled_stop(7717, msg, __FILE__, __LINE__, __FUNCTION__);
            N_active = 0;
        }
    }

    auto finish_batch_and_check = [&](const char *tag, int count, int batch_start, int submit_ok, const char *err_buf) -> int {
        /* Drain the execution space using the pre-constructed label before reading back,
         * reusing, or releasing any buffers. If the fence itself fails, device completion
         * is unknown and queued kernels/copies may still reference P/CellP, staging slots,
         * or cooling buffers -> fail-fast per core/gizmo_fatal.h instead of continuing. */
        try { exec.fence(cool_fence_label); }
        catch(const std::exception &e) {
            char fence_msg[256];
            snprintf(fence_msg, sizeof(fence_msg), "cooling: fence '%s' failed: %s", tag, e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fence_msg, __FILE__, __LINE__, __FUNCTION__);
        }
        const int gpu_err = gizmo_gpu_check_last_error(tag, count, batch_start);
        if(!submit_ok || gpu_err) {
            if(!gpu_err) {
                gizmo_request_controlled_stop(90009001, (err_buf && err_buf[0]) ? err_buf : "cooling: asynchronous transfer or launch failed",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
            return 0;
        }
        return 1;
    };

    if(N_active > 0 && in_place && cool_map) {
        try {
            cooling_upload_indices(exec, g_cool_map_buf, cool_indices.data(), N_active);
            cool_map = cooling_bucket_active(exec, cool_map, N_active, nullptr, CellP);
        } catch(const std::exception &) {
            cooling_drain_index_queue(exec);
            /* H2D copy failed before any kernel launch: fall back cleanly to host OpenMP cooling. */
            cool_ran_on_gpu = 0;
            N_active = 0;
        }
    }

    if(pipe_host && N_active > 0) {
        /* Double-buffered async pipeline: while the GPU runs H2D + cooling_loop + post_cooling_tail
         * + D2H on batch b (using the single dev_P/dev_Cell buffer), the host OpenMP threads unpack
         * completed batch b-1 and pack batch b+1 + compact_dtime into the alternate pinned host slot. */
        const int n_batches = (N_active + cool_batch - 1) / cool_batch;
        const int b0_n = (N_active < cool_batch) ? N_active : cool_batch;
        int next_packed = particle_staging_pack_host(&batch[0], cool_indices.data(), b0_n, P, CellP);
        if(next_packed) {fill_dtime_slot(compact_dtime, batch[0].index, batch[0].count);}
        int last_done_slot = -1;
        for(int b = 0; b < n_batches && next_packed; b++)
        {
            const int cur = b & 1, nxt = cur ^ 1;
            const int batch_start = b * cool_batch;
            double *cur_dt = compact_dtime ? (compact_dtime + (size_t) cur * (size_t) batch_cap) : NULL;
            char err_buf[256] = "";
            const char *failed_tag = NULL;
            int submit_ok = particle_staging_h2d_async(&batch[cur]);
            if(!submit_ok) {snprintf(err_buf, sizeof(err_buf), "cooling: host-to-device copy failed");}
            if(submit_ok) {
                const int *cr_maps[4] = {nullptr, nullptr, nullptr, nullptr};
                int cr_counts[4] = {0, 0, 0, 0};
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES) && !defined(KOKKOS_ENABLE_HIP)
                const bool cr_bucketed = cooling_prepare_cr_buckets(exec, batch[cur].count, batch[cur].dev_P, batch[cur].dev_Cell, nullptr, cr_maps, cr_counts);
#else
                const bool cr_bucketed = false;
#endif
                submit_ok = launch_cooling_pair_async(exec, batch[cur].count, batch[cur].dev_P, batch[cur].dev_Cell, NULL, cur_dt, eos_tables,
                                                       err_buf, sizeof(err_buf), &failed_tag, nullptr, {}, nullptr,
                                                       cr_bucketed ? cr_maps : nullptr, cr_bucketed ? cr_counts : nullptr);
            }
            if(submit_ok) {
                submit_ok = particle_staging_d2h_async(&batch[cur]);
                if(!submit_ok) {snprintf(err_buf, sizeof(err_buf), "cooling: device-to-host copy failed");}
            }

            /* Overlap host scatter of already-completed batch b-1 + host gather of batch b+1 behind batch b on GPU. */
            if(last_done_slot >= 0) {
                particle_staging_unpack_host(&batch[last_done_slot], P, CellP);
                last_done_slot = -1;
            }
            next_packed = 0;
            if(submit_ok && b + 1 < n_batches) {
                const int nb_start = (b + 1) * cool_batch;
                int nb_n = N_active - nb_start;
                if(nb_n > cool_batch) {nb_n = cool_batch;}
                next_packed = particle_staging_pack_host(&batch[nxt], cool_indices.data() + nb_start, nb_n, P, CellP);
                if(next_packed) {
                    fill_dtime_slot(compact_dtime ? (compact_dtime + (size_t) nxt * (size_t) batch_cap) : NULL, batch[nxt].index, batch[nxt].count);
                }
            }
            if(!finish_batch_and_check(failed_tag ? failed_tag : "cooling_batch_pipe", batch[cur].count, batch_start, submit_ok, err_buf)) {break;}
            last_done_slot = cur;
        }
        if(last_done_slot >= 0) {
            particle_staging_unpack_host(&batch[last_done_slot], P, CellP);
        }
    } else {
        for(int batch_start = 0; batch_start < N_active; batch_start += cool_batch)
        {
            int batch_n = N_active - batch_start;
            if(batch_n > cool_batch) {batch_n = cool_batch;}

            /* Gather batch (staged), or point the kernels at the storage itself (in place) */
            int count = batch_n;
            struct particle_data *kp = P;
            struct gas_cell_data *kc = CellP;
            const int *kmap = in_place ? cool_map + batch_start : NULL;
            char err_buf[256] = "";
            const char *failed_tag = NULL;
            int submit_ok = 1;
            if(!in_place) {
                if(!particle_staging_pack_host(&batch[0], cool_indices.data() + batch_start, batch_n, P, CellP)) {break;}
                count = batch[0].count; kp = batch[0].dev_P; kc = batch[0].dev_Cell;
                fill_dtime_slot(compact_dtime, batch[0].index, count);
                submit_ok = particle_staging_h2d_async(&batch[0]);
                if(!submit_ok) {snprintf(err_buf, sizeof(err_buf), "cooling: host-to-device copy failed");}
            }
            if(submit_ok) {
                const int *cr_maps[4] = {nullptr, nullptr, nullptr, nullptr};
                int cr_counts[4] = {0, 0, 0, 0};
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM) && !defined(CRFLUID_ALT_DISABLE_LOSSES) && !defined(KOKKOS_ENABLE_HIP)
                const bool cr_bucketed = cooling_prepare_cr_buckets(exec, count, kp, kc, kmap, cr_maps, cr_counts);
#else
                const bool cr_bucketed = false;
#endif
                submit_ok = launch_cooling_pair_async(exec, count, kp, kc, kmap, in_place ? NULL : compact_dtime, eos_tables,
                                                       err_buf, sizeof(err_buf), &failed_tag, nullptr, {}, nullptr,
                                                       cr_bucketed ? cr_maps : nullptr, cr_bucketed ? cr_counts : nullptr);
            }
            if(submit_ok && !in_place) {
                submit_ok = particle_staging_d2h_async(&batch[0]);
                if(!submit_ok) {snprintf(err_buf, sizeof(err_buf), "cooling: device-to-host copy failed");}
            }
            if(!finish_batch_and_check(failed_tag ? failed_tag : "cooling_batch", count, batch_start, submit_ok, err_buf)) {break;}
            if(!in_place) {particle_staging_unpack_host(&batch[0], P, CellP);}
        }
    }
    gpu_particles_arena_invalidate(); /* host P/CellP scattered or written in place; arena stale */

    if(pipe_host) {particle_staging_release_host_partner(&batch[1]);}
    if(!in_place) {particle_staging_release(&batch[0]);}
    } /* end !ran_compact */
    cooling_trim_oversized_idx_buffers();
    if(N_active > 0 && split_timer.rank_zero) {CoolingSplitTimer::gpu_calls++;}
  }
#endif
  if(!cool_ran_on_gpu)
  { /* CPU path: OpenMP-parallel dispatch (also used as fallback for small N or in-place OOM on GPU builds) */
    split_timer.advance(CoolingSplitTimer::Host);
    if(split_timer.rank_zero) {CoolingSplitTimer::host_calls++;}
    N_active = (int) cool_indices.size();
    /* Cooled in place. do_the_cooling_for_particle reads and writes only element i
     * of the arrays it is handed, so the host has nothing to gain from compacting
     * first: the copy in and the copy back are pure overhead here. The device path
     * above stages only where the device cannot read the particle storage in place:
     * there the compaction is what puts the elements somewhere the kernel can read. */
#ifdef _OPENMP
    const int eos_chunk = gizmo_omp_particle_chunk((long long) N_active);
    const int cool_chunk =
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
        1;
#else
        eos_chunk;
#endif
#pragma omp parallel for schedule(dynamic, cool_chunk)
#endif
    for(int j = 0; j < N_active; j++)
    {
        const int i = cool_indices[j];
        do_the_cooling_for_particle(i, P, CellP);
#if defined(COSMIC_RAY_FLUID) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
        if(!gizmo_controlled_stop_local_reason()) {cooling_apply_cr_losses(i, P, CellP);}
#endif
    }
    /* each cell's equation of state and dust tail read and write only that cell, so this runs on all threads too */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, eos_chunk) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) N_active))
#endif
    for(int j = 0; j < N_active; j++) {cooling_finish_cell_on_host(cool_indices[j]);}
    if(N_active > 0) {
        particle_arena::note_host_write(
            particle_arena::fields(particle_arena::FG_THERM_COOL)
            | particle_arena::fields(particle_arena::FG_HYDRO_PRIM)
            | particle_arena::fields(particle_arena::FG_RT));
    }
  } /* end CPU/GPU path selection */
  gizmo_particle_storage_note_consumer_time(cool_ran_on_gpu ? 1 : 0, timediff(t_cool_adapt0, my_second()));
#if (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)) && defined(RADTRANSFER) && !defined(RT_COMOVING)
    host_walk_shadow_update_indices(cool_indices.data(), N_active);
#endif
}




/* ---- DEVICE-COMPILABLE COOLING FUNCTIONS ----
   KOKKOS_FUNCTION expands to __device__ __host__ when compiled by nvcc (CUDA backend) and
   to nothing on CPU-only builds. It works correctly inside #ifndef/#ifdef preprocessor
   conditional blocks — unlike OpenMP 'declare target' on NVC++ 24.7. */

/* Inline core called directly from GPU cooling_loop kernels (avoids ABI caller-save stack frame);
 * do_the_cooling_for_particle below remains the external ABI entry point. */
template <bool SplitMolec>
static COOLING_SOLVE_INLINE_FUNCTION
int do_the_cooling_for_particle_inline(int i, struct particle_data *pp, struct gas_cell_data *cell, struct CoolingAbandonQueue abandon, struct CoolingFinalState *split_final_state_out, int jslot, struct CoolingStiffQueue stiff)
{
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    cell[i].CRShockCoolingPayment = 0.;
#endif
#ifdef HYDRO_MULTIFLUID_DM
    /* Dark-fluid early return: adiabatic by default. Under HYDRO_MULTIFLUID_DM_COOLING
     * the dispatch runs the consolidated ADM cooling chain in
     * sidm/dm_cooling_functions.h. The whole chain is KOKKOS_INLINE_FUNCTION
     * and reads from the managed DMCoolTables struct (defined at the top of
     * this file alongside CoolTables), so this is device-clean. */
    if(pp[i].FluidType == FLUID_DM) {
#ifdef HYDRO_MULTIFLUID_DM_COOLING
        struct PhysicsTablesView dm_tables_view = cooling_owner_tables_view();
        do_dark_cooling_for_particle(i, pp, cell, &dm_tables_view);
#endif
        return 0;
    }
#endif
    struct CoolingReentry entry;
    entry.i = i;
    double dtime = get_particle_timestep_in_physical(i, pp);
#ifdef TRANSPORT_SUBCYCLE_COOLING
    dtime *= All.Transport_Subcycle_dt_fraction; /* cooling is called N times in the subcycle loop, each with dt/N */
#endif
    entry.dtime = dtime;

    if((dtime>0)&&(cell[i].Mass>0)&&(pp[i].Type==0))  // upon start-up, need to protect against dt==0 //
    {
        CoolingShockDebit &shock_debit = entry.shock_debit;
        double &uold = entry.uold;
        if constexpr (SplitMolec) {
            uold = (split_final_state_out && split_final_state_out->has_uold_pre)
                ? split_final_state_out->uold_pre
                : DMAX(All.MinEgySpec, cell[i].InternalEnergy);
        } else {
            uold = DMAX(All.MinEgySpec, cell[i].InternalEnergy);
        }
#ifdef OUTPUT_ENERGY_STEP_TRACE
        if constexpr (SplitMolec) {
            entry.estep_u_in = (split_final_state_out && split_final_state_out->has_uold_pre)
                ? split_final_state_out->estep_u_in_pre
                : cell[i].InternalEnergy;
        } else {
            entry.estep_u_in = cell[i].InternalEnergy;
        }
        entry.estep_du_hydro = 0;
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
        double uion=HIIRegion_Temp/(MEAN_MOLECULAR_WEIGHT_IONIZED*(GAMMA_DEFAULT-1.)*U_TO_TEMP_UNITS); if(cell[i].DelayTimeHII>0) {if(uold<uion) {uold=uion;}} /* u_old should be >= ionized temp if used here [unless using newer model] */
#else
        if constexpr (!SplitMolec) {
        if(cell[i].DelayTimeHII < 0) { // this cell re-combined at the end of the previous timestep and has not been re-ionized yet, so we need to recombine it correctly given our sub-grid model (at fixed T not fixed U)
            cell[i].DelayTimeHII = 0;
#ifndef CHIMES /* the energy rescaling below holds the temperature through a change of composition that CHIMES carries in its own abundances */
            cell[i].InternalEnergy *= MEAN_MOLECULAR_WEIGHT_IONIZED/MEAN_MOLECULAR_WEIGHT_ATOMIC; cell[i].MeanMolecularWeight = MEAN_MOLECULAR_WEIGHT_ATOMIC; cell[i].Ne = DMIN(cell[i].Ne , 0.01); // assume efficient recombination here, at fixed temperature, and reset conserved quantities
            cell[i].InternalEnergyPred = cell[i].InternalEnergy;
            cell[i].HI = DMAX(0, DMIN(1, 1. - cell[i].Ne / 1.2)); // keep the neutral fraction consistent with the recombined electron fraction. the temperature is unchanged here by construction
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            cell[i].u_anchor = cell[i].InternalEnergy; /* the energy and the molecular weight above were rescaled together precisely to hold the temperature fixed, so the anchor has to move with them, or the cached pair would report the change this branch exists to avoid */
#endif
#endif
            }
        }
#endif
#endif

#if defined(RADTRANSFER)
        for(int k=0;k<N_RT_FREQ_BINS;k++) {cell[i].Lambda_RadiativeCooling_toRHDBins[k]=0;} // zero these out before cooling subroutine
#endif

#ifdef COOL_MOLECFRAC_NONEQM
        if constexpr (!SplitMolec) {
            update_explicit_molecular_fraction(i, 0.5*dtime*UNIT_TIME_IN_CGS, pp, cell); // if we're doing the H2 explicitly with this particular model, we update it in two half-steps before and after the main cooling step
        }
#endif

#ifndef COOLING_OPERATOR_SPLIT
#ifdef TRANSPORT_SUBCYCLE_COOLING
        entry.saved_dtu_subcycle = cell[i].DtInternalEnergy;
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
        entry.original_thermal_rate = cell[i].DtInternalEnergy;
#ifdef RT_INFRARED
        entry.original_ir_heat = cell[i].InternalEnergy_FromIR_Pending;
#endif
#endif
        double DtInternalEnergyEffCGS = cell[i].DtInternalEnergy;
        /* do some prep operations on the hydro-step determined heating/cooling rates before passing to the cooling subroutine */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        /* calculate the contribution to the energy change from the mass fluxes in the gravitation field */
        Vec3<MyDouble> grav_acc = All.cf_a2inv * pp[i].GravAccel;
#ifdef PMGRID
        grav_acc += All.cf_a2inv * pp[i].GravPM;
#endif
        DtInternalEnergyEffCGS += All.cf_atime * dot(cell[i].GravWorkTerm, grav_acc);
#endif
        /* limit the magnitude of the hydro dtinternalenergy */
        if(DtInternalEnergyEffCGS < 0) {
            double qfac = DMIN(0,DMAX(DMAX(-0.9, exp(DtInternalEnergyEffCGS*dtime/cell[i].InternalEnergy)-1.), All.MinEgySpec/cell[i].InternalEnergy-1.)); // equivalent to saying this wouldn't lower internal energy to below 10% in one timestep
            DtInternalEnergyEffCGS = DMAX(DtInternalEnergyEffCGS , qfac*cell[i].InternalEnergy/dtime );
            double u_gamma_minus_1 = (cell[i].gamma_eos_value()-1.) * cell[i].InternalEnergy, rho = cell[i].Density*All.cf_a3inv, pressure_thermalonly = u_gamma_minus_1 * rho;
            double vA = cell[i].Alfven_speed(), pressure_total = 0.5*vA*vA*rho + cell[i].Pressure*All.cf_a3inv;
            if(pressure_thermalonly < 0.05*pressure_total) {
                double DtInternalEnergyPdV = - u_gamma_minus_1 * (pp[i].Particle_DivVel*All.cf_a2inv); /* change from expansion in PdV term */
                DtInternalEnergyEffCGS = DMAX(DtInternalEnergyEffCGS , DMIN(DtInternalEnergyPdV, 0)); /* limit to PdV expansion change in limit where the thermal energy is small compared to the total */
            }
        }
        DtInternalEnergyEffCGS = DMIN(DtInternalEnergyEffCGS ,  1.e4*cell[i].InternalEnergy/dtime ); // equivalent to saying we cant massively enhance internal energy in a single timestep from the hydro work terms: should be big, since just numerical [shocks are real!]
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
        if(cell[i].CoolingIsOperatorSplitThisTimestep == 0 && DtInternalEnergyEffCGS > 0. &&
           cell[i].CRShock.available(All.Ti_Current) > 0. && cr_shock_thermal_donor(pp[i], cell[i])
#ifdef CHIMES
           && All.ChimesThermEvolOn
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING) && (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
           && !(cell[i].DelayTimeHII > 0.)
#endif
           ) {
            const double mass = cell[i].Mass;
            double payable_rate = DMIN(DtInternalEnergyEffCGS, cell[i].DtInternalEnergy);
#if defined(TWO_TEMPERATURE_PLASMA) && (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
            payable_rate -= DMAX(0., cell[i].DtInternalEnergy_FromConduction);
#endif
            /* Remove the work from the source seen by the implicit solver. */
            if(payable_rate > 0.) {
                const double budget = 0.5 * payable_rate * dtime * mass;
                const double payment = DMIN(cell[i].CRShock.remaining, budget);
                const double reduced_rate = DtInternalEnergyEffCGS - (payment / mass) / dtime;
                if(reduced_rate < DtInternalEnergyEffCGS) {
                    shock_debit.heating_rate_before_debit = DtInternalEnergyEffCGS;
                    DtInternalEnergyEffCGS = reduced_rate;
                    shock_debit.energy = payment;
                }
            }
        }
#endif
#ifdef OUTPUT_ENERGY_STEP_TRACE
        if(cell[i].CoolingIsOperatorSplitThisTimestep==0) {entry.estep_du_hydro = DtInternalEnergyEffCGS * dtime;} /* the hydro work the unsplit solve applies [code units] */
#endif
#ifdef RT_INFRARED
        if(cell[i].CoolingIsOperatorSplitThisTimestep==0) {
            const double ir_heating_rate = cell[i].InternalEnergy_FromIR_Pending / dtime;
            cell[i].InternalEnergy_FromIR_Pending = 0;
            DtInternalEnergyEffCGS += ir_heating_rate;
            shock_debit.heating_rate_before_debit += ir_heating_rate;
        } /* IR absorbed since the last cooling call, as a heating rate over this call: a real energy input, not a numerical hydro term, so it is added after the hydro-work limits */
#endif
        /* and convert to cgs before use in the cooling sub-routine */
        const double heating_rate_conversion = (UNIT_SPECEGY_IN_CGS/UNIT_TIME_IN_CGS) * (PROTONMASS_CGS/HYDROGEN_MASSFRAC);
        DtInternalEnergyEffCGS *= heating_rate_conversion;
        shock_debit.heating_rate_before_debit *= heating_rate_conversion;
        if(cell[i].CoolingIsOperatorSplitThisTimestep==0) {cell[i].DtInternalEnergy = DtInternalEnergyEffCGS;} // if unsplit, send this converted variable to cooling below
#endif
        return cooling_particle_solve<SplitMolec>(entry, pp, cell, abandon, split_final_state_out, jslot, stiff);
    } // closes if((dt>0)&&(cell[i].Mass>0)&&(pp[i].Type==0)) check
    return 0;
}

/* subroutine which actually sends the particle data to the cooling routine and updates the entropies */
COOLING_SOLVE_FUNCTION
int do_the_cooling_for_particle(int i, struct particle_data *pp, struct gas_cell_data *cell, struct CoolingAbandonQueue abandon)
{
    return do_the_cooling_for_particle_inline<false>(i, pp, cell, abandon);
}


/* The cooling solve of one cell and every update after it, from the record do_the_cooling_for_particle prepared. Returns 1
   if the solve stopped at the queue's budget and was queued (nothing has been committed to the cell), 0 once it is done. */
template <bool SplitMolec>
static COOLING_SOLVE_INLINE_FUNCTION
int cooling_particle_solve(struct CoolingReentry &entry, struct particle_data *pp, struct gas_cell_data *cell, struct CoolingAbandonQueue abandon, struct CoolingFinalState *split_final_state_out, int jslot, struct CoolingStiffQueue stiff)
{
    const int i = entry.i;
    const double dtime = entry.dtime, uold = entry.uold;
    CoolingShockDebit &shock_debit = entry.shock_debit;
#if defined(RADTRANSFER)
    int k;
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING) && (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
    const double uion=HIIRegion_Temp/(MEAN_MOLECULAR_WEIGHT_IONIZED*(GAMMA_DEFAULT-1.)*U_TO_TEMP_UNITS);
#endif
    {
        double unew, ne_in = 0, ne_out = 0;
#if !defined(CHIMES)
        ne_in = cell[i].Ne; /* this variable is not defined if chimes is on */
#endif
        struct CoolingFinalState docooling_state;
        const bool try_stiff_bail = (stiff.records != nullptr && stiff.jslots != nullptr
                                     && stiff.count != nullptr && stiff.capacity > 0 && jslot >= 0
                                     && !(cell[i].CoolingEvalBucket < (unsigned char)COOL_BKT_COUNT
                                          && cell[i].CoolingEvalBucket >= (unsigned char)stiff.known_stiff_min_bucket));
        int eval_budget = try_stiff_bail ? stiff.eval_budget : (abandon.records ? abandon.eval_budget : INT_MAX);
        bool in_stiff_stage = try_stiff_bail;
        int evals_used = 0;
        bool overflowed = false;
#ifdef OTH_P0_SCOREBOARD
        /* Sample every row on tiny calls and roughly one in 64 elsewhere.
         * Hash the persistent identity instead of sampling by local slot. */
        const bool sample_evals = abandon.eval_histogram &&
            (*abandon.eligible_count <= 64 || ((uint64_t(pp[i].ID) ^ (uint64_t(pp[i].ID) >> 13)) & 63u) == 0);
#else
        constexpr bool sample_evals = false;
#endif
        while(true) {
            ne_out = ne_in;
            unew = DoCooling_inline(uold, cell[i].Density * All.cf_a3inv, dtime, ne_in, &ne_out, i, pp, cell, shock_debit, &docooling_state, eval_budget,
                             ((abandon.record_eval_bkt || sample_evals) && eval_budget < INT_MAX) ? &evals_used : nullptr);
            if(unew != COOLING_SOLVE_ABANDONED) {break;}
            if(in_stiff_stage) {
                const int slot = Kokkos::atomic_fetch_add(stiff.count, 1);
                if(slot < stiff.capacity) {
                    stiff.records[slot] = entry;
                    stiff.jslots[slot] = jslot;
                    return 1;
                }
                /* Stiff queue full: continue seamlessly under the final host abandon queue. */
                in_stiff_stage = false;
                eval_budget = abandon.records ? abandon.eval_budget : INT_MAX;
                continue;
            }
#ifdef OTH_P0_SCOREBOARD
            if(sample_evals) {Kokkos::atomic_inc(abandon.eval_histogram + 4);}
#endif
            const int slot = Kokkos::atomic_fetch_add(abandon.count, 1);
            if(slot < abandon.capacity) {
                abandon.records[slot] = entry;
                if(abandon.record_eval_bkt) {cell[i].CoolingEvalBucket = (unsigned char)15;}
                return 1;
            }
            overflowed = true;
            eval_budget = INT_MAX; /* the queue is full: finish the solve here */
        }
#ifdef OTH_P0_SCOREBOARD
        if(sample_evals && !overflowed) {
            const int bin = evals_used <= 64 ? 0 : evals_used <= 128 ? 1 :
                            evals_used <= 200 ? 2 : evals_used <= 350 ? 3 : 4;
            Kokkos::atomic_inc(abandon.eval_histogram + bin);
        }
#endif
        if(abandon.record_eval_bkt && abandon.records) {
            cell[i].CoolingEvalBucket = overflowed ? (unsigned char)15 : cooling_evals_to_bucket(evals_used);
        }
        const double u_after_docooling = unew;
#if defined(GALSF_EFFECTIVE_EQS) || defined(TWO_TEMPERATURE_PLASMA)
        docooling_state.valid = 0;
#endif
        bool cooling_failed = gizmo_gpu_device_has_error();
        KOKKOS_IF_ON_HOST((
            if(gizmo_controlled_stop_local_reason()) {cooling_failed = true;}
        ))
        if(cooling_failed) {
#if defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(COOLING_OPERATOR_SPLIT)
            cell[i].DtInternalEnergy = entry.saved_dtu_subcycle;
#elif defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
            cell[i].DtInternalEnergy = entry.original_thermal_rate;
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT) && defined(RT_INFRARED)
            cell[i].InternalEnergy_FromIR_Pending = entry.original_ir_heat;
#endif
            return -1;
        }
#if !defined(CHIMES)
        cell[i].Ne = ne_out; /* update the free electron variable */
#endif

#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2) && defined(GALSF_FB_FIRE_RT_HIIHEATING) /* for older model, set internal energy to minimum level if marked as ionized by stars */
        if(cell[i].DelayTimeHII > 0)
        {
            docooling_state.valid = 0;
            if(unew<uion) {unew=uion; if(cell[i].DtInternalEnergy<0) cell[i].DtInternalEnergy=0;}
#ifndef CHIMES
            cell[i].Ne = 1.0 + 2.0*yhelium(i, pp); /* fully ionized. note that this gives Ne as free electron fraction per H */
#ifndef COOL_GRACKLE
            cell[i].HI = 0; cell[i].MeanMolecularWeight = MEAN_MOLECULAR_WEIGHT_IONIZED; /* fully ionized, as assumed for the ionized-energy floor above */
            cell[i].Temperature = cell[i].gas_temperature_from_u(unew);
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
            cell[i].u_anchor = unew;
#endif
#endif
#endif
        }
#endif


#if defined(SINK_THERMALFEEDBACK)
        if(cell[i].Injected_Sink_Energy) {unew += cell[i].Injected_Sink_Energy / cell[i].Mass; cell[i].Injected_Sink_Energy = 0;}
#endif

#if defined(RADTRANSFER) /* account for cooling radiation which should, according to our modules, come out in certain bands */
        double nHcgs = cell[i].nHcgs(); /* hydrogen number dens in cgs units */
        double ratefact = (C_LIGHT_CODE_REDUCED/C_LIGHT_CODE) * nHcgs * nHcgs / (cell[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS) * (dtime*UNIT_TIME_IN_CGS) / (UNIT_SPECEGY_IN_CGS) * cell[i].Mass; /* need to account for RSOL factors in emission/absorption rates */
        double de_rad_tot_final = 0, de_rad_tot = 0; for(k=0;k<N_RT_FREQ_BINS;k++) {de_rad_tot += cell[i].Lambda_RadiativeCooling_toRHDBins[k] * ratefact;} /* energy gained by gas needs to be subtracted from radiation. positive lambda means gas cooling (gas energy loss, so radiation energy gain, so positive here) */

        for(k=0;k<N_RT_FREQ_BINS;k++)
        {
            if((fabs(cell[i].Lambda_RadiativeCooling_toRHDBins[k]) > MIN_REAL_NUMBER) && (fabs(de_rad_tot) > MIN_REAL_NUMBER))
            {
                double de_rad = cell[i].Lambda_RadiativeCooling_toRHDBins[k] * ratefact; /* energy gained by gas needs to be subtracted from radiation. positive lambda means gas cooling (gas energy loss, so radiation energy gain, so positive here) */
                if(fabs(de_rad) > MIN_REAL_NUMBER)
                {
                    /* the cooling solve has charged the gas c/c_tilde times this, whatever heating it also received, so the return is not limited by the gas's net energy change: only kept from emptying the band or running away */
                    double de_rad_min = DMIN(-0.99*cell[i].Rad_E_gamma[k], 0); // don't let the radiation loss take all the radiation energy into negative
                    double de_rad_max = DMAX(10.*unew*cell[i].Mass, 0); // don't let the radiation gain take more than some large factor times the current energy
                    de_rad = DMAX(DMIN(de_rad, de_rad_max), de_rad_min); // limit de_rad appropriately
                    if(fabs(de_rad) > MIN_REAL_NUMBER)
                    {
                        de_rad_tot_final += de_rad; // add to our running total
#if defined(RT_INFRARED) && !(defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH))
                        if(k==RT_FREQ_BIN_INFRARED) {cell[i].Radiation_Temperature = cell[i].Radiation_Temperature_CoolingWeighted;} // need to also update the IR band temperature measure
#endif
                        double Rad_E_gamma_before = cell[i].Rad_E_gamma[k]; // save for immediate use below
#if !(defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH))
                        cell[i].Rad_E_gamma[k] += de_rad; /* energy gained by gas is lost here (or vice versa if dust is acting as a net coolant) */
                        cell[i].Rad_E_gamma_Pred[k] = cell[i].Rad_E_gamma[k]; /* updated drifted */
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
                        cbe_rad_absorb_external_delta(i,k,de_rad,
#ifdef RT_INFRARED
                            (k==RT_FREQ_BIN_INFRARED ? cell[i].Radiation_Temperature_CoolingWeighted : cell[i].temperature()),
#else
                            cell[i].temperature(),
#endif
                            pp,cell);
#endif
#if defined(RT_EVOLVE_INTENSITIES)
                        { /* emission is isotropic: each of the N bins gets de_rad/N of energy. absorption takes the same fraction from every bin, keeping them positive and the angular shape intact */
                            int k_tmp; double e_bins=0; for(k_tmp=0;k_tmp<N_RT_INTENSITY_BINS;k_tmp++) {e_bins += RT_INTENSITY_BINS_DOMEGA*cell[i].Rad_Intensity[k][k_tmp];}
                            double f_keep = (e_bins > 0) ? DMAX(e_bins+de_rad, 0)/e_bins : 1;
                            for(k_tmp=0;k_tmp<N_RT_INTENSITY_BINS;k_tmp++) {if(de_rad > 0) {cell[i].Rad_Intensity[k][k_tmp] += de_rad/(4.*M_PI); cell[i].Rad_Intensity_Pred[k][k_tmp] += de_rad/(4.*M_PI);} else {cell[i].Rad_Intensity[k][k_tmp] *= f_keep; cell[i].Rad_Intensity_Pred[k][k_tmp] *= f_keep;}}
                        }
#endif
                        int kv; // add leading-order relativistic corrections here, accounting for gas motion in the addition/subtraction to the flux
#if defined(RT_EVOLVE_FLUX)
                        double corrfac = 0; if(Rad_E_gamma_before > 0 && cell[i].Rad_E_gamma[k] > 0) {corrfac = cell[i].Rad_E_gamma[k] / (MIN_REAL_NUMBER + Rad_E_gamma_before);}
                        if(corrfac > 0) {cell[i].Rad_Flux[k] *= corrfac; cell[i].Rad_Flux_Pred[k] *= corrfac;} else {for(kv=0;kv<3;kv++) {double fluxfac = RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS*cell[i].VelPred[kv]/All.cf_atime * de_rad; cell[i].Rad_Flux[k][kv] += fluxfac; cell[i].Rad_Flux_Pred[k][kv] += fluxfac;}}
#endif
                        const double frame_fac = RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS / (C_LIGHT_CODE_REDUCED/C_LIGHT_CODE); /* 1 in the mixed frame; 0 in the comoving frame, where emission is isotropic in the fluid frame and gives no back-reaction */
                        double momfac = 1. - frame_fac * de_rad / (cell[i].Mass * C_LIGHT_CODE*C_LIGHT_CODE_REDUCED); // back-reaction on gas from emission [note peculiar units here, its b/c of how we fold in the existing value of v and tilde[u] in our derivation - one rsol factor in denominator needed]
                        pp[i].dp += pp[i].Vel * ((momfac - 1.) * cell[i].Mass); pp[i].Vel *= momfac; cell[i].VelPred *= momfac;
                    }
                }
            }
        }

#if defined(RT_CHEM_PHOTOION)
        if(de_rad_tot_final != 0.0) { docooling_state.valid = 0; }
#endif
#endif // done with RHD-cooling block update


        /* InternalEnergy, InternalEnergyPred, Pressure, ne are now immediately updated; however, if COOLING_OPERATOR_SPLIT
         is set, then DtInternalEnergy carries information from the hydro loop which is only half-stepped here, so is -not- updated.
         if the flag is not set (default), then the full hydro-heating is accounted for in the cooling loop, so it should be re-zeroed here */
        cell[i].InternalEnergy = unew;
        cell[i].InternalEnergyPred = cell[i].InternalEnergy;
#ifdef OUTPUT_ENERGY_STEP_TRACE
        KOKKOS_IF_ON_HOST((ledger_add(LEDGER_E_COOL, pp[i].Mass * (unew - entry.estep_u_in - entry.estep_du_hydro), pp[i].ID);))
#endif

#ifdef TWO_TEMPERATURE_PLASMA
        /* 2-T plasma post-cooling update. Two operations, in order:
           (1) Apply the radiative delta to u_e. Of the cooling-step Δu_total =
               unew - uold, the hydro work component went to ions (default
               f_e=0); the radiative component went to electrons. The cooling
               iteration already evaluated rates at T_e (see the lambda above)
               so this is consistent.
           (2) Spitzer analytic e-i equilibration: redistributes (u_e, u_i)
               at fixed total via exp(-alpha*dt) decay of (T_e - T_i).
           n_i (ion number density used in both energy partition and Spitzer
           rate denominator alpha = (1 + n_e/n_i) nu_eq) = n_H + n_He = n_H * (1
           + yhelium), independent of ionization state since each helium nucleus
           contributes one heavy particle to the kinetic energy budget. */
        {
            const double rho_phys     = cell[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS;
            const double n_e_phys     = cell[i].n_e_cell;
            const double nH_phys      = cell[i].nHcgs();
            const double n_i_phys     = nH_phys * (1.0 + yhelium(i, pp));
            const double dt_phys      = dtime * UNIT_TIME_IN_CGS;
            const double u_old_code   = uold; /* start-of-step total u in code units */
            const double u_e_old_code = cell[i].u_e_cell;
            /* hydro_du in code units: matches the value the rootfind absorbed. */
            const double nHcgs_local  = nH_phys;
            const double ratefact     = (nHcgs_local * nHcgs_local) / rho_phys;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
            const bool unsplit = cell[i].CoolingIsOperatorSplitThisTimestep == 0;
            const double hydro_du_cgs = unsplit ? ratefact * cell[i].DtInternalEnergy * dt_phys / nHcgs_local : 0.;
#else
            const double hydro_du_cgs = ratefact * cell[i].DtInternalEnergy * dt_phys / nHcgs_local;
#endif
            const double hydro_du_code = hydro_du_cgs / UNIT_SPECEGY_IN_CGS;
            const double du_total_code = cell[i].InternalEnergy - u_old_code;
            const double du_rad_code   = du_total_code - hydro_du_code;
            /* (1) absorb radiative delta into u_e (always to electrons), plus
               fraction f_e of NON-conduction hydro dissipation, plus the
               full conduction contribution (Spitzer-Härm electron heat under
               TWO_TEMPERATURE_PLASMA bit 2). f_e=0 default -> only radiative
               + conduction (if bit 2 active); f_e=1 -> electrons absorb full du. */
            const double f_e_shock     = All.TwoTemp_ShockElectronFraction;
#if (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
            const double cond_du_code = unsplit ? cell[i].DtInternalEnergy_FromConduction * dtime : 0.;
#else
            const double cond_du_cgs = ratefact * cell[i].DtInternalEnergy_FromConduction * dt_phys / nHcgs_local;
            const double cond_du_code = cond_du_cgs / UNIT_SPECEGY_IN_CGS;
#endif
            const double noncond_du_code = hydro_du_code - cond_du_code;
            double u_e_intermediate    = u_e_old_code + du_rad_code + f_e_shock * noncond_du_code + cond_du_code;
#else
            double u_e_intermediate    = u_e_old_code + du_rad_code + f_e_shock * hydro_du_code;
#endif
            if(!(u_e_intermediate > 0)) {u_e_intermediate = 1e-30 * (u_e_old_code > 0 ? u_e_old_code : 1.0);}
            const double T_e_before = two_temp_T_e_from_u_e(u_e_intermediate, rho_phys, n_e_phys);
            /* (2) Spitzer analytic relaxation at fixed u_total */
            const double u_e_new = two_temp_relax_step(cell[i].InternalEnergy, u_e_intermediate,
                                                       n_e_phys, n_i_phys, rho_phys, dt_phys);
            cell[i].u_e_cell = u_e_new;
            cell[i].T_e_cell = two_temp_T_e_from_u_e(u_e_new, rho_phys, n_e_phys);
        }
#endif

#ifndef COOLING_OPERATOR_SPLIT
#ifdef TRANSPORT_SUBCYCLE_COOLING
        cell[i].DtInternalEnergy = entry.saved_dtu_subcycle; /* preserve code-units DtInternalEnergy across sub-steps; zeroed once after the subcycle loop */
#else
        if(cell[i].CoolingIsOperatorSplitThisTimestep==0) {cell[i].DtInternalEnergy=0;} // if unsplit, zero the internal energy change here
#endif
#endif

#if !defined(GALSF_ISMDUSTCHEM_MODEL)
        if constexpr (SplitMolec) {
#ifdef COOL_MOLECFRAC_NONEQM
            if(split_final_state_out) {
                if(docooling_state.valid
                   && cell[i].InternalEnergy == u_after_docooling
                   && docooling_state.temperature > 0.0
                   && isfinite(docooling_state.temperature)) {
                    *split_final_state_out = docooling_state;
                } else {
                    split_final_state_out->valid = 0;
                }
            }
#else
            (void)split_final_state_out;
#endif
        } else {
            (void)split_final_state_out;
#ifdef COOL_MOLECFRAC_NONEQM
            {
                const struct CoolingFinalState *fs_opt =
                    (docooling_state.valid
                     && cell[i].InternalEnergy == u_after_docooling
                     && docooling_state.temperature > 0.0
                     && isfinite(docooling_state.temperature))
                    ? &docooling_state : nullptr;
                update_explicit_molecular_fraction_impl(i, 0.5*dtime*UNIT_TIME_IN_CGS, pp, cell, fs_opt); // if we're doing the H2 explicitly with this particular model, we update it in two half-steps before and after the main cooling step
            }
#endif

#if defined(GALSF_FB_FIRE_RT_HIIHEATING) /* count off time which has passed since ionization 'clock' */
            if(cell[i].DelayTimeHII > 0) {
                cell[i].DelayTimeHII -= dtime;
#if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION))
                if(cell[i].DelayTimeHII <= 0) {cell[i].DelayTimeHII = -DMAX(fabs(cell[i].DelayTimeHII),fabs(dtime));} // in new versions, allow this to run over to a negative number as a flag to reset the value at the beginning of the -next- timestep
#endif
            }
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
            if(cell[i].DelayTimeHII < 0) {cell[i].DelayTimeHII = 0;} // older versions simply dont allow negative values here
#endif
#endif // GALSF_FB_FIRE_RT_HIIHEATING
        }
#else
        (void)split_final_state_out;
#endif // !defined(GALSF_ISMDUSTCHEM_MODEL)
        (void)u_after_docooling;
        (void)docooling_state;

#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
        cell[i].CRShockCoolingPayment = shock_debit.energy;
#endif
    }
    return 0;
}


#ifndef CHIMES
#ifdef COOL_METAL_LINES_BY_SPECIES
KOKKOS_INLINE_FUNCTION
static double cooling_gas_phase_Z(int k, int target, const struct particle_data *pp, const struct gas_cell_data *cell)
{
    if(target < 0) {return All.SolarAbundances[k];}
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    return (k < NUM_ISMDUSTCHEM_ELEMENTS) ? DMAX(0., pp[target].Metallicity[k] - cell[target].ISMDustChem_Dust_Metal[k]) : 0.0;
#else
    (void)cell;
    return pp[target].Metallicity[k];
#endif
}
struct MetalLineCellCache {
    int valid;
    long ix0_off;
    long ix1_off;
    double dx;
    double mdx;
    double dz;
    double mdz;
    double z_wt[NUM_LIVE_SPECIES_FOR_COOLTABLES];
};
static KOKKOS_INLINE_FUNCTION void metal_line_cell_cache_init(struct MetalLineCellCache &mc, double nHcgs, int target, const struct particle_data *pp, const struct gas_cell_data *cell)
{
    mc.valid = 0;
    if(!(nHcgs > 0.0 && isfinite(nHcgs))) {return;}
    const int ixmax = 40, iymax = 175;
    const long i_T = iymax + 1;
    double dz = 0.0, mdz = 1.0;
    if(All.ComovingIntegrationOn && All.SpeciesTableInUse < 48) {
        dz = log10(1.0 / All.Time) * 48.0;
        dz = dz - (int)dz;
        mdz = 1.0 - dz;
    }
    double dx = (log10(nHcgs) - (-8.0)) / (0.0 - (-8.0)) * ixmax;
    if(!(dx >= 0.0)) {dx = 0.0;} else if(dx > ixmax) {dx = ixmax;}
    const int ix0 = (int)dx;
    const int ix1 = (ix0 + 1 > ixmax) ? ixmax : (ix0 + 1);
    dx = dx - ix0;
    mc.ix0_off = (long)ix0 * i_T;
    mc.ix1_off = (long)ix1 * i_T;
    mc.dx = dx;
    mc.mdx = 1.0 - dx;
    mc.dz = dz;
    mc.mdz = mdz;
    const double inv_zfac = All.SolarAbundances[0] / 0.0127;
    const int N_species_active = (int)NUM_LIVE_SPECIES_FOR_COOLTABLES;
    mc.z_wt[0] = 0.0;
    for(int k = 1; k < N_species_active; ++k) {
        mc.z_wt[k] = cooling_gas_phase_Z(k + 1, target, pp, cell) * inv_zfac / All.SolarAbundances[k + 1];
    }
    mc.valid = 1;
}
static KOKKOS_FUNCTION double GetCoolingRateWSpeciesCached(double nHcgs, double logT, int target, const struct MetalLineCellCache &mc);
static KOKKOS_FUNCTION double GetCoolingRateWSpeciesCell(double nHcgs, double logT, int target, const struct particle_data *pp, const struct gas_cell_data *cell);
#endif
struct CoolingCRHeatCache {
    int valid;
    int evals; /* temperature and abundance iterations charged to this solve */
    int eval_budget;
    double had_sum;
    double coul_sum;
    /* T-independent cell invariants hoisted once per DoCooling solve (bitwise identical to per-eval computation). */
    int cell_valid;
    double T_cmb_radeff;
    double local_gammamultiplier;
#if defined(COOL_LOW_TEMPERATURES)
    double column_cgs;
    double gradv_norm_kms_pc;
    struct CoolingChemCellCache chem_cache;
#endif
#if defined(COOL_METAL_LINES_BY_SPECIES)
    struct MetalLineCellCache metal_cache;
#endif
#if defined(RT_INFRARED)
    double surface_density_fromcenter;
    struct rt_ir_gas_cell_state ir_gas_st;
#if defined(COOL_LOW_TEMPERATURES)
    struct dust_dE_cooling_cell_invariants dust_dE_inv;
#endif
#endif
#if defined(RT_CHEM_PHOTOION)
    double rt_ion_sums[3];
    double neb_ion_local;
    double rt_ion_n_gamma[N_RT_FREQ_BINS];
#endif
};
static COOLING_NOINLINE_FUNCTION double CoolingRate_cached(double logT, double rho, double n_elec_guess, double *n_elec_eval, int target, struct particle_data *pp, struct gas_cell_data *cell, CoolingCRHeatCache *cr_cache, double prefetched_T = -1.0);
static COOLING_NOINLINE_FUNCTION double CoolingRateFromU_cached(double u, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell, CoolingCRHeatCache *cr_cache);
#endif

/* returns new internal energy per unit mass.
 * Arguments are passed in code units, density is proper density.
 */
static COOLING_DOCOOLING_FUNCTION
double DoCooling_inline(double u_old, double rho, double dt, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell, CoolingShockDebit &shock_debit, struct CoolingFinalState *final_state_out, int eval_budget, int *evals_out)
{
    double u, du; u=0; du=0;
    if(evals_out) { *evals_out = 0; }
    if(final_state_out) { final_state_out->valid = 0; }
    if(rho <= 0 || dt == 0) {return DMAX(u,All.MinEgySpec);}

#ifdef COOL_GRACKLE
#ifndef COOLING_OPERATOR_SPLIT
    /* because grackle uses a pre-defined set of libraries, we can't properly incorporate the hydro heating
     into the cooling subroutine. instead, we will use the approximate treatment below to split the step */
    if(cell[target].CoolingIsOperatorSplitThisTimestep==0)
    {
        du = dt * cell[target].DtInternalEnergy / ( (UNIT_SPECEGY_IN_CGS/UNIT_TIME_IN_CGS) * (PROTONMASS_CGS/HYDROGEN_MASSFRAC));
        u_old += 0.5*du;
        u = CallGrackle(u_old, rho, dt, ne_guess, target, 0);
        /* now we attempt to correct for what the solution would have been if we had included the remaining half-step heating
         term in the full implicit solution. The term "r" below represents the exact solution if the cooling function has
         the form d(u-u0)/dt ~ -a*(u-u0)  around some u0 which is close to the "ufinal" returned by the cooling routine,
         to which we then add the heating term from hydro and compute the solution over a full timestep */
        double r=u/u_old; if(r>1) {r=1/r;} if(fabs(r-1)>1.e-4) {r=(r-1)/log(r);} r=DMAX(0,DMIN(r,1));
        du *= 0.5*r; if(du<-0.5*u) {du=-0.5*u;} u+=du;
    }
    else
#endif
    {
    /* with full operator splitting (or when the kick has already applied this step's hydro work) we just call grackle
     normally. note this is usually fine, but can lead to artificial noise at high densities and low temperatures, especially
     if something like artificial pressure (but not temperature) floors are used such that the temperature gets
     'contaminated' by the pressure terms */
    u = CallGrackle(u_old, rho, dt, ne_guess, target, 0);
    }
    if(ne_eval) {*ne_eval = cell[target].Ne;} /* the electron abundance grackle just solved, which CallGrackle saved; the caller stores what comes back here */
    return DMAX(u,All.MinEgySpec);
#endif
#ifdef SGCHEM_ACTS_ON_GAS
    return sgchem_docooling(pp, cell, target, u_old, dt, ne_eval);
#endif

#ifdef CHIMES
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    if(gizmo_controlled_stop_local_reason()) {return u_old;}
#endif
    chimes_update_gas_vars(target, pp, cell);
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    ChimesGasVars[target].hydro_timestep = (ChimesFloat) (dt * UNIT_TIME_IN_CGS);
#endif

    /* Call CHIMES to evolve the chemistry and temperature over
     * the hydro timestep. */
    auto &gas = ChimesGasVars[target];
    auto solved_specific_energy = [&]() {
        const double mu = calculate_mean_molecular_weight(&gas, &ChimesGlobalVars);
        const double u_cgs = (double) gas.temperature * BOLTZMANN_CGS / ((cell[target].gamma_eos_value() - 1.) * PROTONMASS_CGS * mu);
        return u_cgs / UNIT_SPECEGY_IN_CGS;
    };
#if !defined(COOLING_OPERATOR_SPLIT) && defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    if(shock_debit.energy > 0.) {
        const double density_cgs = rho * UNIT_DENSITY_IN_CGS;
        const double rate_conversion = chimes_heating_rate_conversion(density_cgs);
        const ChimesFloat uncharged_heating_rate = (ChimesFloat) (rate_conversion * shock_debit.heating_rate_before_debit);
        const double energy_per_rate = (double) gas.hydro_timestep * cell[target].Mass / (density_cgs * UNIT_SPECEGY_IN_CGS);
        ChimesFloat reduced_rate = (ChimesFloat) ((double) uncharged_heating_rate - shock_debit.energy / energy_per_rate);
        double applied_debit = ((double) uncharged_heating_rate - reduced_rate) * energy_per_rate;
        for(int rounding_step = 0; rounding_step < 3 && applied_debit > shock_debit.energy; rounding_step++) {
            reduced_rate = std::nextafter(reduced_rate, uncharged_heating_rate);
            applied_debit = ((double) uncharged_heating_rate - reduced_rate) * energy_per_rate;
        }

        bool complete = false;
        if(gas.hydro_timestep > 0. && applied_debit > 0. && applied_debit <= shock_debit.energy) {
            const ChimesFloat initial_temperature = gas.temperature;
            ChimesFloat initial_abundances[CHIMES_TOTSIZE];
            const int count = ChimesGlobalVars.totalNumberOfSpecies;
            std::copy_n(gas.abundances, count, initial_abundances);
            const int ordinary_floor_mode = gas.temp_floor_mode;
            gas.constant_heating_rate = reduced_rate;
            gas.temp_floor_mode = 0; /* continue the paid solve through contact with the temperature floor */
            complete = chimes_network(&gas, &ChimesGlobalVars);
            gas.temp_floor_mode = ordinary_floor_mode;
            const bool stopped = gizmo_controlled_stop_local_reason();
            complete = complete && !stopped && std::all_of(gas.abundances, gas.abundances + count,
                [](ChimesFloat abundance) {return std::isfinite(abundance);});
            if(complete) {
                const double paid_u = solved_specific_energy();
                complete = std::isfinite(paid_u) && gas.temperature > gas.TempFloor && paid_u > All.MinEgySpec;
            }
            if(complete) {
                shock_debit.energy = applied_debit;
                cell[target].DtInternalEnergy = shock_debit.heating_rate_before_debit -
                    ((double) uncharged_heating_rate - reduced_rate) / rate_conversion;
            } else {
                gas.temperature = initial_temperature;
                std::copy_n(initial_abundances, count, gas.abundances);
                if(stopped) {return u_old;}
            }
        }
        if(!complete) {
            shock_debit.energy = 0.;
            gas.constant_heating_rate = uncharged_heating_rate;
            cell[target].DtInternalEnergy = shock_debit.heating_rate_before_debit;
            chimes_network(&gas, &ChimesGlobalVars);
        }
    } else
#endif
    {
        chimes_network(&gas, &ChimesGlobalVars);
    }

#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    if(gizmo_controlled_stop_local_reason()) {return u_old;}
#endif

    // Compute updated internal energy
    u = solved_specific_energy();

#ifdef CHIMES_TURB_DIFF_IONS 
    chimes_update_turbulent_abundances(target, 1, pp, cell); 
#endif 

    u = DMAX(u, All.MinEgySpec);
    chimes_cache_solved_state(target, u, cell); /* the rest of the code reads the chemistry from the cell, at the energy the cell will hold */
    return u;

#else // CHIMES

    int iter=0, iter_upper=0, iter_lower=0, iter_condition = 0, maxiter_uplo=10*MAXITER; double LambdaNet, ratefact, u_upper, u_lower;
    rho *= UNIT_DENSITY_IN_CGS;	/* convert to physical cgs units */
    u_old *= UNIT_SPECEGY_IN_CGS;
    double u_min = All.MinEgySpec * UNIT_SPECEGY_IN_CGS;
    dt *= UNIT_TIME_IN_CGS;
    double nHcgs = HYDROGEN_MASSFRAC * rho / PROTONMASS_CGS;	/* hydrogen number dens in cgs units */
    ratefact = nHcgs * nHcgs / rho;
#ifdef RT_INFRARED
    const double Tdust_entry = cell[target].Dust_Temperature; /* the dust solve starts from the stored dust temperature and writes its answer back: each trial energy starts it from the start-of-step value, not from the previous trial's */
#endif
    CoolingCRHeatCache cr_heat_cache;
    cr_heat_cache.valid = 0;
    cr_heat_cache.evals = 0;
    cr_heat_cache.eval_budget = eval_budget;
    cr_heat_cache.cell_valid = 0;
#if defined(COOL_LOW_TEMPERATURES)
    cr_heat_cache.chem_cache.valid = 0;
#ifdef SIMPLE_STEADYSTATE_CHEMISTRY
    cr_heat_cache.chem_cache.sc.valid = 0;
#endif
#endif
#if defined(COOL_METAL_LINES_BY_SPECIES)
    cr_heat_cache.metal_cache.valid = 0;
#endif
    if(target >= 0) {
        cr_heat_cache.cell_valid = 1;
        cr_heat_cache.T_cmb_radeff = get_background_radiation_temperature_for_emission_corrections(target, cell);
        cr_heat_cache.local_gammamultiplier = return_local_gammamultiplier(target, cell);
#if defined(COOL_LOW_TEMPERATURES)
        cr_heat_cache.column_cgs = evaluate_NH_from_GradRho(cell[target].Gradients.Density, pp[target].KernelRadius, cell[target].Density, pp[target].NumNgb, 1, target, pp) * UNIT_SURFDEN_IN_CGS;
        cr_heat_cache.gradv_norm_kms_pc = cell[target].velocity_gradient_norm() * UNIT_VEL_IN_KMS / UNIT_LENGTH_IN_PC;
        cr_heat_cache.chem_cache.zeta_cr = Get_CosmicRayIonizationRate_cgs(target, pp, cell);
        cr_heat_cache.chem_cache.valid = 1;
#ifdef SIMPLE_STEADYSTATE_CHEMISTRY
        simple_chem_cell_cache_init(cr_heat_cache.chem_cache.sc, target, nHcgs, cr_heat_cache.chem_cache.zeta_cr, pp, cell);
#endif
#endif
#if defined(COOL_METAL_LINES_BY_SPECIES)
        metal_line_cell_cache_init(cr_heat_cache.metal_cache, nHcgs, target, pp, cell);
#endif
#if defined(RT_INFRARED)
        cr_heat_cache.surface_density_fromcenter = 0.5 * (cell[target].Density * All.cf_a3inv) * (pp[target].Get_Particle_Size() * All.cf_atime);
        rt_ir_gas_cell_state_init(target, pp, cell, &cr_heat_cache.ir_gas_st);
#if defined(COOL_LOW_TEMPERATURES)
        cr_heat_cache.dust_dE_inv = dust_dE_cooling_make_cell_invariants(target, pp, cell);
#endif
#endif
#if defined(RT_CHEM_PHOTOION)
        cooling_rt_photoion_band_sums(target, cell,
                                      &cr_heat_cache.rt_ion_sums[0],
                                      &cr_heat_cache.rt_ion_sums[1],
                                      &cr_heat_cache.rt_ion_sums[2],
                                      &cr_heat_cache.neb_ion_local,
                                      cr_heat_cache.rt_ion_n_gamma);
#endif
    }
#if (defined(COSMIC_RAY_FLUID) || defined(COSMIC_RAY_SUBGRID_LEBRON)) && (N_CR_PARTICLE_BINS > 2) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
    if(target >= 0) {
        CR_gas_heating_precompute(target, nHcgs, pp, cell, &cr_heat_cache.had_sum, &cr_heat_cache.coul_sum);
        cr_heat_cache.valid = 1;
    }
#endif
    /* Preserve trial outputs across a queued solve or an in-place retry on queue overflow. */
    const bool budgeted = eval_budget < INT_MAX;
    const double ne_eval_entry = budgeted ? *ne_eval : 0.;
#ifdef RT_INFRARED
    const MyFloat entry_trad_weighted = budgeted ? cell[target].Radiation_Temperature_CoolingWeighted : 0;
    const MyFloat entry_lambda_ir = budgeted ? cell[target].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_INFRARED] : 0;
#endif
#ifdef RT_NUV
    const MyFloat entry_lambda_nuv = budgeted ? cell[target].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_NUV] : 0;
#endif
#ifdef OUTPUT_MOLECULAR_FRACTION
    const MyFloat entry_fmol = budgeted ? cell[target].MolecularMassFraction : 0;
#endif
#ifdef OUTPUT_COOLRATE_DETAIL
    const MyFloat entry_cooling_rate = budgeted ? cell[target].CoolingRate : 0;
    const MyFloat entry_heating_rate = budgeted ? cell[target].HeatingRate : 0;
    const MyFloat entry_metal_cooling_rate = budgeted ? cell[target].MetalCoolingRate : 0;
#if defined(GALSF_ISMDUSTCHEM_MODEL) && defined(GALSF_ISMDUSTCHEM_HIGHTEMPDUSTCOOLING)
    const MyFloat entry_dust_cooling_rate = budgeted ? cell[target].DustCoolingRate : 0;
#endif
    const MyFloat entry_pe_heating_rate = budgeted ? cell[target].PElecHeatingRate : 0;
    const MyFloat entry_net_heating_rate = budgeted ? cell[target].NetHeatingRateQ : 0;
    const MyFloat entry_hydro_heating_rate = budgeted ? cell[target].HydroHeatingRate : 0;
#endif
    auto over_budget = [&]() { return cr_heat_cache.evals > eval_budget; };
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    const CoolingShockDebit entry_shock_debit = shock_debit;
    const double entry_dtu = cell[target].DtInternalEnergy;
#endif
    auto abandon_solve = [&]() {
        *ne_eval = ne_eval_entry;
#ifdef RT_INFRARED
        cell[target].Radiation_Temperature_CoolingWeighted = entry_trad_weighted;
        cell[target].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_INFRARED] = entry_lambda_ir;
#endif
#ifdef RT_NUV
        cell[target].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_NUV] = entry_lambda_nuv;
#endif
#ifdef OUTPUT_MOLECULAR_FRACTION
        cell[target].MolecularMassFraction = entry_fmol;
#endif
#ifdef OUTPUT_COOLRATE_DETAIL
        cell[target].CoolingRate = entry_cooling_rate;
        cell[target].HeatingRate = entry_heating_rate;
        cell[target].MetalCoolingRate = entry_metal_cooling_rate;
#if defined(GALSF_ISMDUSTCHEM_MODEL) && defined(GALSF_ISMDUSTCHEM_HIGHTEMPDUSTCOOLING)
        cell[target].DustCoolingRate = entry_dust_cooling_rate;
#endif
        cell[target].PElecHeatingRate = entry_pe_heating_rate;
        cell[target].NetHeatingRateQ = entry_net_heating_rate;
        cell[target].HydroHeatingRate = entry_hydro_heating_rate;
#endif
#ifdef RT_INFRARED
        cell[target].Dust_Temperature = Tdust_entry;
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
        shock_debit = entry_shock_debit;
        cell[target].DtInternalEnergy = entry_dtu;
#endif
        return COOLING_SOLVE_ABANDONED;
    };
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    do {
#endif
    u = u_upper = u_lower =  u_old; /* initialize values */
#ifdef TWO_TEMPERATURE_PLASMA
    /* 2-T plasma: the radiative cooling rate is physically a function of
       T_e, not T_total. Inside the rootfind we track T_e implicitly: of the
       trial du, the hydro-source portion goes to ions and the remaining
       radiative portion goes to electrons (default f_e=0).
       u_e_trial = u_e_old + (du - hydro_du), and T_e_trial = (2/3) rho
       u_e_trial / (n_e k_B). Pass T_e_trial in place of T_total to CoolingRate
       so all rate components (line cooling, free-free, recombination, photo-
       heating, Compton) automatically use the electron temperature. The hydro-
       source addition inside CoolingRate (Q += DtInternalEnergy/nHcgs) is
       T-independent and is preserved unchanged. The bisection still converges
       since dT_e/du > 0 (same monotonicity as the single-T case). */
    const double u_e_old_cgs_2T = cell[target].u_e_cell * UNIT_SPECEGY_IN_CGS;
    const double n_e_phys_2T    = cell[target].n_e_cell;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    const bool unsplit_2T      = cell[target].CoolingIsOperatorSplitThisTimestep == 0;
    const double hydro_du_2T    = unsplit_2T ? ratefact * cell[target].DtInternalEnergy * dt / nHcgs : 0.;
#else
    const double hydro_du_2T    = ratefact * cell[target].DtInternalEnergy * dt / nHcgs;
#endif
    /* Fraction of hydro dissipation deposited into electrons. f_e=0 (default,
       collisionless-shock limit, ions absorb all dissipation) recovers pure
       (du - hydro_du) for u_e_trial; f_e=1 makes electrons absorb the same du as
       u_total (single-fluid limit). */
    const double f_e_2T         = All.TwoTemp_ShockElectronFraction;
    /* Under bit 2 of TWO_TEMPERATURE_PLASMA, conduction is electron heat
       (Spitzer-Härm) and routes 100% to u_e regardless of f_e. The non-
       conduction hydro work continues to follow f_e. Conduction's contribution
       is captured separately in the hydro pair loop and stored in
       cell.DtInternalEnergy_FromConduction. */
#if (TWO_TEMPERATURE_PLASMA & 4) && defined(CONDUCTION)
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    const double cond_du_2T       = unsplit_2T ? cell[target].DtInternalEnergy_FromConduction * (UNIT_SPECEGY_IN_CGS / UNIT_TIME_IN_CGS) * dt : 0.;
#else
    const double cond_du_2T = ratefact * cell[target].DtInternalEnergy_FromConduction * dt / nHcgs;
#endif
    const double noncond_du_2T    = hydro_du_2T - cond_du_2T;
    const double hydro_du_to_e_2T = f_e_2T * noncond_du_2T + cond_du_2T;
#else
    const double hydro_du_to_e_2T = f_e_2T * hydro_du_2T;
#endif
#endif
    double last_u_eval = -1.0;
    auto cooling_residual_u_du = [&](double u_trial, double du) { /* control the *relative* error on the *change* in u */
        last_u_eval = u_trial;
#ifdef RT_INFRARED
        cell[target].Dust_Temperature = Tdust_entry;
#endif
#ifdef TWO_TEMPERATURE_PLASMA
        double u_e_trial = (u_trial < 0.5 * u_old)
            ? (u_trial + (u_e_old_cgs_2T - u_old) - hydro_du_2T + hydro_du_to_e_2T)
            : (u_e_old_cgs_2T + (du - hydro_du_2T) + hydro_du_to_e_2T);
        if(!(u_e_trial > 0)) {u_e_trial = (u_e_old_cgs_2T > 0) ? 1e-30 * u_e_old_cgs_2T : 1e-30;}
        double T_e_trial = (2./3.) * rho * u_e_trial / (n_e_phys_2T * BOLTZMANN_CGS);
        if(!(T_e_trial > 0)) {T_e_trial = 1.0;}
        return du - ratefact * CoolingRate_cached(log10(T_e_trial), rho, ne_guess, ne_eval, target, pp, cell, &cr_heat_cache, T_e_trial) * dt;
#else
        return du - ratefact * CoolingRateFromU_cached(u_trial, rho, ne_guess, ne_eval, target, pp, cell, &cr_heat_cache) * dt;
#endif
    };
    /* Single-eval-site bracketing + Brent driver: guarantees CoolingRateFromU_cached /
       convert_u_to_temp_impl / CoolingRate_cached are inlined at most once on HIP while
       preserving bit-identical evaluation sequence, tolerances, budgets, shock-debit retries,
       and post-solve RT/dust/diagnostic resync. */
    double du_net = 0.0, du_net_upper = 0.0, du_net_lower = 0.0;
    int solve_in_log = 0;
    double x_min = 0.0;
    auto u_from_x = [&](double x) {
        if(x <= x_min) { return u_min; }
        return DMAX(u_min, solve_in_log ? (u_old * exp(x)) : (u_old + x));
    };
    double x_upper = 0.0, x_lower = 0.0;
    double x_prev = 0.0, u_prev = 0.0, f_prev = 0.0;
    double u_step_fac = 1.1;
    int bracket_iter = 0, skip_rootfind = 0, at_floor = 0;
    double x_a = 0.0, x_b = 0.0;
    BrentStepper brent;
#if defined(RADTRANSFER) || defined(RT_INFRARED) || defined(OUTPUT_DUST_TEMPERATURE) || defined(OUTPUT_COOLRATE_DETAIL) || defined(OUTPUT_MOLECULAR_FRACTION)
    double ne_eval_saved = 0.0;
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    bool retry_unpaid = false;
#endif
    enum CoolingSolvePhase {
        kCoolInit = 0,
        kCoolBracketCool,
        kCoolBracketHeat,
        kCoolBracketFallback,
        kCoolSelectRoot,
        kCoolBrent,
        kCoolBrentDone,
        kCoolPostSolve,
        kCoolFinalSync,
        kCoolDone
    };
    CoolingSolvePhase phase = kCoolInit;
    while(phase != kCoolDone) {
        bool need_eval = false;
        bool eval_from_x = false;
        double eval_x = 0.0, eval_u = 0.0, eval_du = 0.0;

        if(phase == kCoolInit) {
            eval_u = u;
            eval_du = u - u_old;
            need_eval = true;
        } else if(phase == kCoolBracketCool) {
            if(!(du_net_upper * du_net_lower > 0 && bracket_iter < MAXITER && !over_budget())) {
                phase = kCoolSelectRoot;
                continue;
            }
            if((at_floor || u_lower <= u_min) && isfinite(u_lower) && isfinite(u_upper)
               && isfinite(du_net_lower) && isfinite(du_net_upper)
               && (du_net_lower > 0) && (du_net_upper > 0)) {
                skip_rootfind = 1;
                phase = kCoolSelectRoot;
                continue;
            }
            x_prev = x_lower; u_prev = u_lower; f_prev = du_net_lower;
            x_lower = DMAX(x_lower - log(u_step_fac), x_min);
            at_floor = (x_lower <= x_min);
            u_lower = u_from_x(x_lower);
            eval_x = x_lower;
            eval_from_x = true;
            need_eval = true;
        } else if(phase == kCoolBracketHeat) {
            if(!(du_net_upper * du_net_lower > 0 && bracket_iter < MAXITER && !over_budget())) {
                if((du_net_upper * du_net_lower > 0) && isfinite(du_net_upper)) {
                    /* Defensive downhill fallback for non-monotonic residuals. */
                    x_upper = 0.0; x_lower = 0.0; u_upper = u_lower = u_old;
                    du_net_upper = du_net_lower = du_net; u_step_fac = 1.1; bracket_iter = 0;
                    phase = kCoolBracketFallback;
                } else {
                    phase = kCoolSelectRoot;
                }
                continue;
            }
            x_prev = x_upper; u_prev = u_upper; f_prev = du_net_upper;
            /* When MinGasTemp == 0 allows a cell to sit at u_old == 0, multiplying by
               u_step_fac stays at 0; seed the first uphill probe from -du_net > 0. */
            u_upper = (u_upper > 0.0) ? (u_upper * u_step_fac) : DMAX(-du_net, MIN_REAL_NUMBER);
            x_upper = u_upper - u_old;
            u_upper = u_from_x(x_upper);
            eval_x = x_upper;
            eval_from_x = true;
            need_eval = true;
        } else if(phase == kCoolBracketFallback) {
            if(!(du_net_upper * du_net_lower > 0 && bracket_iter < MAXITER && !over_budget()) || (u_lower <= u_min)) {
                phase = kCoolSelectRoot;
                continue;
            }
            x_prev = x_lower; u_prev = u_lower; f_prev = du_net_lower;
            u_lower = DMAX(u_lower / u_step_fac, u_min);
            x_lower = u_lower - u_old;
            u_lower = u_from_x(x_lower);
            eval_x = x_lower;
            eval_from_x = true;
            need_eval = true;
        } else if(phase == kCoolSelectRoot) {
            if(over_budget()) {return abandon_solve();}
            if(isfinite(du_net_upper) && fabs(du_net_upper) < MIN_REAL_NUMBER && isfinite(u_upper)) {
                u = u_upper;
                phase = kCoolPostSolve;
            } else if(isfinite(du_net_lower) && fabs(du_net_lower) < MIN_REAL_NUMBER && isfinite(u_lower)) {
                u = u_lower;
                phase = kCoolPostSolve;
            } else if(skip_rootfind) {
                u = u_min;
                phase = kCoolPostSolve;
            } else {
                if((du_net_upper * du_net_lower >= 0) || !isfinite(du_net_lower) || !isfinite(du_net_upper) || !isfinite(u_lower) || !isfinite(u_upper)) {
                    PRINT_WARNING("Could not bracket cooling solution. ID=%lld u_min=%g u=%g u_lower=%g u_upper=%g f_lower=%g f_upper=%g\n", (long long)(long long)target /* particle index */, u_min, u, u_lower,u_upper, du_net_lower, du_net_upper);
                    endrun(10);
                    return DMAX(u_old, u_min) / UNIT_SPECEGY_IN_CGS;
                }
                /* Scaling rel_tol by 1/max(1, |x_b|) keeps the accepted log-width <= 1e-2 even for large cooling
                   factors while remaining relative to |du| near x = 0. */
                x_a = x_upper;
                x_b = x_lower;
                const double f_a = du_net_upper;
                const double f_b = du_net_lower;
                const double rel_tol_use = solve_in_log ? (1e-2 / DMAX(1.0, DMAX(fabs(x_a), fabs(x_b)))) : 1e-2;
                brent.init(x_a, x_b, f_a, f_b, rel_tol_use, solve_in_log ? 1e-15 : (1e-15 * u_old), MAXITER);
                phase = brent.done ? kCoolBrentDone : kCoolBrent;
            }
            continue;
        } else if(phase == kCoolBrent) {
            if(over_budget()) {return abandon_solve();}
            if(!brent.next_trial(eval_x)) {
                phase = kCoolBrentDone;
                continue;
            }
            eval_from_x = true;
            need_eval = true;
        } else if(phase == kCoolBrentDone) {
            if(over_budget()) {return abandon_solve();}
            const BrentRootfindResult rfr = brent.result;
            u = u_from_x(rfr.x);
            /* crash condition */
            if((rfr.iter >= MAXITER) || isnan(u) || gizmo_gpu_device_has_error()) {
                if(!gizmo_gpu_device_has_error()) {
                    GIZMO_DEVICE_DIAG_PRINTF("failed to converge in DoCooling(cell): x_new=%g x_a=%g x_b=%g error=%g u_in=%g u_upper=%g u_lower=%g rho_in=%g dt=%g ne_in=%g ne_out=%g target=%d ID=%ld \n",rfr.x, x_a, x_b, rfr.error, u_old, u_upper, u_lower, rho,dt,ne_guess,*ne_eval,target, (long)(long long)target); endrun(10);
                }
                return DMAX(u_old, u_min) / UNIT_SPECEGY_IN_CGS;
            }
            u = DMAX(u_min, u);
            phase = kCoolPostSolve;
            continue;
        } else if(phase == kCoolPostSolve) {
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
            if(shock_debit.energy > 0. && u <= u_min) {
                // Retry without payment before committing the floor-limited thermal state.
                cell[target].DtInternalEnergy = shock_debit.heating_rate_before_debit;
                shock_debit.energy = 0.;
                *ne_eval = ne_guess;
                retry_unpaid = true;
                phase = kCoolDone;
                continue;
            }
#endif
#if defined(RADTRANSFER) || defined(RT_INFRARED) || defined(OUTPUT_DUST_TEMPERATURE) || defined(OUTPUT_COOLRATE_DETAIL) || defined(OUTPUT_MOLECULAR_FRACTION)
            /* Ensure RT/dust/diagnostic cooling side effects (Dust_Temperature, Radiation_Temperature_CoolingWeighted,
               Lambda_RadiativeCooling_toRHDBins[], and optional cooling-rate/molecular diagnostics) correspond to
               the exact returned energy u when Brent returns a non-latest endpoint or u was clamped to u_min.
               Preserve *ne_eval so output-only diagnostic flags cannot alter the final chemistry seed. */
            if(isfinite(u) && u != last_u_eval) {
                ne_eval_saved = *ne_eval;
                eval_u = u;
                eval_du = u - u_old;
                need_eval = true;
                phase = kCoolFinalSync;
            } else {
                phase = kCoolDone;
                continue;
            }
#else
            phase = kCoolDone;
            continue;
#endif
        }

        if(!need_eval) {continue;}
        if(eval_from_x) {
            eval_u = u_from_x(eval_x);
            eval_du = (eval_x <= x_min) ? (u_min - u_old)
                : (solve_in_log ? (u_old * expm1(eval_x)) : (eval_u - u_old));
        }
        const double f_eval = cooling_residual_u_du(eval_u, eval_du);

        if(phase == kCoolInit) {
            du_net = du_net_upper = du_net_lower = f_eval;
            if(over_budget()) {return abandon_solve();}
            /* Net cooling is solved in x = ln(u/u_old), passing u_trial = u_old*exp(x) explicitly
               (so huge cooling factors never underflow u_old + du to 0) and du = u_old*expm1(x)
               for accuracy near x = 0. Net heating is solved in x = u - u_old. */
            solve_in_log = (du_net > 0);
            x_min = solve_in_log
                    ? ((u_min > 0.0) ? ((u_old > u_min) ? log(u_min / u_old) : 0.0) : -700.0)
                    : (u_min - u_old);
            x_upper = 0.0; x_lower = 0.0;
            u_step_fac = 1.1;
            bracket_iter = 0; skip_rootfind = 0; at_floor = 0;
            if(du_net > 0) {
                if(u_lower <= u_min) {
                    skip_rootfind = 1;
                    phase = kCoolSelectRoot;
                } else {
                    phase = kCoolBracketCool;
                }
            } else if(du_net < 0) {
                phase = kCoolBracketHeat;
            } else {
                phase = kCoolSelectRoot;
            }
        } else if(phase == kCoolBracketCool) {
            du_net_lower = f_eval;
            if(over_budget()) {return abandon_solve();}
            if(du_net * du_net_lower <= 0 || !isfinite(du_net_lower)) {
                x_upper = x_prev; u_upper = u_prev; du_net_upper = f_prev;
                phase = kCoolSelectRoot;
            } else if(at_floor && isfinite(u_lower) && isfinite(du_net_lower) && du_net_lower > 0) {
                x_upper = x_lower; u_upper = u_lower; du_net_upper = du_net_lower;
                skip_rootfind = 1;
                phase = kCoolSelectRoot;
            } else {
                x_upper = x_lower; u_upper = u_lower; du_net_upper = du_net_lower;
                u_step_fac *= 1.1;
                bracket_iter++;
            }
        } else if(phase == kCoolBracketHeat) {
            du_net_upper = f_eval;
            if(over_budget()) {return abandon_solve();}
            if(du_net * du_net_upper <= 0 || !isfinite(du_net_upper)) {
                x_lower = x_prev; u_lower = u_prev; du_net_lower = f_prev;
                if((du_net_upper * du_net_lower > 0) && isfinite(du_net_upper)) {
                    x_upper = 0.0; x_lower = 0.0; u_upper = u_lower = u_old;
                    du_net_upper = du_net_lower = du_net; u_step_fac = 1.1; bracket_iter = 0;
                    phase = kCoolBracketFallback;
                } else {
                    phase = kCoolSelectRoot;
                }
            } else {
                x_lower = x_upper; u_lower = u_upper; du_net_lower = du_net_upper;
                u_step_fac *= 1.1;
                bracket_iter++;
            }
        } else if(phase == kCoolBracketFallback) {
            du_net_lower = f_eval;
            if(over_budget()) {return abandon_solve();}
            if(du_net * du_net_lower <= 0 || !isfinite(du_net_lower)) {
                x_upper = x_prev; u_upper = u_prev; du_net_upper = f_prev;
                phase = kCoolSelectRoot;
            } else {
                x_upper = x_lower; u_upper = u_lower; du_net_upper = du_net_lower;
                u_step_fac *= 1.1;
                bracket_iter++;
            }
        } else if(phase == kCoolBrent) {
            if(over_budget()) {
                return abandon_solve();
            } else if(!brent.check_finite(f_eval)) {
                phase = kCoolBrentDone;
            } else {
                brent.consume(f_eval);
                if(brent.done) {phase = kCoolBrentDone;}
            }
        } else if(phase == kCoolFinalSync) {
#if defined(RADTRANSFER) || defined(RT_INFRARED) || defined(OUTPUT_DUST_TEMPERATURE) || defined(OUTPUT_COOLRATE_DETAIL) || defined(OUTPUT_MOLECULAR_FRACTION)
            *ne_eval = ne_eval_saved;
            if(over_budget()) {return abandon_solve();}
#endif
            phase = kCoolDone;
        }
    }
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2) && !defined(COOLING_OPERATOR_SPLIT)
    if(retry_unpaid) {continue;}
    break;
    } while(true);
#endif

    double specific_energy_codeunits_toreturn = u / UNIT_SPECEGY_IN_CGS;    /* in internal units */
    /* solve the chemical state once at the converged energy, outside the iteration: this is the key
       chemistry update, and it is the saved thermochemistry that the equation of state, the radiation
       modules and the dust chemistry read back instead of re-solving it themselves. u and rho are cgs
       here. the values carried through the iteration are the initial guess. every saved field comes
       from this one evaluation, so they describe the same state as the energy actually returned:
       the electron fraction left by the last rate evaluation is at a trial energy, not this one */
    {
        double mu_final = 1, ne_final = *ne_eval, nHI = cell[target].HI, nHII = DMAX(0, 1. - nHI), nHeI = 1, nHeII = 0, nHeIII = 0;
        struct PhysicsTablesView tables_view_fin = cooling_owner_tables_view();
        const double *rt_sums_fin =
#if defined(RT_CHEM_PHOTOION)
            (cr_heat_cache.cell_valid && target >= 0) ? cr_heat_cache.rt_ion_sums : nullptr;
#else
            nullptr;
#endif
        const double lgm_fin = (cr_heat_cache.cell_valid && target >= 0) ? cr_heat_cache.local_gammamultiplier : -1.0;
        double temp_final = convert_u_to_temp_impl(u, rho, target, &ne_final, &nHI, &nHII, &nHeI, &nHeII, &nHeIII, &mu_final, pp, cell, &tables_view_fin, rt_sums_fin, lgm_fin, -1.,
                                                   eval_budget < INT_MAX ? &cr_heat_cache.evals : nullptr, eval_budget);
        if(over_budget()) {return abandon_solve();}
        *ne_eval = ne_final; /* what the caller saves, and what seeds the next step */
        cell[target].Ne = ne_final; cell[target].HI = nHI;
        cell[target].MeanMolecularWeight = mu_final; /* the composition half of the cache: it stays valid as the energy moves */
        cell[target].Temperature = temp_final;
        if(final_state_out) {
            final_state_out->temperature = temp_final;
            final_state_out->ne          = ne_final;
            final_state_out->nHI         = nHI;
            final_state_out->nHII        = nHII;
            final_state_out->nHeI        = nHeI;
            final_state_out->nHeII       = nHeII;
            final_state_out->nHeIII      = nHeIII;
            final_state_out->lgm         = lgm_fin;
            final_state_out->valid       = 1;
        }
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        cell[target].u_anchor = u / UNIT_SPECEGY_IN_CGS; /* exact re-anchor at the converged state */
#endif
        cell[target].Gamma = cell[target].gamma_eos_value(); /* the other half, so the pair describes this solve rather than the previous equation-of-state call */
#ifdef RT_CHEM_PHOTOION
        cell[target].HII = nHII;
#ifdef RT_CHEM_PHOTOION_HE
        cell[target].HeI = nHeI; cell[target].HeII = nHeII; cell[target].HeIII = nHeIII;
#endif
#endif
    }

    if(evals_out) { *evals_out = cr_heat_cache.evals; }
    /* safe return */
    return specific_energy_codeunits_toreturn;
#endif // CHIMES
}

#ifndef CHIMES
/* returns cooling time.
 * NOTE: If we actually have heating, a cooling time of 0 is returned.
 */
double GetCoolingTime(double u_old, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell)
{
#if defined(COOL_GRACKLE) && !defined(GALSF_EFFECTIVE_EQS)
    double t_grackle = CallGrackle(u_old, rho, 0.0, ne_guess, target, 1); /* Grackle's cooling time, in code units: negative for net cooling, positive for net heating */
    if(t_grackle >= 0) {return 0;} /* net heating */
    return -t_grackle;
#else
    rho *= UNIT_DENSITY_IN_CGS;	/* convert to physical cgs units */
    u_old *= UNIT_SPECEGY_IN_CGS;
    double nHcgs = HYDROGEN_MASSFRAC * rho / PROTONMASS_CGS;	/* hydrogen number dens in cgs units */
    double LambdaNet = CoolingRateFromU(u_old, rho, ne_guess, ne_eval, target, pp, cell);
    if(LambdaNet >= 0) {return 0;} /* net heating due to UV background */
    return u_old / (-(nHcgs * nHcgs / rho) * LambdaNet) / UNIT_TIME_IN_CGS;
#endif
}

/* net rate of change of the specific internal energy from cooling and heating, -du/dt in code units:
 * positive for net cooling, negative for net heating (where GetCoolingTime above reports only zero).
 * Arguments as for GetCoolingTime. */
double GetNetCoolingRate(double u_old, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell)
{
#if defined(COOL_GRACKLE) && !defined(GALSF_EFFECTIVE_EQS)
    double t_grackle = CallGrackle(u_old, rho, 0.0, ne_guess, target, 1); /* Grackle's signed cooling time u/(du/dt), in code units */
    return (t_grackle != 0) ? -u_old / t_grackle : 0;
#else
    rho *= UNIT_DENSITY_IN_CGS;	/* convert to physical cgs units */
    double u_cgs = u_old * UNIT_SPECEGY_IN_CGS;
    double nHcgs = HYDROGEN_MASSFRAC * rho / PROTONMASS_CGS;	/* hydrogen number dens in cgs units */
    double LambdaNet = CoolingRateFromU(u_cgs, rho, ne_guess, ne_eval, target, pp, cell); /* (heating - cooling) / nH^2, cgs */
    return -(nHcgs * nHcgs / rho) * LambdaNet * UNIT_TIME_IN_CGS / UNIT_SPECEGY_IN_CGS;
#endif
}


/* returns new internal energy per unit mass.
 * Arguments are passed in code units, density is proper density.
 */
KOKKOS_FUNCTION
double DoInstabilityCooling(double m_old, double u, double rho, double dt, double fac, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell)
{
    if(fac <= 0) {return 0.01*m_old;} /* the hot phase is actually colder than the cold reservoir! */
    double m, dm, m_lower, m_upper, ratefact, LambdaNet;
    int iter = 0;

    rho *= UNIT_DENSITY_IN_CGS;	/* convert to physical cgs units */
    u *= UNIT_SPECEGY_IN_CGS;
    dt *= UNIT_TIME_IN_CGS;
    fac /= UNIT_SPECEGY_IN_CGS;
    double nHcgs = HYDROGEN_MASSFRAC * rho / PROTONMASS_CGS;	/* hydrogen number dens in cgs units */
    ratefact = nHcgs * nHcgs / rho * fac;
    m = m_old; m_lower = m; m_upper = m;
    LambdaNet = CoolingRateFromU(u, rho, ne_guess, ne_eval, target, pp, cell);

    /* bracketing */
    if(m - m_old - m * m / m_old * ratefact * LambdaNet * dt < 0)	/* heating */
    {
        m_upper *= sqrt(1.1); m_lower /= sqrt(1.1);
        while(m_upper - m_old - m_upper * m_upper / m_old * ratefact * CoolingRateFromU(u, rho * m_upper / m_old, ne_guess, ne_eval, target, pp, cell) * dt < 0)
        {
            m_upper *= 1.1; m_lower *= 1.1;
        }
    }
    if(m - m_old - m_old * ratefact * LambdaNet * dt > 0)
    {
        m_lower /= sqrt(1.1); m_upper *= sqrt(1.1);
        while(m_lower - m_old - m_lower * m_lower / m_old * ratefact * CoolingRateFromU(u, rho * m_lower / m_old, ne_guess, ne_eval, target, pp, cell) * dt > 0)
        {
            m_upper /= 1.1; m_lower /= 1.1;
        }
    }

    do
    {
        m = 0.5 * (m_lower + m_upper);
        LambdaNet = CoolingRateFromU(u, rho * m / m_old, ne_guess, ne_eval, target, pp, cell);
        if(m - m_old - m * m / m_old * ratefact * LambdaNet * dt > 0) {m_upper = m;} else {m_lower = m;}
        dm = m_upper - m_lower;
        iter++;
        if(iter >= (MAXITER - 10)) {GIZMO_DEVICE_DIAG_PRINTF("->m= %g\n", m);}
    }
    while(fabs(dm / m) > 1.0e-6 && iter < MAXITER);
    if(iter >= MAXITER) {GIZMO_DEVICE_DIAG_PRINTF("failed to converge in DoInstabilityCooling(cell): m_in=%g u_in=%g rho=%g dt=%g fac=%g ne_in=%g target=%d ID=%ld\n",m_old,u,rho,dt,fac,ne_guess,target,(long)(long long)target /* particle index */); endrun(11);}
    return m;
}

#endif // !(CHIMES)






#ifdef CHIMES
/* This function converts thermal energy to temperature, using the mean molecular weight computed from the non-equilibrium CHIMES abundances. */
double chimes_convert_u_to_temp(double u, double rho, int target, struct particle_data *pp, struct gas_cell_data *cell)
{
  return u * (cell[target].gamma_eos_value()-1) * PROTONMASS_CGS * ((double) calculate_mean_molecular_weight(&(ChimesGasVars[target]), &ChimesGlobalVars)) / BOLTZMANN_CGS;
}

/* This function hands the chemistry CHIMES holds for a cell to the cell's shared cache (store_solved_chemistry), which is what
 * the rest of the code reads. u_code is the specific energy the abundances belong to. */
void chimes_cache_solved_state(int target, double u_code, struct gas_cell_data *cell)
{
  const ChimesFloat *abundance = ChimesGasVars[target].abundances; const int *species = ChimesGlobalVars.speciesIndices;
  cell[target].store_solved_chemistry(u_code, (double) calculate_mean_molecular_weight(&(ChimesGasVars[target]), &ChimesGlobalVars), cell[target].gamma_eos_value(),
                                      abundance[species[sp_elec]], abundance[species[sp_HI]], abundance[species[sp_HII]],
                                      DMIN(1, DMAX(0, 2. * abundance[species[sp_H2]]))); /* factor 2: the mass fraction of the hydrogen that is in H2 */
}
// CHIMES
#elif  defined(EOS_SUBSTELLAR_ISM)
/*
Returns the internal energy of the gas mixture per unit mass in erg/g:

u = Etot/Mtot = SUM_i(N_i E_i) / SUM_i(N_i m_i) over all species i with energy E_i, mass m_i, and relative abundance N_i

Argument cv will return the specific heat capacity at constant volume du/dT
 */
/* convert_temp_to_u, convert_u_to_temp, find_abundances_and_rates:
   definitions moved to cooling_functions.h (included above). */
#else
/* default (non-CHIMES, non-EOS_SUBSTELLAR_ISM): all definitions in cooling_functions.h */
#endif // CHIMES / EOS_SUBSTELLAR_ISM

#ifndef CHIMES
static COOLING_NOINLINE_FUNCTION
double CoolingRateFromU_cached(double u, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell, CoolingCRHeatCache *cr_cache)
{
    const int eval_budget = cr_cache ? cr_cache->eval_budget : INT_MAX;
    int *evals = eval_budget < INT_MAX ? &cr_cache->evals : nullptr;
    if(evals && *evals > eval_budget) {return 0.;}
    double nH0_guess, nHp_guess, nHe0_guess, nHep_guess, nHepp_guess, mu; nH0_guess = DMAX(0,DMIN(1,1.-ne_guess/1.2));
    struct PhysicsTablesView tables_view_u = cooling_owner_tables_view();
    const int have_cell_cache = (cr_cache && cr_cache->cell_valid && target >= 0) ? 1 : 0;
    const double *rt_sums_u =
#if defined(RT_CHEM_PHOTOION)
        have_cell_cache ? cr_cache->rt_ion_sums : nullptr;
#else
        nullptr;
#endif
    const double lgm_u = have_cell_cache ? cr_cache->local_gammamultiplier : -1.0;
    const struct CoolingChemCellCache *chem_u =
#if defined(COOL_LOW_TEMPERATURES)
        (have_cell_cache && cr_cache->chem_cache.valid) ? &cr_cache->chem_cache : nullptr;
#else
        nullptr;
#endif
    double temp = convert_u_to_temp_impl(u, rho, target, &ne_guess, &nH0_guess, &nHp_guess, &nHe0_guess, &nHep_guess, &nHepp_guess, &mu, pp, cell, &tables_view_u, rt_sums_u, lgm_u, -1.0, evals, eval_budget, chem_u);
    if(evals && *evals > eval_budget) {return 0.;}
    double Lambda = CoolingRate_cached(log10(temp), rho, ne_guess, ne_eval, target, pp, cell, cr_cache, temp);
    return Lambda;
}

/*  this function first computes the self-consistent temperature and abundance ratios, and then it calculates (heating rate-cooling rate)/n_h^2 in cgs units */
KOKKOS_FUNCTION
double CoolingRateFromU(double u, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell)
{
    return CoolingRateFromU_cached(u, rho, ne_guess, ne_eval, target, pp, cell, nullptr);
}


#endif // !(CHIMES)



extern FILE *fd;



#ifndef CHIMES
/*  Calculates (heating rate-cooling rate)/n_h^2 in cgs units
 */
KOKKOS_FUNCTION
double CoolingRate(double logT,  double rho, double n_elec_guess, double *n_elec_eval, int target, struct particle_data *pp, struct gas_cell_data *cell)
{
    return CoolingRate_cached(logT, rho, n_elec_guess, n_elec_eval, target, pp, cell, nullptr);
}

static COOLING_NOINLINE_FUNCTION
double CoolingRate_cached(double logT,  double rho, double n_elec_guess, double *n_elec_eval, int target, struct particle_data *pp, struct gas_cell_data *cell, CoolingCRHeatCache *cr_cache, double prefetched_T)
{
    const int eval_budget = cr_cache ? cr_cache->eval_budget : INT_MAX;
    int *evals = eval_budget < INT_MAX ? &cr_cache->evals : nullptr;
    if(evals && *evals > eval_budget) {return 0.;}
    double photoelec_cached = 0.0;
    int photoelec_cached_valid = 0;
    double f_molec_raw = 0.0;
    int f_molec_raw_valid = 0;
#if defined(RT_INFRARED)
    double f_molec_tdust_seen = 0.0;
    (void)f_molec_tdust_seen;
#endif
    (void)photoelec_cached; (void)photoelec_cached_valid;
    (void)f_molec_raw; (void)f_molec_raw_valid;
    double n_elec=n_elec_guess, nH0, nHe0, nHp, nHep, nHepp, mu; /* ionization states [computed below] */
    double Lambda, Heat, LambdaFF, LambdaCompton, LambdaExc, LambdaExcH0, LambdaExcHep, LambdaIon, LambdaIonH0, LambdaIonHe0, LambdaIonHep;
    double LambdaRec, LambdaRecHp, LambdaRecHep, LambdaRecHepp, LambdaRecHepd, T, T_cmb_radeff, shieldfac, LambdaMol, LambdaMetal, LambdaNeb, LambdaPElec, LambdaDust, Heat_Ion_from_UVB, Heat_Ion_from_RHD;
    double nHcgs = HYDROGEN_MASSFRAC * rho / PROTONMASS_CGS;	/* hydrogen number dens in cgs units */
    Lambda=0; Heat=0; LambdaMol=0; LambdaFF=0; LambdaRec=0; LambdaExc=0; LambdaIon=0; LambdaMetal=0; LambdaNeb=0; LambdaCompton=0; LambdaPElec=0; LambdaDust=0; Heat_Ion_from_UVB=0; Heat_Ion_from_RHD=0; /* make sure these are all initialized to zero */
    const struct cooling_tables_t &ct = cooling_tables_active();
    if(logT <= ct.Tmin) {logT = ct.Tmin + 0.5 * ct.deltaT; prefetched_T = -1.0;}	/* floor at CoolTables.Tmin */
    if(!isfinite(rho)) {return 0;}
    T = (prefetched_T > 0.0) ? prefetched_T : pow(10.0, logT);
    const int have_cell_cache = (cr_cache && cr_cache->cell_valid && target >= 0) ? 1 : 0;
    T_cmb_radeff = have_cell_cache ? cr_cache->T_cmb_radeff : get_background_radiation_temperature_for_emission_corrections(target, cell); /* CMB temperature, used below */

    double local_gammamultiplier = have_cell_cache ? cr_cache->local_gammamultiplier : return_local_gammamultiplier(target, cell);
    shieldfac = return_uvb_shieldfac(target, local_gammamultiplier*ct.gJH0/1.0e-12, nHcgs, logT, cell);
    
#if defined(COOL_LOW_TEMPERATURES)
    double Tdust = 30.; /* set variables needed for dust heating/cooling. if dust cooling not calculated, default to 0 */
#if defined(RT_INFRARED)
    /* Under RT_INFRARED with target >= 0, rt_ir_lambdadust() overwrites LambdaDust unconditionally below,
     * so computing the equilibrium Tdust estimate and low-T LambdaDust here is dead work. */
    if(target < 0)
#endif
    {
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2) || defined(SINGLE_STAR_SINK_DYNAMICS)
        Tdust = get_equilibrium_dust_temperature_estimate(target, shieldfac, T, pp, cell);
#endif
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2) && defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(SINGLE_STAR_FB_RT_HEATING)
        Tdust = DMIN(DMAX(10., T_cmb_radeff),300.); // runs looking at colder clouds, use a colder default dust temp [floored at CMB temperature] //
#endif
    }
    (void)Tdust;
#endif


#if defined(RT_CHEM_PHOTOION) || defined(RT_PHOTOELECTRIC)
    double cx_to_kappa = HYDROGEN_MASSFRAC / PROTONMASS_CGS * UNIT_MASS_IN_CGS; // pre-factor for converting cross sections into opacities
#endif
    if(logT < ct.Tmax)
    {
        /* get ionization states for H and He with associated ionization, collision, recombination, and free-free heating/cooling */
        {
            struct PhysicsTablesView tables_view_ab = cooling_owner_tables_view();
            const double *rt_sums_opt =
#if defined(RT_CHEM_PHOTOION)
                have_cell_cache ? cr_cache->rt_ion_sums : nullptr;
#else
                nullptr;
#endif
            const struct CoolingChemCellCache *chem_ab =
#if defined(COOL_LOW_TEMPERATURES)
                (have_cell_cache && cr_cache->chem_cache.valid) ? &cr_cache->chem_cache : nullptr;
#else
                nullptr;
#endif
            Lambda += find_abundances_and_rates_impl(logT, rho, target, shieldfac, 1, &n_elec, &nH0, &nHp, &nHe0, &nHep, &nHepp, &mu, &LambdaExc, &LambdaIon, &LambdaRec, &LambdaFF, pp, cell, &tables_view_ab, rt_sums_opt, local_gammamultiplier, nullptr, evals, eval_budget, T, chem_ab);
            if(evals && *evals > eval_budget) {return 0.;}
        }
        *n_elec_eval = n_elec; /* save this value for the output cycle */
        LambdaCompton = evaluate_Compton_heating_cooling_rate(target,T,nHcgs,n_elec,shieldfac, cell); /* note this can have either sign: heating or cooling */
        if(LambdaCompton > 0) {Lambda += LambdaCompton;}
        double metal_table_weight = 1; /* share of the tabulated metal-line cooling kept, after the handover to the nebular term below */

#if defined(RT_CHEM_PHOTOION) && defined(METALS)
        /* Nebular (photoionized forbidden-line) cooling from O+, O++, N+, S+, Ne+: Kim, Gong, Kim &
           Ostriker 2023 (ApJS 264, 10), Eq. 47. Two models of the metal-line cooling: the tables assume every species is ionized
           by the UV background and collisions; in gas ionized by the local radiation followed here that is wrong for all of them, and
           this term (dominated by N, O, Ne, S, which set its normalization) gives the ~1e4 K equilibrium of an HII region instead.
           The share of the ionization owed to the local radiation selects between them: that share, times the ionized fraction, of the
           table cooling hands over to this term, and gas ionized by the background or by collisions keeps the tables. The rate is per nH^2 like the
           other channels, since the volumetric rate goes as n_e*n_H+. METALS is in the guard because the metallicity arrays exist
           only under it. */
        if(T > 2.0e3 && T < 5.0e4 && n_elec > 0 && nHp > 0 && target >= 0) {
            double T4 = T * 1.0e-4, lnT4 = log(T4), ne_100 = nHcgs * n_elec / 100.; /* electron density in units of 100 cm^-3 */
            double log10_fneb = 0.692 + lnT4*(-0.586 + lnT4*(0.816 + lnT4*(-0.505 + lnT4*(0.118 + lnT4*(0.00766 - 0.00508*lnT4)))));
            double neb_metals = pp[target].Metallicity[0] / All.SolarAbundances[0]; /* the fit's ions (N, O, Ne, S) relative to solar: total metallicity, or the species themselves where tracked */
#ifdef COOL_METAL_LINES_BY_SPECIES
            neb_metals = (cooling_gas_phase_Z(3, target, pp, cell) + cooling_gas_phase_Z(4, target, pp, cell)
                          + cooling_gas_phase_Z(5, target, pp, cell) + cooling_gas_phase_Z(8, target, pp, cell))
                       / (All.SolarAbundances[3] + All.SolarAbundances[4] + All.SolarAbundances[5] + All.SolarAbundances[8]);
#endif
            LambdaNeb = n_elec * nHp * neb_metals
                * 3.68e-23 * exp(-DMIN(3.86/T4, 100.)) / sqrt(T4) * pow(10., log10_fneb)
                / (1. + 0.12*pow(ne_100, 0.38 - 0.12*lnT4)); /* collisional de-excitation: multi-line, so a temperature-dependent power rather than a single critical density */
            double neb_weight = 1. / ((1. + exp(DMIN(10.*(T - 2.75e4)/1.5e4, 60.))) * (1. + exp(DMIN(10.*(3.e3 - T)/2.e3, 60.)))); /* taper out over 2e4-3.5e4 K, and over 4e3-2e3 K where the fit no longer applies */
            double ionization_rate_local = 0; /* per neutral H atom, cgs */
            if(have_cell_cache) {
                ionization_rate_local = cr_cache->neb_ion_local;
            } else {
                cooling_rt_photoion_band_sums(target, cell, nullptr, nullptr, nullptr, &ionization_rate_local);
            }
            double table_position = (logT - ct.Tmin) / ct.deltaT; int j_table = (int)table_position; double f_table = table_position - j_table;
            double ionization_rate_other = n_elec * nHcgs * ((1.-f_table) * ct.GammaeH0[j_table] + f_table * ct.GammaeH0[j_table+1]); /* collisions */
            { /* the background counts as other; what the long-range local flux multiplies it by is local radiation */
                struct PhysicsTablesView tables_view = cooling_owner_tables_view(); /* device-callable, unlike gizmo_physics_tables_view */
                double rate_uvb = return_uvb_HI_rate_unshielded(1., &tables_view) * shieldfac;
                ionization_rate_other += rate_uvb;
                ionization_rate_local += return_uvb_HI_rate_unshielded(local_gammamultiplier, &tables_view) * shieldfac - rate_uvb;
            }
            double local_share = neb_weight * ionization_rate_local / (ionization_rate_local + ionization_rate_other + MIN_REAL_NUMBER);
            LambdaNeb *= local_share;
            metal_table_weight = 1. - local_share * DMIN(1., DMAX(0., nHp));
            if(LambdaNeb > 0) {Lambda += LambdaNeb;}
        }
#endif
        
#ifdef COOL_METAL_LINES_BY_SPECIES
        /* can restrict to low-densities where not self-shielded, but let shieldfac (in ne) take care of this self-consistently */
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
        if(ct.J_UV != 0)
#else
        if((ct.J_UV != 0)&&(logT > 4.00))
#endif
        {
            /* cooling rates tabulated for each species from Wiersma, Schaye, & Smith tables (2008) */
            LambdaMetal = (have_cell_cache && cr_cache->metal_cache.valid)
                ? GetCoolingRateWSpeciesCached(nHcgs, logT, target, cr_cache->metal_cache)
                : GetCoolingRateWSpeciesCell(nHcgs, logT, target, pp, cell); //* nHcgs*nHcgs;
            /* tables normalized so ne*ni/(nH*nH) included already, so just multiply by nH^2 */
            /* (sorry, -- dont -- multiply by nH^2 here b/c that's how everything is normalized in this function) */
            LambdaMetal *= n_elec;
            LambdaMetal *= metal_table_weight;
            /* (modified now to correct out tabulated ne so that calculated ne can be inserted; ni not used b/c it should vary species-to-species */
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2)
            if(logT<2) {LambdaMetal *= exp(-DMIN((2.-logT)*(2.-logT)/0.1,40.));}
            if(LambdaMetal > 0) {LambdaMetal *= ((T-T_cmb_radeff)/(T+T_cmb_radeff));}
            if(LambdaMetal > 0) {Lambda += LambdaMetal;}
#else
            Lambda += LambdaMetal;
#endif
#if defined(OUTPUT_COOLRATE_DETAIL)
            if(target >= 0) {cell[target].MetalCoolingRate = LambdaMetal;}
#endif
        }
#endif

#if defined(GALSF_ISMDUSTCHEM_HIGHTEMPDUSTCOOLING)
        LambdaDust = Lambda_Dust_HighTemperature_Gas_ISM(target,T,n_elec, pp, cell);
        Lambda += LambdaDust;
#if defined(OUTPUT_COOLRATE_DETAIL)
        if(target >= 0) {cell[target].DustCoolingRate = LambdaDust;}
#endif
#endif

#ifdef COOL_LOW_TEMPERATURES
        if(logT <= 5.3)
        {
            double truncation_factor = 1;
            if(logT>4.5) {double dx=(logT-4.5)/0.20; truncation_factor *= exp(-DMIN(dx*dx,40.));} /* continuous cutoff here just to avoid introducing artificial features in temperature-density */
#if defined(COOL_METAL_LINES_BY_SPECIES) && ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION))
            double column = have_cell_cache ? cr_cache->column_cgs : (evaluate_NH_from_GradRho(cell[target].Gradients.Density,pp[target].KernelRadius,cell[target].Density,pp[target].NumNgb,1,target,pp) * UNIT_SURFDEN_IN_CGS); // converts to cgs
            const double Z_C_raw = cooling_gas_phase_Z(2, target, pp, cell);
            double Z_C = DMAX(1.e-6, Z_C_raw/All.SolarAbundances[2]), sqrt_T=sqrt(T), ncrit_CO=1.9e4*sqrt_T, Sigma_crit_CO=3.0e-5*T/Z_C, T3=T/1.e3, EXPmax=90.; // carbon abundance (relative to solar and 1/2 factor for original assumed 0.5 depletion), critical density and column
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            Z_C = DMAX(1.e-6, Z_C_raw/(0.5*All.SolarAbundances[2])); // gas-phase carbon abundance (relative to solar/2, usual assumption implicitly)
#endif
            // TODO: can now get detailed C+, C, O, and CO abundances from SIMPLE_STEADYSTATE_CHEMISTRY routines, and compute the explicit cooling terms for slightly more accurate cooling here
// #ifdef SIMPLE_STEADYSTATE_CHEMISTRY            
// #endif
            double f_Cplus_CCO=1./(1.+nHcgs/3.e3); // very crude estimate used to transition between C+ cooling curve and C/CO [nearly-identical] cooling curves above C+ critical density, where C+ rate rapidly declines        
            double photoelec=get_FUV_G0(target, shieldfac, 0, pp, cell);
            photoelec_cached = photoelec; photoelec_cached_valid = 1;
            f_Cplus_CCO = (nHcgs/(340.*DMAX(0.1,photoelec))); f_Cplus_CCO=1./(1.+f_Cplus_CCO*f_Cplus_CCO/sqrt_T); // fco/(1-fco) ~ 0.0022 * ((n/50 cm^-3)/G0)^2 * (100K/T)^(1/2) from Tielens
            double Lambda_Cplus = Z_C * (4.7e-28 * (pow(T,0.15) + 1.04e4*n_elec/sqrt_T) * exp(-DMIN(91.211/T,EXPmax)) + 2.08e-29*exp(-DMIN(23.6/T,EXPmax))); // fit from Barinovs et al., ApJ, 620, 537, 2005, and Wilson & Bell MNRAS 337 1027 2002; assuming factor of 0.5 depletion factor in ISM; rate per C+ relative to solar; + plus [CI]-609 µm line cooling from Hocuk⋆ et al. 2016MNRAS.456.2586H
            double Lambda_CCO = Z_C * T*sqrt_T * 2.73e-31 / (1. + (nHcgs/ncrit_CO)*(1.+1.*DMAX(column,0.017)/Sigma_crit_CO)); // fit from Hollenbach & McKee 1979 for CO (+CH/OH/HCN/OH/HCl/H20/etc., but those don't matter), with slight re-calibration of normalization (factor ~1.4 or so) to better fit the results from the full Glover+Clark network. As Glover+Clark show, if you shift gas out of CO into C+ and O, you have almost no effect on the integrated cooling rate, so this is a surprisingly good approximation without knowing anything about the detailed chemical/molecular state of the gas. uncertainties in e.g. ambient radiation are -much- larger. also note this rate is really carbon-dominated as the limiting abundance, so should probably use that.
            
            /* Large-velocity-gradient limiter for the CO cooling rate from Whitworth & Jaffa arXiv:1811.06814; compute Lambda_HI and use this as an upper bound */
            double gradv_norm_kms_pc = have_cell_cache ? cr_cache->gradv_norm_kms_pc : (cell[target].velocity_gradient_norm() * UNIT_VEL_IN_KMS / UNIT_LENGTH_IN_PC); // velocity gradient in km/s/pc
            const double T2 = T * T;
            double Lambda_CO_HI = 4.42e-28 * gradv_norm_kms_pc * (T2 * T2) / (nHcgs * nHcgs);
            double Lambda_CO = DMIN(Lambda_CO_HI, (1.-f_Cplus_CCO) * Lambda_CCO); // Let the LVG value be the limiter

            double Lambda_Metals = f_Cplus_CCO * Lambda_Cplus + Lambda_CO; // interpolate between both regimes //
            /* Evaluate f_molec first: when f_molec <= 0 (most warm/ionized gas at T <= 2e5 K),
               both Lambda_H2 and Lambda_HD are identically zero, skipping 9 pow() + 5 exp(). */
            f_molec_raw = Get_Gas_Molecular_Mass_Fraction(target, T, nH0, n_elec, sqrt(shieldfac)*(ct.gJH0/2.29e-10), pp, cell);
            f_molec_raw_valid = 1;
#if defined(RT_INFRARED)
            if(target >= 0) {f_molec_tdust_seen = (double)cell[target].Dust_Temperature;}
#endif
            double f_molec = 0.5 * f_molec_raw; // [0.5*f_molec for H2/HD cooling b/c cooling rates above are per molecule, not per nucleon]
            double Lambda_H2 = 0.0, Lambda_HD = 0.0;
            if(f_molec > 0)
            {
                const double inv_T3 = 1.0 / T3;
                double Lambda_H2_thick = (6.7e-19*exp(-DMIN(5.86*inv_T3,EXPmax)) + 1.6e-18*exp(-DMIN(11.7*inv_T3,EXPmax)) + 3.e-24*exp(-DMIN(0.51*inv_T3,EXPmax)) + 9.5e-22*pow(T3,3.76)*exp(-DMIN(0.0022*inv_T3*inv_T3*inv_T3,EXPmax))/(1.+0.12*pow(T3,2.1))) / nHcgs; // super-critical H2-H cooling rate [per H2 molecule]
                double Lambda_HD_thin = ((1.555e-25 + 1.272e-26*pow(T,0.77))*exp(-DMIN(128./T,EXPmax)) + (2.406e-25 + 1.232e-26*pow(T,0.92))*exp(-DMIN(255./T,EXPmax))) * exp(-DMIN(T3*T3/25.,EXPmax)); // optically-thin HD cooling rate [assuming all D locked into HD at temperatures where this is relevant], per molecule

                double q = logT - 3., Y_Hefrac=DMAX(0.,DMIN(1.,cooling_gas_phase_Z(1, target, pp, cell))), X_Hfrac=DMAX(0.,DMIN(1.,1.-Y_Hefrac-cooling_gas_phase_Z(0, target, pp, cell))); // variable used below
                double Lambda_H2_thin = DMAX(nH0-2.*f_molec,0) * X_Hfrac * exp(M_LN10 * DMAX(((((-0.9032*logT + 10.8)*logT - 48.05)*logT + 97.59)*logT - 103.), -50.)); // sub-critical H2 cooling rate from H2-H collisions [per H2 molecule]; this from Galli & Palla 1998
                Lambda_H2_thin += Y_Hefrac * exp(M_LN10 * DMAX((((((0.191914*q - 0.165962)*q + 0.290363)*q - 0.815204)*q + 2.18924)*q - 23.6892), -50.)); // H2-He; Glover & Abel 2008
                Lambda_H2_thin += f_molec * X_Hfrac * exp(M_LN10 * DMAX((((((-0.0336383*q - 0.149132)*q + 0.436934)*q - 0.771514)*q + 2.09434)*q - 23.9621), -50.)); // H2-H2
                Lambda_H2_thin += nHp * X_Hfrac * exp(M_LN10 * DMAX((((((0.0585389*q - 0.232142)*q + 0.114537)*q - 0.379153)*q + 1.38658)*q - 21.7167), -50.)); // H2-H+
                double logLambdaH2_e = (logT>2.30103)
                    ? (((((0.137497*q - 0.910232)*q + 0.961498)*q - 0.213351)*q + 1.5729)*q - 22.1903)
                    : (((((-0.981203*q - 15.1692)*q - 51.3525)*q - 77.1212)*q - 48.5372)*q - 34.2862);
                Lambda_H2_thin += n_elec * X_Hfrac * exp(M_LN10 * DMAX(logLambdaH2_e, -50.));

                double f_HD = DMIN(0.00126*f_molec , 4.0e-5*nH0); // ratio of HD molecules to H2 molecules: in low limit, HD easier to form so saturates at about 0.13% of H2 molecules, following Galli & Palla 1998, but obviously cannot exceed the cosmic ratio of D/H=4e-5
                double nH_over_ncrit = Lambda_H2_thin / Lambda_H2_thick;
                Lambda_HD = f_HD * Lambda_HD_thin / (1. + (f_HD/(f_molec+MIN_REAL_NUMBER))*nH_over_ncrit);
                Lambda_H2 = f_molec * Lambda_H2_thin / (1. + nH_over_ncrit); // correct cooling rates for densities above critical
                if(!isfinite(Lambda_H2) || Lambda_H2 < 0) {Lambda_H2=0;} // here to check vs underflow errors since dividing by some very small numbers, but in that limit Lambda should be negligible
                if(!isfinite(Lambda_HD) || Lambda_HD < 0) {Lambda_HD=0;} // here to check vs underflow errors since dividing by some very small numbers, but in that limit Lambda should be negligible
            }
            double Lambda_Metals_Neutral = nH0 * Lambda_Metals; // finally note our metal terms here are all for atomic or molecular, not ionized (handled in tables above)
            if(!isfinite(Lambda_Metals_Neutral) || Lambda_Metals_Neutral < 0) {Lambda_Metals_Neutral=0;} // here to check vs underflow errors since dividing by some very small numbers, but in that limit Lambda should be negligible
            LambdaMol = Lambda_Metals_Neutral + Lambda_H2 + Lambda_HD; // combine to get total cooling rate
#else
            /* approx to cooling function for solar metallicity and nH=1 cm^(-3) -- want to do something
             much better, definitely, but for now use this just to get some idea of system with cooling to very low-temp */
            LambdaMol = 2.8958629e-26/(pow(T/125.21547,-4.9201887)+pow(T/1349.8649,-1.7287826)+pow(T/6450.0636,-0.30749082));
            LambdaMol *= (1-shieldfac) / (1. + nHcgs/700.); // above the critical density, cooling rate suppressed by ~1/n; use critical density of CO[J(1-0)] as a proxy for this
            double Z_sol=1; /* if don't have actual metallicities, we'll assume solar */
#ifdef COOL_METAL_LINES_BY_SPECIES
            Z_sol = cooling_gas_phase_Z(0, target, pp, cell) / All.SolarAbundances[0]; /* use actual metallicity for this */
#endif
            LambdaMol *= (1+Z_sol)*(0.001 + 0.1*nHcgs/(1.+nHcgs) + 0.09*nHcgs/(1.+0.1*nHcgs) + Z_sol*Z_sol/(1.0+nHcgs)); // gives very crude estimate of metal-dependent terms //
#endif
            LambdaMol *= truncation_factor; // cutoff factor from above for where the tabulated rates take over at high temperatures
#if defined(RT_INFRARED)
            if(target < 0)
#endif
            {
                LambdaDust = gas_dust_heating_coeff(target,T,Tdust, pp, cell) * (T-Tdust);// Note our sign convention is such that positive lambda = gas cooling. The coefficient carries the high-temperature (sputtering) cut-off
                LambdaDust *= truncation_factor; // cutoff factor from above for where the tabulated rates take over at high temperatures
                if(!isfinite(LambdaDust)) {LambdaDust=0;} // here to check vs underflow errors since dividing by some very small numbers, but in that limit Lambda should be negligible
            }
            if(!isfinite(LambdaMol)) {LambdaMol=0;} // here to check vs underflow errors since dividing by some very small numbers, but in that limit Lambda should be negligible
            LambdaMol *= ((T-T_cmb_radeff)/(T+T_cmb_radeff)); // account (approximately) for the CMB temperature 'bath' (could more accurately subtract Lambda(T[cmb]), but that's an approximation as well that can give some odd results owing to not treating the solve for molecules indepedently there, so we use this form instead, which is generally good)
            if(LambdaMol > 0) {Lambda += LambdaMol;}
        }
#endif

        Heat = 0;  /* Now, collect heating terms */

#if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION)) && defined(GALSF_FB_FIRE_RT_HIIHEATING)
        // here we account for the fact that the local spectrum is softer than the UVB which includes AGN and is hardened by absorption within galaxies. we do this by simply lowering the effective heating rate [mean photon energy absorbed per ionization], which captures the leading-order effect //
        if(ct.J_UV != 0) {Heat_Ion_from_UVB = shieldfac / nHcgs * ((nH0 * ct.epsH0 + nHe0 * ct.epsHe0 + nHep * ct.epsHep) + ct.gJH0*(local_gammamultiplier-1.)*(nH0*2.9 + nHe0*0.44 + nHep*4.2e-4)*1.6e-12);} // this assumes an approximately IMF-averaged mean O-star Teff ~ 40000 K -- note the weights here for this correspond to mean energy per H ionization, so for H is just some energy in eV, but for He is weighted by relative ionization rate: softer spectrum translates to steeper dropoff of these terms
#else
        if(ct.J_UV != 0) {Heat_Ion_from_UVB = local_gammamultiplier * (nH0 * ct.epsH0 + nHe0 * ct.epsHe0 + nHep * ct.epsHep) / nHcgs * shieldfac;} // shieldfac allows for self-shielding from background
#endif
        Heat += Heat_Ion_from_UVB;
        
#if defined(RT_DISABLE_UV_BACKGROUND)
        Heat = 0;
#endif
#if defined(RT_CHEM_PHOTOION)
        /* add in photons from explicit radiative transfer (on top of assumed background) */
        if((target >= 0) && (nHcgs > MIN_REAL_NUMBER))
        {
            int k; double c_light_nH = C_LIGHT_CGS / (nHcgs * UNIT_LENGTH_IN_CGS) * UNIT_ENERGY_IN_CGS; // want physical cgs units for quantities below
            for(k = 0; k < N_RT_FREQ_BINS; k++)
            {
                if(RT_BAND_IS_IONIZING(k))
                {
                    double n_gamma_tot = have_cell_cache ? cr_cache->rt_ion_n_gamma[k] : rt_ionizing_band_photon_number_density(target, k, cell);
                    double c_nH_time_n_photons_vol = c_light_nH * n_gamma_tot; // gives photon flux
                    double cross_section_ion, kappa_ion, dummy;
                    if(All.rt_ion_G_HI[k] > 0)
                    {
                        cross_section_ion = nH0 * All.rt_ion_sigma_HI[k];
                        kappa_ion = cx_to_kappa * cross_section_ion;
                        dummy = All.rt_ion_G_HI[k] * cross_section_ion * c_nH_time_n_photons_vol;// (egy per photon x cross section x photon flux) :: attenuation factors [already in flux/energy update]: * slab_averaging_function(kappa_ion * Sigma_particle); // egy per photon x cross section x photon flux (w attenuation factors) // * slab_averaging_function(kappa_ion * abs_per_kappa_dt);  // commented-out terms not appropriate here based on how we treat RSOL terms
                        Heat += dummy;
                        Heat_Ion_from_RHD += dummy;
                    }
                    if(All.rt_ion_G_HeI[k] > 0)
                    {
                        cross_section_ion = nHe0 * All.rt_ion_sigma_HeI[k];
                        kappa_ion = cx_to_kappa * cross_section_ion;
                        dummy = All.rt_ion_G_HeI[k] * cross_section_ion * c_nH_time_n_photons_vol;// * slab_averaging_function(kappa_ion * Sigma_particle); // * slab_averaging_function(kappa_ion * abs_per_kappa_dt);  // commented-out terms not appropriate here based on how we treat RSOL terms
                        Heat += dummy;
                        Heat_Ion_from_RHD += dummy;
                    }
                    if(All.rt_ion_G_HeII[k] > 0)
                    {
                        cross_section_ion = nHep * All.rt_ion_sigma_HeII[k];
                        kappa_ion = cx_to_kappa * cross_section_ion;
                        dummy = All.rt_ion_G_HeII[k] * cross_section_ion * c_nH_time_n_photons_vol;// * slab_averaging_function(kappa_ion*Sigma_particle); // * slab_averaging_function(kappa_ion * abs_per_kappa_dt); // commented-out terms not appropriate here based on how we treat RSOL terms
                        Heat += dummy;
                        Heat_Ion_from_RHD += dummy;
                    }
                }
            }
        }
#endif

#if (defined(COSMIC_RAY_FLUID) || defined(COSMIC_RAY_SUBGRID_LEBRON)) && (N_CR_PARTICLE_BINS > 2) && !defined(CRFLUID_ALT_DISABLE_LOSSES)
        if(cr_cache && cr_cache->valid) {
            Heat += CR_gas_heating_from_precompute(n_elec, nH0, cr_cache->had_sum, cr_cache->coul_sum);
        } else {
            Heat += CR_gas_heating(target, n_elec, nH0, nHcgs, pp, cell); // CR hadronic+Coulomb+ionization heating //
        }
#else
        Heat += CR_gas_heating(target, n_elec, nH0, nHcgs, pp, cell); // CR hadronic+Coulomb+ionization heating //
#endif
#if defined(COOL_LOW_TEMPERATURES)
        if(LambdaMol<0) {Heat -= LambdaMol;} // Molecular line heating (Trad_mol_cooling_batch > Tgas) //
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION)
        if(LambdaMetal<0) {Heat -= LambdaMetal;} // potential net heating from low-temperature gas-phase metal line absorption //
#endif
#endif
        if(LambdaCompton<0) {Heat -= LambdaCompton;} /* Compton heating rather than cooling */

#if defined(GALSF_FB_FIRE_RT_LONGRANGE) || defined(RT_PHOTOELECTRIC) || defined(RT_ISRF_BACKGROUND)
        /* Photoelectric heating following Bakes & Thielens 1994 (also Wolfire 1995); now with 'update' from Wolfire 2005 for PAH [fudge factor 0.5 below] */
        if((target >= 0) && (T < 1.0e6))
        {
            double photoelec = photoelec_cached_valid ? photoelec_cached : get_FUV_G0(target, shieldfac, 0, pp, cell);
            if(photoelec > 0)
            {
                LambdaPElec = -1.3e-24 * photoelec / nHcgs * (pp[target].Metallicity[0]/All.SolarAbundances[0]) * return_dust_to_metals_ratio_vs_solar(target,0, pp, cell); // negative sign for lambda b/c heating
                double x_photoelec = photoelec * sqrt(T) / (0.5 * (1.0e-12+n_elec) * nHcgs);
                LambdaPElec *= 0.049/(1+pow(x_photoelec/1925.,0.73)) + 0.037*pow(T/1.0e4,0.7)/(1+x_photoelec/5000.);
#if defined(OUTPUT_COOLRATE_DETAIL)
                if(target >= 0) {cell[target].PElecHeatingRate = -LambdaPElec;}
#endif
                Heat -= LambdaPElec;
            }
        }
#endif
    }
  else				/* here we're outside of tabulated rates, T>CoolTables.Tmax K */
    {
        /* at high T (fully ionized); only free-free and Compton cooling are present.  Assumes no heating. */
        Heat = LambdaExc = LambdaExcH0 = LambdaExcHep = LambdaIon = LambdaIonH0 = LambdaIonHe0 = LambdaIonHep = LambdaRec = LambdaRecHp = LambdaRecHep = LambdaRecHepp = LambdaRecHepd = 0;
        nH0 = 0; nHp = 1.0; nHe0 = 0; nHep = 0; nHepp = yhelium(target, pp); n_elec = nHp + 2.0 * nHepp; /* very hot: H and He both fully ionized */
        *n_elec_eval = n_elec; /* save this value for the output cycle */

        LambdaFF = 1.42e-27 * sqrt(T) * (1.1 + 0.34 * exp(-(5.5 - logT) * (5.5 - logT) / 3)) * (nHp + 4 * nHepp) * n_elec * (1. + sqrt(T/0.4e10)); // free-free (with simplified relativistic correction)
        LambdaCompton = evaluate_Compton_heating_cooling_rate(target,T,nHcgs,n_elec,shieldfac, cell); // Compton
        Lambda = LambdaFF + DMAX(LambdaCompton,0);
    }

#if defined(RT_INFRARED)
    if(target >= 0) { /* attempt to account for gas-phase absorption self-opacity to cooling radiation here in limit where optically-thick regions are poorly resolved: only valid in some limits, so not really general here */
        double gas_self_absorption_opacity = 0.0;
        if(have_cell_cache) {
            struct rt_ir_gas_cell_state st_live = cr_cache->ir_gas_st;
#if defined(COOL_MOLECFRAC_NONEQM)
            st_live.k_mol_scale = cell[target].MolecularMassFraction;
#endif
            struct rt_ir_trad_gas_cache tc_self;
            tc_self.Trad_eval = -1.0;
            tc_self.have_k_electron = 0;
            tc_self.k_electron = 0.0;
            const double fdust_self = return_dust_to_metals_ratio_vs_solar(target, T, pp, cell);
            rt_kappa_adaptive_IR_from_cache(T, T, fdust_self, 0, 1, st_live, &tc_self,
                                            nullptr, nullptr, nullptr, &gas_self_absorption_opacity);
        } else {
            gas_self_absorption_opacity = rt_kappa_adaptive_IR_band(target,T,T,-1,-1, pp, cell);
        }
        double surface_density_fromcenter = have_cell_cache ? cr_cache->surface_density_fromcenter : (0.5 * (cell[target].Density*All.cf_a3inv) * (pp[target].Get_Particle_Size()*All.cf_atime));
        double tau_self = gas_self_absorption_opacity * surface_density_fromcenter, fcorr = 1./(1.+tau_self*tau_self);
        Heat*=fcorr; Lambda*=fcorr; LambdaMetal*=fcorr; LambdaNeb*=fcorr; LambdaExc*=fcorr; LambdaRec*=fcorr; LambdaIon*=fcorr; LambdaPElec*=fcorr; LambdaFF*=fcorr; LambdaMol*=fcorr; LambdaDust*=fcorr; LambdaCompton*=fcorr;
    }
#endif


#if defined(RT_NUV) || defined(RT_INFRARED)
    if(target>=0) { /* the bins hold this evaluation's emission only: the cooling solve evaluates the rate several times per step */
#if defined(RT_NUV)
        cell[target].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_NUV] = 0;
#endif
#if defined(RT_INFRARED)
        cell[target].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_INFRARED] = 0;
#endif
    }
#endif
#if defined(RT_NUV)
    double Lambda_rad_NUV = LambdaMetal; // most of LambdaMetal coming out in the NUV, as we define it
    Lambda_rad_NUV += LambdaNeb; // the nebular forbidden lines of photoionized gas, handed over from the metal tables above: they come out with the rest of LambdaMetal
    Lambda_rad_NUV += LambdaExc; // this represents gas kinetic energy lost to collisional excitation. but each is assumed to produce a cascade back to the ground state, which should emit. note collisional ionization is not included here since the thermal energy is lost to the ionization energy, not to radiation, and the recombination luminosity is tallied separately.
    //Lambda_rad_NUV += LambdaIon; // this is the collisional ionization, distinct from the recombination luminosity. per above, this isn't directly into radiation. if you assumed it did lead to recombination, could use instead of LambdaRec, though would then ignore all but collisional ionization equilibrium. we're usually assuming case B recombination (UV emitted photons re-absorbed), so we'll assume a cascade for these into NUV/optical and other bands [otherwise should be added to photo-ionizing band]. still ignore LambdaRec, because otherwise this will double-count the UV background
    Lambda_rad_NUV += LambdaRec * DMAX(1.-shieldfac,0.) * DMIN(1.,DMAX(0.,Heat_Ion_from_RHD/(Heat_Ion_from_UVB+Heat_Ion_from_RHD+MIN_REAL_NUMBER))); // recombination radiation -- needs to be rate-limited to avoid 2x-counting the UVB, which is what the shieldfac and local_gammamultiplier terms attempt to account for here
#if !defined(RT_PHOTOELECTRIC) // if this module is active, these photons are accounted for explicitly in the photoelectric bands
    Lambda_rad_NUV += LambdaPElec; // otherwise lump it in here as well since it overlaps this band (should deplete it appropriately)
#endif
#if !defined(RT_FREEFREE) // if this module is active, these photons are accounted for explicitly in the free-free bands
    if(logT >= 5.) {Lambda_rad_NUV += LambdaFF;} // this can be coming at a wide range of wavelengths of course, but if not explicitly followed, it will go in one bin or another depending on the gas temperature
#endif
    if(target>=0) {
        int which_bin_to_cool_to = RT_FREQ_BIN_NUV; // default to NUV bin
#if defined(RT_INFRARED)
        if(cell[target].Radiation_Temperature > 1.e4) {which_bin_to_cool_to = RT_FREQ_BIN_INFRARED;} // our more-accurate effective/adaptive IR band is already covering these wavelengths, rather than do the noisy step of cooling to NUV, re-absorbing with less accurate opacities and down-grading to the grey-band, just dump directly to the grey-band
#endif
#if defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) /* may want to make broader, but restrict to these flags for now */
        which_bin_to_cool_to = RT_FREQ_BIN_INFRARED; /* since we're using this here to represent much higher energies, it should always track this bin */
#endif
        cell[target].Lambda_RadiativeCooling_toRHDBins[which_bin_to_cool_to] += Lambda_rad_NUV;} // save this to be used later (include all misc terms that will appear in our NUV radiation umbrella)
#endif
    
#if defined(RT_INFRARED)
    double Lambda_rad_IR = LambdaMol; // include molecular line cooling, cold atomic cooling (in LambdaMol) and dust cooling here, since all coming out in the IR
    Lambda_rad_IR += LambdaCompton; // Compton cooling/heating influences things here as well. Need to be a bit careful because Compton cooling can, in very low-density regions, be off the CMB, which we aren't explicitly evolving. so may want to add a check here for this case. but in the limits of interest that term is small, so not so important here.
#if !defined(RT_FREEFREE) // if this module is active, these photons are accounted for explicitly in the free-free bands
    if(logT < 5.) {Lambda_rad_IR += LambdaFF;} // this can be coming at a wide range of wavelengths of course, but if not explicitly followed, it will go in one bin or another depending on the gas temperature
#endif
    if(target>=0) {cell[target].Lambda_RadiativeCooling_toRHDBins[RT_FREQ_BIN_INFRARED] += Lambda_rad_IR;} // save this to be used later (include all misc terms that will appear in our IR radiation umbrella)
#endif

#if defined(COOL_LOW_TEMPERATURES)
    /* now add the dust cooling/heating terms - for RT+cooling runs this must be performed after we know all other radiation cooling terms, 
     because we are performing a backward-Euler solve and need to determine the consistent IR radiation energy and Tdust at t+dt, solving
     the equations of gas+dust+radiation energy conservation with 0 dust heat capacity - note that Tdust is always in equilibrium in
     this system, and we should overwrite it with whatever we get here. */
#ifdef RT_INFRARED
    if(target >= 0) {LambdaDust = rt_ir_lambdadust_impl(target, T, pp, cell, have_cell_cache ? &cr_cache->dust_dE_inv : nullptr);} /* This updates Dust_Temperature and Lambda_RadiativeCooling_toRHDBins */
#endif
    if(LambdaDust>0) {Lambda += LambdaDust;} /* add the -positive- Lambda-dust associated with cooling */
    if(LambdaDust<0) {Heat -= LambdaDust;} // Dust collisional heating (Tdust > Tgas) //
#endif
#ifdef RT_COOLING_DUST_ONLY
    if(LambdaDust > 0) {Lambda = LambdaDust; Heat = 0;}
    if(LambdaDust <= 0) {Heat = -LambdaDust; Lambda = 0;}
#endif
    double Q = Heat - Lambda;
#if defined(OUTPUT_COOLRATE_DETAIL)
    if(target>=0) {cell[target].CoolingRate = Lambda; cell[target].HeatingRate = Heat;}
#endif
#if defined(COOL_LOW_TEMPERATURES) && !defined(COOL_LOWTEMP_THIN_ONLY)
    /* if we are in the optically thick limit, we need to modify the cooling/heating rates according to the appropriate limits;
        this flag does so by using a simple approximation. we consider the element as if it were a slab, with a column density
        calculated from the simulation properties and the Sobolev approximation. we then assume it develops an equilibrium internal
        temperature structure on a radiative diffusion timescale much faster than the dynamical time, and so the surface radiation
        from a photosphere can be simply related to the local density by the optical depth to infinity. the equations here follow
        Rafikov, 2007 (ApJ, 662, 642):
            denergy/dt/dArea = sigma*T^4 / fc(tau)
            fc(tau) = tau^eta + 1/tau (taking chi, phi~1; the second term describes the optically thin limit, which is calculated above
                more accurately anyways - that was just Kirchoff's Law; so we only need to worry about the first term)
            eta = 4*(gamma-1) / [gamma*(1+alpha+beta*(gamma-1)/gamma)], where gamma=real polytropic index, and alpha/beta follow
                an opacity law kappa=kappa_0 * P^alpha * T^beta. for almost all the regimes of interest, however, eta~1, which is also
                what is obtained for a convectively stable slab. so we will use this.
            now, this gives sigma*T^4/tau * Area_eff / nHcgs as the 'effective' cooling rate in our units of Heat or Lambda above.
                the nHcgs just puts it in the same volumetric terms. The Area_eff must be defined as ~m_particle/surface_density
                to have the same meaning for a slab as assumed in Rafikov (and to integrate correctly over all particles in the slab,
                if/when the slab is resolved). We estimate this in our usual fashion with the Sobolev-type column density
            tau = kappa * surface_density; we estimate kappa ~ 5 cm^2/g * (0.001+Z/Z_solar), as the frequency-integrated kappa for warm
                dust radiation (~150K), weighted by the dust-to-gas ratio (with a floor for molecular absorption). we could make this
                temperature-dependent, though, fairly easily - for this particular problem it won't make much difference
        This rate then acts as an upper limit to the net heating/cooling calculated above (restricts absolute value)
     */
    if( (nHcgs > 0.1) && (target >= 0) )  /* don't bother at very low densities, since youre not optically thick, and protect from target=-1 with GALSF_EFFECTIVE_EQS */
    {
        double surface_density = have_cell_cache ? cr_cache->column_cgs : (evaluate_NH_from_GradRho(cell[target].Gradients.Density,pp[target].KernelRadius,cell[target].Density,pp[target].NumNgb,1,target,pp) * UNIT_SURFDEN_IN_CGS); // converts to cgs
        double effective_area = (PROTONMASS_CGS / HYDROGEN_MASSFRAC) / surface_density; // the rates are per H nucleus (nHcgs = HYDROGEN_MASSFRAC*rho/m_p), so the slab rate per unit mass is weighted by the mass per H nucleus
        double kappa_eff; // effective kappa, accounting for metal abundance, temperature, and density //
	
	    kappa_eff = rt_kappa_adaptive_IR_band(target,T,T,0,1, pp, cell) / UNIT_SURFDEN_IN_CGS; // will return simple opacity law kappa = 0.1cm^2/g (T/10K)^2, capped at 5 cm^2/g, in code units [convert to physical here]
        if(kappa_eff < 0.1) {kappa_eff=0.1;}
        if(T>1500.){
            /* this is an approximate result for high-temperature opacities, but provides a pretty good fit from 1.5e3 - 1.0e9 K */
            double k_electron = 0.2 * (1. + HYDROGEN_MASSFRAC); //0.167 * n_elec; /* Thompson scattering (non-relativistic) */
            double k_molecular = 0.1 * pp[target].Metallicity[0]; /* molecular line opacities */

            double k_Hminus = 1.1e-25 * sqrt(pp[target].Metallicity[0] * rho) * pow(T,7.7); /* negative H- ion opacity */
            double k_Kramers = 4.0e25 * (1.+HYDROGEN_MASSFRAC) * (pp[target].Metallicity[0]+0.001) * rho / (T*T*T*sqrt(T)); /* free-free, bound-free, bound-bound transitions */
            double k_radiative = k_molecular + 1./(1./k_Hminus + 1./(k_electron+k_Kramers)); /* approximate interpolation between the above opacities */
            double k_conductive = 2.6e-7 * n_elec * T*T/(rho*rho); //*(1+pow(rho/1.e6,0.67) /* e- thermal conductivity can dominate at low-T, high-rho, here it as expressed as opacity */
            kappa_eff += 1./(1./k_radiative + 1./k_conductive); /* effective opacity including both heat carriers (this is exact) */
        }
        double tau_eff = kappa_eff * surface_density;
        double Lambda_Thick_BlackBody = 5.67e-5 * (T*T*T*T) * effective_area / ((1.+tau_eff) * nHcgs);
        if(Q > 0) {if(Q > Lambda_Thick_BlackBody) {Q=Lambda_Thick_BlackBody;}} else {if(Q < -Lambda_Thick_BlackBody) {Q=-Lambda_Thick_BlackBody;}}
    }
#endif

#if defined(OUTPUT_COOLRATE_DETAIL)
    if(target>=0) {cell[target].NetHeatingRateQ = Q;}
#endif
#ifdef OUTPUT_MOLECULAR_FRACTION
    if(target>=0) {
        const int can_reuse_fmolec = f_molec_raw_valid
#if defined(RT_INFRARED)
            && ((double)cell[target].Dust_Temperature == f_molec_tdust_seen)
#endif
            ;
        cell[target].MolecularMassFraction = can_reuse_fmolec
            ? f_molec_raw
            : Get_Gas_Molecular_Mass_Fraction(target, T, nH0, n_elec, sqrt(shieldfac)*(ct.gJH0/2.29e-10), pp, cell);
    }
#endif

#ifndef COOLING_OPERATOR_SPLIT
    /* add the hydro energy change directly: this represents an additional heating/cooling term, to be accounted for in the semi-implicit solution determined here. this is more accurate when tcool << tdynamical */
    if(target >= 0) {if(cell[target].CoolingIsOperatorSplitThisTimestep==0) {Q += cell[target].DtInternalEnergy / nHcgs;}}
#if defined(OUTPUT_COOLRATE_DETAIL)
    if(target >= 0) {cell[target].HydroHeatingRate = cell[target].DtInternalEnergy / nHcgs;}
#endif
#endif
    return Q;
} // ends CoolingRate
/* ---- END device-compilable cooling functions (do_the_cooling_for_particle through CoolingRate) ---- */



int InitCoolMemory(void)
{
    /* With Kokkos+CUDA (Kokkos+GPU), allocate cooling table arrays in CUDA unified
       memory via Kokkos so they are accessible from device kernels. The pointer variables
       themselves are __managed__ (see top of file), so assigning to them here is fine.
       Without GPU offload, use the normal mymalloc pool. */
    /* A table that could not be had is reported and leaves the pointer null; the
     * caller stops before MakeCoolingTable would fill it. Every rank asks for the
     * same sizes, so they reach the stop together. */
    int all_tables_obtained = 1;
#define COOLMEM(name, type, n) do { \
        const size_t _bytes = (size_t)(n) * sizeof(type); \
        name = (type *) gizmo_gpu_alloc_shared(_bytes, #name); \
        if(!name) { \
            all_tables_obtained = 0; \
            char _msg[256]; \
            snprintf(_msg, sizeof(_msg), \
                     "InitCoolMemory: could not allocate cooling table %s (%.1f MB)", \
                     #name, (double) _bytes / (1024.0 * 1024.0)); \
            gizmo_request_controlled_stop(7717, _msg, __FILE__, __LINE__, __FUNCTION__); \
        } else { \
            /* Advise device-preferred placement before first touch so small read-mostly tables (~714 KB) favor HBM. */ \
            gizmo_gpu_place_shared_device(name, _bytes, #name); \
        } \
    } while(0)
    COOLMEM(CoolTables.BetaH0,    double, NCOOLTAB + 1);
    COOLMEM(CoolTables.BetaHep,   double, NCOOLTAB + 1);
    COOLMEM(CoolTables.AlphaHp,   double, NCOOLTAB + 1);
    COOLMEM(CoolTables.AlphaHep,  double, NCOOLTAB + 1);
    COOLMEM(CoolTables.Alphad,    double, NCOOLTAB + 1);
    COOLMEM(CoolTables.AlphaHepp, double, NCOOLTAB + 1);
    COOLMEM(CoolTables.GammaeH0,  double, NCOOLTAB + 1);
    COOLMEM(CoolTables.GammaeHe0, double, NCOOLTAB + 1);
    COOLMEM(CoolTables.GammaeHep, double, NCOOLTAB + 1);
    COOLMEM(CoolTables.Betaff,    double, NCOOLTAB + 1);
#ifdef COOL_METAL_LINES_BY_SPECIES
    long i_nH=41; long i_T=176; long kspecies=(long)NUM_LIVE_SPECIES_FOR_COOLTABLES;
    COOLMEM(CoolTables.SpCoolTable0, float, kspecies*i_nH*i_T);
    if(All.ComovingIntegrationOn) { COOLMEM(CoolTables.SpCoolTable1, float, kspecies*i_nH*i_T); }
#endif
#undef COOLMEM
    /* Allocate host-DRAM shadow (~737 KB) on discrete GPU builds so host cooling never
     * reads device-preferred SharedSpace tables across PCIe/xGMI. */
    cooling_tables_free_host();
    if(all_tables_obtained && !gizmo_gpu_is_host_backend() && !gizmo_gpu_memory_is_host_coherent()) {
        struct cooling_tables_t tmp = CoolTables;
        bool host_ok = true;
#define COOLHOST(field, type, n) do { \
            tmp.field = (type *) malloc((size_t)(n) * sizeof(type)); \
            if(!tmp.field) {host_ok = false;} \
        } while(0)
        COOLHOST(BetaH0,    double, NCOOLTAB + 1);
        COOLHOST(BetaHep,   double, NCOOLTAB + 1);
        COOLHOST(AlphaHp,   double, NCOOLTAB + 1);
        COOLHOST(AlphaHep,  double, NCOOLTAB + 1);
        COOLHOST(Alphad,    double, NCOOLTAB + 1);
        COOLHOST(AlphaHepp, double, NCOOLTAB + 1);
        COOLHOST(GammaeH0,  double, NCOOLTAB + 1);
        COOLHOST(GammaeHe0, double, NCOOLTAB + 1);
        COOLHOST(GammaeHep, double, NCOOLTAB + 1);
        COOLHOST(Betaff,    double, NCOOLTAB + 1);
#ifdef COOL_METAL_LINES_BY_SPECIES
        COOLHOST(SpCoolTable0, float, kspecies*i_nH*i_T);
        if(All.ComovingIntegrationOn) { COOLHOST(SpCoolTable1, float, kspecies*i_nH*i_T); }
#endif
#undef COOLHOST
        if(host_ok) {
            CoolTablesHost = tmp;
            CoolTablesHost_owns_arrays = 1;
        } else {
            CoolTablesHost = tmp;
            CoolTablesHost_owns_arrays = 1;
            cooling_tables_free_host();
        }
    } else {
        CoolTablesHost = CoolTables;
    }
    return all_tables_obtained;
}



void MakeCoolingTable(void)
     /* Set up interpolation tables in T for cooling rates given in KWH, ApJS, 105, 19
        Hydrogen, Helium III recombination rates and collisional ionization cross-sections are updated */
{
    int i; double T,Tfact;
    if(All.MinGasTemp > 0.0) {CoolTables.Tmin = log10(All.MinGasTemp);} else {CoolTables.Tmin=-1.0;} // set minimum temperature in this table to some very low value if zero, where none of the cooling approximations above make sense
    CoolTables.deltaT = (CoolTables.Tmax - CoolTables.Tmin) / NCOOLTAB;
    /* minimum internal energy for neutral gas */
    for(i = 0; i <= NCOOLTAB; i++)
    {
        CoolTables.BetaH0[i] = CoolTables.BetaHep[i] = CoolTables.Betaff[i] = CoolTables.AlphaHp[i] = CoolTables.AlphaHep[i] = CoolTables.AlphaHepp[i] = CoolTables.Alphad[i] = CoolTables.GammaeH0[i] = CoolTables.GammaeHe0[i] = CoolTables.GammaeHep[i] = 0;
        T = pow(10.0, CoolTables.Tmin + CoolTables.deltaT * i);
        Tfact = 1.0 / (1 + sqrt(T / 1.0e5));
        if(118348. / T < 70.) {CoolTables.BetaH0[i] = 7.5e-19 * exp(-118348 / T) * Tfact;}
        if(473638. / T < 70.) {CoolTables.BetaHep[i] = 5.54e-17 * pow(T, -0.397) * exp(-473638 / T) * Tfact;}

        CoolTables.Betaff[i] = 1.43e-27 * sqrt(T) * (1.1 + 0.34 * exp(-(5.5 - log10(T)) * (5.5 - log10(T)) / 3));
        //CoolTables.AlphaHp[i] = 8.4e-11 * pow(T / 1000, -0.2) / (1. + pow(T / 1.0e6, 0.7)) / sqrt(T);	/* old Cen92 fit */
        //CoolTables.AlphaHep[i] = 1.5e-10 * pow(T, -0.6353); /* old Cen92 fit */
        //CoolTables.AlphaHepp[i] = 4. * CoolTables.AlphaHp[i];	/* old Cen92 fit */
        CoolTables.AlphaHp[i] = 7.982e-11 / ( sqrt(T/3.148) * pow((1.0+sqrt(T/3.148)), 0.252) * pow((1.0+sqrt(T/7.036e5)), 1.748) ); /* Verner & Ferland (1996) [more accurate than Cen92] */
        CoolTables.AlphaHep[i]= 9.356e-10 / ( sqrt(T/4.266e-2) * pow((1.0+sqrt(T/4.266e-2)), 0.2108) * pow((1.0+sqrt(T/3.676e7)), 1.7892) ); /* Verner & Ferland (1996) [more accurate than Cen92] */
        CoolTables.AlphaHepp[i] = 2. * 7.982e-11 / ( sqrt(T/(4.*3.148)) * pow((1.0+sqrt(T/(4.*3.148))), 0.252) * pow((1.0+sqrt(T/(4.*7.036e5))), 1.748) ); /* Verner & Ferland (1996) : ~ Z*alphaHp[1,T/Z^2] */

        if(470000.0 / T < 70) {CoolTables.Alphad[i] = 1.9e-3 * pow(T, -1.5) * exp(-470000 / T) * (1. + 0.3 * exp(-94000 / T));}
        if(157809.1 / T < 70) {CoolTables.GammaeH0[i] = 5.85e-11 * sqrt(T) * exp(-157809.1 / T) * Tfact;}
        if(285335.4 / T < 70) {CoolTables.GammaeHe0[i] = 2.38e-11 * sqrt(T) * exp(-285335.4 / T) * Tfact;}
        if(631515.0 / T < 70) {CoolTables.GammaeHep[i] = 5.68e-12 * sqrt(T) * exp(-631515.0 / T) * Tfact;}
    }
    cooling_tables_sync_host_atomic();
}


#ifdef COOL_METAL_LINES_BY_SPECIES

void LoadMultiSpeciesTables(void)
{
    if(All.ComovingIntegrationOn) {
        int i;
        double z;
        if(All.Time==All.TimeBegin) {
            All.SpeciesTableInUse=48;
            ReadMultiSpeciesTables(All.SpeciesTableInUse);
        }
        z=log10(1/All.Time)*48;
        i=(int)z;
        if(i<48) {
            if(i<All.SpeciesTableInUse) {
                All.SpeciesTableInUse=i;
                ReadMultiSpeciesTables(All.SpeciesTableInUse);
            }}
    } else {
        if(All.Time==All.TimeBegin) ReadMultiSpeciesTables(0);
    }
}

void ReadMultiSpeciesTables(int iT)
{
    /* read table w n,T for each species */
    long i_nH=41; long i_Temp=176; long kspecies=(long)NUM_LIVE_SPECIES_FOR_COOLTABLES; long i,j,k,r;
    /* int i_He=7;  int l; */
    FILE *fdcool; char *fname;

    fname=GetMultiSpeciesFilename(iT,0);
    if(ThisTask == 0) printf(" ..opening Cooling Table %s \n",fname);
    if(!(fdcool = fopen(fname, "r"))) {
        printf(" Cannot read species cooling table in file `%s'\n", fname); endrun(456); return;}
    for(i=0;i<kspecies;i++) {
        for(j=0;j<i_nH;j++) {
            for(k=0;k<i_Temp;k++) {
                r=fread(&CoolTables.SpCoolTable0[i*i_nH*i_Temp + j*i_Temp + k],sizeof(float),1,fdcool);
                if(r!=1) {printf(" Reached Cooling EOF! \n");
                }
            }}}
    fclose(fdcool);
    /*
     GetMultiSpeciesFilename(iT,&fname,1);
     if(!(fdcool = fopen(fname, "r"))) {
     printf(" Cannot read species (He) cooling table in file `%s'\n", fname); endrun(456);}
     for(i=0;i<2;i++)
     for(j=0;j<i_nH;j++)
     for(k=0;k<i_Temp;k++)
     for(l=0;l<i_He;l++)
     fread(&SpCoolTable0_He[i][j][k][l],sizeof(float),1,fdcool);
     fclose(fdcool);
     */
    if (All.ComovingIntegrationOn && i<48) {
        fname=GetMultiSpeciesFilename(iT+1,0);
        if(ThisTask == 0) printf(" ..opening (z+) Cooling Table %s \n",fname);
        if(!(fdcool = fopen(fname, "r"))) {
            printf(" Cannot read species 1 cooling table in file `%s'\n", fname); endrun(456); return;}
        for(i=0;i<kspecies;i++) {
            for(j=0;j<i_nH;j++) {
                for(k=0;k<i_Temp;k++) {
                    r=fread(&CoolTables.SpCoolTable1[i*i_nH*i_Temp + j*i_Temp + k],sizeof(float),1,fdcool);
                    if(r!=1) {printf(" Reached Cooling EOF! \n");
                    }
                }}}
        fclose(fdcool);
        /*
         GetMultiSpeciesFilename(iT+1,&fname,1);
         if(!(fdcool = fopen(fname, "r"))) {
         printf(" Cannot read species 1 (He) cooling table in file `%s'\n", fname); endrun(456);}
         for(i=0;i<2;i++)
         for(j=0;j<i_nH;j++)
         for(k=0;k<i_Temp;k++)
         for(l=0;l<i_He;l++)
         fread(&SpCoolTable1_He[i][j][k][l],sizeof(float),1,fdcool);
         fclose(fdcool);
         */
    }
    cooling_tables_sync_host_species();
}

char *GetMultiSpeciesFilename(int i, int hk)
{
    static char fname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    if(i<0) i=0; if(i>48) i=48;
    if(hk==0) {
        snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE,"./spcool_tables/spcool_%d",i);
    } else {
        snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE,"./spcool_tables/spcool_He_%d",i);
    }
    return fname;
}

#endif






/* table input (from file TREECOOL) for ionizing parameters */
#define JAMPL	1.0		/* amplitude factor relative to input table */
#define TABLESIZE 250		/* Max # of lines in TREECOOL -- needs to be at least one larger than number of non-zero lines */
static float inlogz[TABLESIZE];
static double gH0[TABLESIZE], gHe[TABLESIZE], gHep[TABLESIZE]; // upgrade from float to double, should read fine
static double eH0[TABLESIZE], eHe[TABLESIZE], eHep[TABLESIZE]; // upgrade from float to double, should read fine
static int nheattab;		/* length of table */


void ReadIonizeParams(const char *fname)
{
    int i; FILE *fdcool;
    if(!(fdcool = fopen(fname, "r"))) {printf(" Cannot read ionization table in file `%s'. Make sure the correct TREECOOL file is placed in the code run-time directory.\n", fname); endrun(456); return;}
    for(i=0; i<TABLESIZE; i++) {inlogz[i]=100; gH0[i]=0; gHe[i]=0; gHep[i]=0; eH0[i]=0; eHe[i]=0; eHep[i]=0;}
    char line[1024]; int n_rows = 0;
    while(fgets(line, sizeof(line), fdcool))
    {
        const char *text = line + strspn(line, " \t\r\n");
        if(*text == '\0' || *text == '#') {continue;} /* blank lines and comments (e.g. the citation header of the distributed tables) */
        char extra; /* the table keeps one row past the last entry (see TABLESIZE), and the extra conversion refuses anything after the seventh number */
        if(n_rows >= TABLESIZE-1 || sscanf(text, "%g %lg %lg %lg %lg %lg %lg %c", &inlogz[n_rows], &gH0[n_rows], &gHe[n_rows], &gHep[n_rows], &eH0[n_rows], &eHe[n_rows], &eHep[n_rows], &extra) != 7)
            {printf(" Ionization table `%s': row %d is not exactly 7 numbers, or the table has more than %d rows:\n %s\n", fname, n_rows+1, (int)TABLESIZE-1, text); fclose(fdcool); endrun(456); return;}
        n_rows++;
    }
    fclose(fdcool);
    for(i=0, nheattab=0; i<TABLESIZE; i++) {if(gH0[i] != 0.0) {nheattab++;} else {break;}} /*  nheattab is the number of entries in the table */
    if(ThisTask == 0) printf(" ..read ionization table [TREECOOL] with %d non-zero UVB entries in file `%s'. Make sure to cite the authors from which the UV background was compiled! (See user guide for the correct references).\n", nheattab, fname);
    if((ThisTask == 0) && (nheattab == 0)) {printf(" WARNING: the ionization table `%s' has no non-zero entries: this run has no UV background, and with it no tabulated metal-line cooling.\n", fname);}
}


void IonizeParams(void)
{
    IonizeParamsTable();
}



void IonizeParamsTable(void)
{
    int i, ilow, ihi;
    double logz, dzlow, dzhi;
    double redshift;

    if(All.ComovingIntegrationOn)
        {redshift = 1 / All.Time - 1;}
    else
    {
        /* in non-cosmological mode, still use, but adopt z=0 background */
#ifdef RT_ISRF_BACKGROUND
	redshift = All.RadiationBackgroundRedshift;
#else
        redshift = 0;
#endif
        /*
         CoolTables.gJHe0 = CoolTables.gJHep = CoolTables.gJH0 = CoolTables.epsHe0 = CoolTables.epsHep = CoolTables.epsH0 = CoolTables.J_UV = 0;
         return;
         */
    }

    logz = log10(redshift + 1.0);
    ilow = 0;
    if(nheattab <= 0) {CoolTables.gJHe0 = CoolTables.gJHep = CoolTables.gJH0 = CoolTables.epsHe0 = CoolTables.epsHep = CoolTables.epsH0 = CoolTables.J_UV = 0; cooling_tables_sync_host_scalars(); return;}
    for(i=0; i<nheattab; i++) {if(inlogz[i] < logz) {ilow = i;} else {break;}}
    ihi = i + 1;
    if(ilow >= nheattab) {ihi = i;}
    dzlow = logz - inlogz[ilow];
    dzhi = inlogz[ihi] - logz;
    if((logz > inlogz[nheattab - 1]) || (gH0[ilow] == 0) || (gH0[ihi] == 0) || (ilow > nheattab))
    {
        CoolTables.gJHe0 = CoolTables.gJHep = CoolTables.gJH0 = CoolTables.epsHe0 = CoolTables.epsHep = CoolTables.epsH0 = CoolTables.J_UV = 0;
        cooling_tables_sync_host_scalars();
        return;
    }
    else {CoolTables.J_UV = 1.e-21;}		/* irrelevant as long as it's not 0 */

    CoolTables.gJH0 = JAMPL * pow(10., (dzhi * log10(gH0[ilow]) + dzlow * log10(gH0[ihi])) / (dzlow + dzhi));
    CoolTables.gJHe0 = JAMPL * pow(10., (dzhi * log10(gHe[ilow]) + dzlow * log10(gHe[ihi])) / (dzlow + dzhi));
    CoolTables.gJHep = JAMPL * pow(10., (dzhi * log10(gHep[ilow]) + dzlow * log10(gHep[ihi])) / (dzlow + dzhi));
    CoolTables.epsH0 = JAMPL * pow(10., (dzhi * log10(eH0[ilow]) + dzlow * log10(eH0[ihi])) / (dzlow + dzhi));
    CoolTables.epsHe0 = JAMPL * pow(10., (dzhi * log10(eHe[ilow]) + dzlow * log10(eHe[ihi])) / (dzlow + dzhi));
    CoolTables.epsHep = JAMPL * pow(10., (dzhi * log10(eHep[ilow]) + dzlow * log10(eHep[ihi])) / (dzlow + dzhi));
    cooling_tables_sync_host_scalars();

    return;
}


void SetZeroIonization(void)
{
    CoolTables.gJHe0 = CoolTables.gJHep = CoolTables.gJH0 = 0; CoolTables.epsHe0 = CoolTables.epsHep = CoolTables.epsH0 = 0; CoolTables.J_UV = 0;
    cooling_tables_sync_host_scalars();
}


void IonizeParamsFunction(void)
{
    int i, nint;
    double a0, planck, ev, e0_H, e0_He, e0_Hep;
    double gint, eint, t, tinv, fac, eps;
    double at, beta, s;
    double pi;

#define UVALPHA         1.0
    double Jold = -1.0;
    double redshift;

    CoolTables.J_UV = 0.;
    CoolTables.gJHe0 = CoolTables.gJHep = CoolTables.gJH0 = 0.;
    CoolTables.epsHe0 = CoolTables.epsHep = CoolTables.epsH0 = 0.;


    if(All.ComovingIntegrationOn)	/* analytically compute params from power law J_nu */
    {
        redshift = 1 / All.Time - 1;

        if(redshift >= 6) {CoolTables.J_UV = 0.;}
        else
        {
            if(redshift >= 3) {CoolTables.J_UV = 4e-22 / (1 + redshift);}
            else
            {
                if(redshift >= 2) {CoolTables.J_UV = 1e-22;}
                else {CoolTables.J_UV = 1.e-22 * pow(3.0 / (1 + redshift), -3.0);}
            }
        }
        if(CoolTables.J_UV == Jold) {cooling_tables_sync_host_scalars(); return;}
        Jold = CoolTables.J_UV;
        if(CoolTables.J_UV == 0) {cooling_tables_sync_host_scalars(); return;}


        a0 = 6.30e-18;
        planck = 6.6262e-27;
        ev = 1.6022e-12;
        e0_H = 13.6058 * ev;
        e0_He = 24.59 * ev;
        e0_Hep = 54.4232 * ev;

        gint = 0.0;
        eint = 0.0;
        nint = 5000;
        at = 1. / ((double) nint);

        for(i = 1; i <= nint; i++)
        {
            t = (double) i;
            t = (t - 0.5) * at;
            tinv = 1. / t;
            eps = sqrt(tinv - 1.);
            fac = exp(4. - 4. * atan(eps) / eps) / (1. - exp(-2. * M_PI / eps)) * pow(t, UVALPHA + 3.);
            gint += fac * at;
            eint += fac * (tinv - 1.) * at;
        }

        CoolTables.gJH0 = a0 * gint / planck;
        CoolTables.epsH0 = a0 * eint * (e0_H / planck);
        CoolTables.gJHep = CoolTables.gJH0 * pow(e0_H / e0_Hep, UVALPHA) / 4.0;
        CoolTables.epsHep = CoolTables.epsH0 * pow((e0_H / e0_Hep), UVALPHA - 1.) / 4.0;

        at = 7.83e-18;
        beta = 1.66;
        s = 2.05;

        CoolTables.gJHe0 = (at / planck) * pow((e0_H / e0_He), UVALPHA) *
        (beta / (UVALPHA + s) + (1. - beta) / (UVALPHA + s + 1));
        CoolTables.epsHe0 = (e0_He / planck) * at * pow(e0_H / e0_He, UVALPHA) *
        (beta / (UVALPHA + s - 1) + (1 - 2 * beta) / (UVALPHA + s) - (1 - beta) / (UVALPHA + s + 1));

        pi = M_PI;
        CoolTables.gJH0 *= 4. * pi * CoolTables.J_UV;
        CoolTables.gJHep *= 4. * pi * CoolTables.J_UV;
        CoolTables.gJHe0 *= 4. * pi * CoolTables.J_UV;
        CoolTables.epsH0 *= 4. * pi * CoolTables.J_UV;
        CoolTables.epsHep *= 4. * pi * CoolTables.J_UV;
        CoolTables.epsHe0 *= 4. * pi * CoolTables.J_UV;
    }
    cooling_tables_sync_host_scalars();
}
#endif // !(CHIMES)


#if !defined(CHIMES) /* the in-code network's tables; CHIMES reads its own */
/* Check for required cooling data files and provide them from defaults if missing */
static bool file_exists(const char *path) {FILE *f = fopen(path, "r"); if(f) {fclose(f); return true;} return false;}

static void rank0_run_or_die(const char *cmd, const char *errmsg) {
    if(system(cmd) != 0) {printf(" *** %s ***\n", errmsg); endrun(456);}
}

static void ensure_cooling_tables_exist(void) {
    if(ThisTask == 0) {
        if(!file_exists("TREECOOL")) {
            std::string treecool_src = std::string(GIZMO_SOURCE_DIR) + "../data/cooling/TREECOOL";
            printf(" *** WARNING: TREECOOL not found in run directory. Copying default from %s — make sure this is the table you want! ***\n", treecool_src.c_str());
            rank0_run_or_die(("cp '" + treecool_src + "' TREECOOL").c_str(), "Could not copy TREECOOL from source tree. Place it in the run directory manually.");
        }
#ifdef COOL_METAL_LINES_BY_SPECIES
        if(!file_exists(GetMultiSpeciesFilename(0, 0))) {
            const char *url = "https://users.flatironinstitute.org/~mgrudic/gizmo_tests/spcool_tables.tgz";
            printf(" *** WARNING: spcool_tables not found in run directory. Downloading from %s — make sure these are the tables you want! ***\n", url);
            rank0_run_or_die(("curl -fsSL '" + std::string(url) + "' | tar xz").c_str(), "Download/extraction of spcool_tables failed. Place spcool_tables/ in the run directory manually.");
        }
#endif
    }
    MPI_Barrier(MPI_COMM_WORLD);
}
#endif /* !CHIMES */


void InitCool(void)
{
    if(ThisTask == 0) printf("Initializing cooling ...\n");

    All.Time = All.TimeBegin;
    set_cosmo_factors_for_current_time();

#ifdef COOL_GRACKLE
    InitGrackle();
#endif

#ifdef CHIMES
    snprintf(ChimesGlobalVars.MainDataTablePath, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/chimes_main_data.hdf5", ChimesDataPath);
    snprintf(ChimesGlobalVars.EqAbundanceTablePath, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/EqAbundancesTables/%s", ChimesDataPath, ChimesEqAbundanceTable);
    snprintf(ChimesGlobalVars.PhotoIonTablePath[0], DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/%s", ChimesDataPath, ChimesPhotoIonTable);

    // By default, use 1 spectrum, unless
    // stellar fluxes are enabled.
    ChimesGlobalVars.N_spectra = 1;

#ifdef CHIMES_STELLAR_FLUXES
    ChimesGlobalVars.N_spectra += CHIMES_LOCAL_UV_NBINS;

    int spectrum_idx;
    for (spectrum_idx = 1; spectrum_idx < ChimesGlobalVars.N_spectra; spectrum_idx++)
      snprintf(ChimesGlobalVars.PhotoIonTablePath[spectrum_idx], DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/starburstCrossSections/cross_sections_SB%d.hdf5", ChimesDataPath, spectrum_idx);
#endif

    if (ChimesUVBMode > 0)
      {
	ChimesGlobalVars.redshift_dependent_UVB_index = 0;
	if (ChimesUVBMode == 1)
	  ChimesGlobalVars.use_redshift_dependent_eqm_tables = 0;
	else
	  ChimesGlobalVars.use_redshift_dependent_eqm_tables = 1;
      }
    else
      {
	ChimesGlobalVars.redshift_dependent_UVB_index = -1;
	ChimesGlobalVars.use_redshift_dependent_eqm_tables = 0;
      }

    // Hybrid cooling has not yet been
    // implemented in Gizmo. Switch
    // it off for now.
    ChimesGlobalVars.hybrid_cooling_mode = 0;

    // Set the chimes_exit() function
    // to use the Gizmo-specific
    // chimes_gizmo_exit().
    chimes_exit = &chimes_gizmo_exit;

    // Initialise the CHIMES module.
    init_chimes(&ChimesGlobalVars);
    All.ChimesNumSpecies = ChimesGlobalVars.totalNumberOfSpecies;

#ifdef CHIMES_METAL_DEPLETION
    chimes_init_depletion_data();
#endif

#else // CHIMES
    if(!InitCoolMemory()) { return; }   /* tables absent: the stop is already requested */
    MakeCoolingTable();
    ensure_cooling_tables_exist();
    ReadIonizeParams("TREECOOL");
    IonizeParams();
#ifdef COOL_METAL_LINES_BY_SPECIES
    LoadMultiSpeciesTables();
#endif
    /* Cooling tables are allocated via Kokkos SharedSpace (__managed__ / UVM),
       so they are automatically accessible from device. No explicit
       #pragma omp target enter data needed (and the CoolTables #define aliases
       are incompatible with the OMP map syntax). */
#endif // CHIMES
}



#ifndef CHIMES
#ifdef COOL_METAL_LINES_BY_SPECIES
/* Metal-line table lookup — KOKKOS_FUNCTION so device kernels can call it */
template <typename ZFn>
KOKKOS_INLINE_FUNCTION
static double GetCoolingRateWSpeciesImpl(double nHcgs, double logT, int target, ZFn &&z_at)
{
    double ne_over_nh_tbl=1, Lambda=0;
    int k, N_species_active = (int)NUM_LIVE_SPECIES_FOR_COOLTABLES;

    /* pre-calculate the indices for density and temperature, then we just need to call the tables by species */
    int ixmax=40, iymax=175;
    int ix0, iy0, ix1, iy1;
    double dx, dy, dz, mdz;
    long i_T=iymax+1, inHT=i_T*(ixmax+1);
    if(All.ComovingIntegrationOn && All.SpeciesTableInUse<48) {dz=log10(1/All.Time)*48; dz=dz-(int)dz; mdz=1-dz;} else {dz=0; mdz=1;}

    /* A density that is not positive and finite, or a non-finite temperature,
     * cannot index these tables, and it means the cell reached cooling with
     * invalid state -- the real error is wherever that state was produced.
     * Report the values, which are the evidence for finding it, and stop.
     * Catching it here is not optional: log10 of a negative density is a NaN,
     * every comparison against a NaN is false, so a NaN would pass BOTH bounds
     * below and convert to a large negative table index. */
    if(!((nHcgs > 0) && isfinite(nHcgs) && isfinite(logT)))
    {
        GIZMO_DEVICE_DIAG_PRINTF("GetCoolingRateWSpecies: cell=%d reached the metal-line tables with unusable state "
               "nHcgs=%g logT=%g -- invalid upstream, stopping\n", target, nHcgs, logT);
        endrun(90001019);
        return 0;
    }

    dx = (log10(nHcgs)-(-8.0))/(0.0-(-8.0))*ixmax;
    dy = (logT-2.0)/(9.0-2.0)*iymax;
    /* written so that a NaN, if one ever reaches here, lands on 0 rather than
     * passing through: !(x>=0) is true for a NaN where x<0 is false */
    if(!(dx>=0)) {dx=0;} else {if(dx>ixmax) {dx=ixmax;}}
    ix0=(int)dx; ix1=ix0+1; if(ix1>ixmax) {ix1=ixmax;}
    dx=dx-ix0;
    if(!(dy>=0)) {dy=0;} else {if(dy>iymax) {dy=iymax;}}
    iy0=(int)dy; iy1=iy0+1; if(iy1>iymax) {iy1=iymax;}
    dy=dy-iy0;
    long index_x0y0=iy0+ix0*i_T, index_x0y1=iy1+ix0*i_T, index_x1y0=iy0+ix1*i_T, index_x1y1=iy1+ix1*i_T;

    const double mdx = 1.0 - dx, mdy = 1.0 - dy;
    const double w00 = mdx * mdy, w01 = mdx * dy, w10 = dx * mdy, w11 = dx * dy;
    const struct cooling_tables_t &ct = cooling_tables_active();
    auto interp_species = [&](long k_index) -> double {
        const long x0y0 = index_x0y0 + k_index, x0y1 = index_x0y1 + k_index;
        const long x1y0 = index_x1y0 + k_index, x1y1 = index_x1y1 + k_index;
        const double v0 = w00 * ct.SpCoolTable0[x0y0] + w01 * ct.SpCoolTable0[x0y1]
                        + w10 * ct.SpCoolTable0[x1y0] + w11 * ct.SpCoolTable0[x1y1];
        if(dz > 0) {
            const double v1 = w00 * ct.SpCoolTable1[x0y0] + w01 * ct.SpCoolTable1[x0y1]
                            + w10 * ct.SpCoolTable1[x1y0] + w11 * ct.SpCoolTable1[x1y1];
            return mdz * v0 + dz * v1;
        }
        return v0;
    };

    ne_over_nh_tbl = interp_species(0);
    if(ne_over_nh_tbl > 0)
    {
        const double inv_zfac = All.SolarAbundances[0] / 0.0127;
        for (k=1; k<N_species_active; k++)
        {
            long k_index = k * inHT;
            Lambda += interp_species(k_index) * (z_at(k+1) * inv_zfac / All.SolarAbundances[k+1]);
        }
        Lambda /= ne_over_nh_tbl;
    }
    return Lambda;
}

static KOKKOS_FUNCTION
double GetCoolingRateWSpeciesCached(double nHcgs, double logT, int target, const struct MetalLineCellCache &mc)
{
    if(!((nHcgs > 0) && isfinite(nHcgs) && isfinite(logT)))
    {
        GIZMO_DEVICE_DIAG_PRINTF("GetCoolingRateWSpecies: cell=%d reached the metal-line tables with unusable state "
               "nHcgs=%g logT=%g -- invalid upstream, stopping\n", target, nHcgs, logT);
        endrun(90001019);
        return 0;
    }
    const int ixmax = 40, iymax = 175;
    const long i_T = iymax + 1, inHT = i_T * (ixmax + 1);
    double dy = (logT - 2.0) / (9.0 - 2.0) * iymax;
    if(!(dy >= 0)) {dy = 0;} else {if(dy > iymax) {dy = iymax;}}
    const int iy0 = (int)dy;
    const int iy1 = (iy0 + 1 > iymax) ? iymax : (iy0 + 1);
    dy = dy - iy0;
    const long index_x0y0 = iy0 + mc.ix0_off, index_x0y1 = iy1 + mc.ix0_off;
    const long index_x1y0 = iy0 + mc.ix1_off, index_x1y1 = iy1 + mc.ix1_off;
    const double mdy = 1.0 - dy;
    const double w00 = mc.mdx * mdy, w01 = mc.mdx * dy, w10 = mc.dx * mdy, w11 = mc.dx * dy;
    const struct cooling_tables_t &ct = cooling_tables_active();
    const double dz = mc.dz, mdz = mc.mdz;
    auto interp_species = [&](long k_index) -> double {
        const long x0y0 = index_x0y0 + k_index, x0y1 = index_x0y1 + k_index;
        const long x1y0 = index_x1y0 + k_index, x1y1 = index_x1y1 + k_index;
        const double v0 = w00 * ct.SpCoolTable0[x0y0] + w01 * ct.SpCoolTable0[x0y1]
                        + w10 * ct.SpCoolTable0[x1y0] + w11 * ct.SpCoolTable0[x1y1];
        if(dz > 0) {
            const double v1 = w00 * ct.SpCoolTable1[x0y0] + w01 * ct.SpCoolTable1[x0y1]
                            + w10 * ct.SpCoolTable1[x1y0] + w11 * ct.SpCoolTable1[x1y1];
            return mdz * v0 + dz * v1;
        }
        return v0;
    };
    const double ne_over_nh_tbl = interp_species(0);
    double Lambda = 0.0;
    if(ne_over_nh_tbl > 0) {
        const int N_species_active = (int)NUM_LIVE_SPECIES_FOR_COOLTABLES;
        for(int k = 1; k < N_species_active; ++k) {
            const double zw = mc.z_wt[k];
            if(zw != 0.0) {Lambda += interp_species((long)k * inHT) * zw;}
        }
        Lambda /= ne_over_nh_tbl;
    }
    return Lambda;
}

static KOKKOS_FUNCTION
double GetCoolingRateWSpeciesCell(double nHcgs, double logT, int target, const struct particle_data *pp, const struct gas_cell_data *cell)
{
    return GetCoolingRateWSpeciesImpl(nHcgs, logT, target, [target, pp, cell](int idx) {return cooling_gas_phase_Z(idx, target, pp, cell);});
}


KOKKOS_FUNCTION
double GetLambdaSpecies(long k_index, long index_x0y0, long index_x0y1, long index_x1y0, long index_x1y1, double dx, double dy, double dz, double mdz)
{
    long x0y0 = index_x0y0 + k_index;
    long x0y1 = index_x0y1 + k_index;
    long x1y0 = index_x1y0 + k_index;
    long x1y1 = index_x1y1 + k_index;
    const struct cooling_tables_t &ct = cooling_tables_active();
    double i1, i2, j1, j2, w1, w2, u1;
    i1 = ct.SpCoolTable0[x0y0];
    i2 = ct.SpCoolTable0[x0y1];
    j1 = ct.SpCoolTable0[x1y0];
    j2 = ct.SpCoolTable0[x1y1];
    if(dz > 0)
    {
        i1 = mdz * i1 + dz * ct.SpCoolTable1[x0y0];
        i2 = mdz * i2 + dz * ct.SpCoolTable1[x0y1];
        j1 = mdz * j1 + dz * ct.SpCoolTable1[x1y0];
        j2 = mdz * j2 + dz * ct.SpCoolTable1[x1y1];
    }
    w1 = i1*(1-dy) + i2*dy;
    w2 = j1*(1-dy) + j2*dy;
    u1 = w1*(1-dx) + w2*dx;
    return u1;
}
#endif // COOL_METAL_LINES_BY_SPECIES
#endif // !(CHIMES)


#ifdef GALSF_FB_FIRE_RT_LONGRANGE
void selfshield_local_incident_uv_flux(void)
{   /* include local self-shielding with the following */
    /* Discrete-HBM device path (OTH-01/OTH-10): keeps GradRho -> Rad_Flux_UV/EUV
     * resident in HBM between hydro_gradient_calc() and hydro_force(), eliminating
     * per-step step_materialize_active() + ROCm HMM XNACK GPU->CPU->GPU page faults. */
    if(!gizmo_gpu_default_space_is_host()
       && !gizmo_gpu_memory_is_host_coherent()
       && gizmo_particle_storage_device_reads_in_place()
       && !gizmo_particle_storage_is_host_resident()
       && gizmo_controlled_stop_local_reason() == NULL)
    {
        StepActiveDeviceView active;
        if(step_borrow_active_device(active) && active.is_discrete_device())
        {
            const int n_act = active.count;
            if(n_act <= 0) {return;}
#ifdef ADAPTIVE_TREEFORCE_UPDATE
            int dev_frz_n = 0;
            const unsigned char *borrowed_d_frz = gpu_gravtree_borrow_frozen_device(active, &dev_frz_n);
            if(borrowed_d_frz && dev_frz_n < n_act) {borrowed_d_frz = nullptr;}
            if(!borrowed_d_frz) {gravity_frozen_require_host();}
            int frozen_n = 0;
            const unsigned char *h_frozen = borrowed_d_frz ? nullptr : gravity_treeforce_candidate_frozen_data(&frozen_n);
            const bool have_frozen = (borrowed_d_frz != nullptr) || (h_frozen != nullptr && frozen_n > 0);
            const bool order_ok = (borrowed_d_frz != nullptr)
                               || !have_frozen || gravity_treeforce_candidate_frozen_matches_active(active);
#else
            const int frozen_n = 0;
            const unsigned char *h_frozen = nullptr;
            const bool have_frozen = false;
            const bool order_ok = true;
            const unsigned char *borrowed_d_frz = nullptr;
#endif
            if(order_ok)
            {
                const bool need_stage_frz = have_frozen && (borrowed_d_frz == nullptr);
                const int copy_n = need_stage_frz ? ((frozen_n < n_act) ? frozen_n : n_act) : 0;
                bool frz_ready = !need_stage_frz;
                if(need_stage_frz)
                {
                    /* Retire any prior async selfshield consumer before touching/resizing staging buffers. */
                    selfshield_finish_async();
                    const size_t need = (size_t) copy_n;
                    if(g_selfshield_frz_cap >= need && g_selfshield_frz_pin && g_selfshield_frz_dev)
                    {
                        frz_ready = true;
                    }
                    else
                    {
                        size_t want = need + (need >> 2) + 256u;
                        if(!gizmo_device_has_room(want, 0.5)) {want = need;}
                        if(gizmo_device_has_room(want, 0.5))
                        {
                            unsigned char *nd = (unsigned char *) gizmo_gpu_alloc_device(want, "selfshield_frz_dev");
                            unsigned char *np = nd ? (unsigned char *) gizmo_gpu_alloc_pinned_host(want, "selfshield_frz_pin") : nullptr;
                            if(nd && np)
                            {
                                if(g_selfshield_frz_dev) {gizmo_gpu_free_device_unfenced(g_selfshield_frz_dev);}
                                if(g_selfshield_frz_pin) {gizmo_gpu_free_pinned_host(g_selfshield_frz_pin);}
                                g_selfshield_frz_dev = nd;
                                g_selfshield_frz_pin = np;
                                g_selfshield_frz_cap = want;
                                frz_ready = true;
                            }
                            else
                            {
                                if(np) {gizmo_gpu_free_pinned_host(np);}
                                if(nd) {gizmo_gpu_free_device_unfenced(nd);}
                            }
                        }
                    }
                }
                if(frz_ready)
                {
                    /* Retire any prior async selfshield launch via cheap event query before recording a new one. */
                    selfshield_finish_async();
                    using namespace particle_arena;
                    /* Targeted OTH-01 field groups: Rad_Flux_UV/EUV live in FG_RT and DelayTimeHII
                     * in FG_THERM_COOL (registered in gpu_particles_arena.cc), so unrelated host
                     * acquires do not stall on async selfshield_uv_flux completion. */
                    const FieldMask ss_reads = fields(FG_GEOM) | fields(FG_GRAD) | fields(FG_HYDRO_PRIM)
                        | fields(FG_THERM_COOL) | fields(FG_RT);
                    const FieldMask ss_writes = fields(FG_RT);
                    GIZMO_GPU_ENSURE_ALL_FRESH();
                    auto phase = device_begin(ss_reads, ss_writes, "selfshield_uv_flux");
                    auto *P_d = phase.p;
                    auto *C_d = phase.cell;
                    const int *d_act = active.ids;
                    const unsigned char *d_frz = borrowed_d_frz ? borrowed_d_frz
                        : (need_stage_frz ? g_selfshield_frz_dev : nullptr);
                    const double all_time = All.Time;
                    const double cf_a3inv = All.cf_a3inv;
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                    const double solar_z0 = All.SolarAbundances[0];
#endif
                    const Kokkos::DefaultExecutionSpace exec;
                    bool phase_open = true;
                    try
                    {
                        if(need_stage_frz && copy_n > 0)
                        {
                            memcpy(g_selfshield_frz_pin, h_frozen, (size_t) copy_n);
                            using Unm = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
                            Kokkos::deep_copy(exec,
                                Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Unm>(g_selfshield_frz_dev, (size_t) copy_n),
                                Kokkos::View<const unsigned char *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Unm>(g_selfshield_frz_pin, (size_t) copy_n));
                        }
                        Kokkos::parallel_for("selfshield_uv_flux", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_act),
                            KOKKOS_LAMBDA(const int idx) {
                                if(d_frz && !d_frz[idx]) {return;}
                                const int i = d_act[idx];
                                if(P_d[i].Type == 0)
                                {
                                    if((C_d[i].Rad_Flux_UV > 0) && (P_d[i].KernelRadius > 0) && (C_d[i].Density > 0) && (P_d[i].Mass > 0) && (all_time > 0))
                                    {
                                        C_d[i].Rad_Flux_UV  *= UNIT_FLUX_IN_CGS * 1276.19;
                                        C_d[i].Rad_Flux_EUV *= UNIT_FLUX_IN_CGS * 1276.19;
                                        const double surfdensity = evaluate_NH_from_GradRho(P_d[i].GradRho, P_d[i].KernelRadius, C_d[i].Density, P_d[i].NumNgb, 1, i, P_d);
                                        double tau_nuv = rt_kappa(i, RT_FREQ_BIN_FIRE_UV, P_d, C_d) * surfdensity;
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                                        tau_nuv *= (1.0e-3 + (P_d[i].Metallicity[0] / solar_z0) * return_dust_to_metals_ratio_vs_solar(i, 0, P_d, C_d));
#endif
                                        const double tau_euv = 3.7e6 * surfdensity * UNIT_SURFDEN_IN_CGS;
                                        C_d[i].Rad_Flux_UV  *= exp(-DMIN(tau_nuv, 90.));
                                        C_d[i].Rad_Flux_EUV *= 0.01 + 0.99 / (1.0 + 0.8 * tau_euv + 0.85 * tau_euv * tau_euv);
                                    }
                                    else
                                    {
                                        C_d[i].Rad_Flux_UV = C_d[i].Rad_Flux_EUV = 0;
                                    }
#if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION)) && defined(GALSF_FB_FIRE_RT_HIIHEATING) && !defined(CHIMES_HII_REGIONS)
                                    if(C_d[i].DelayTimeHII > 0)
                                    {
                                        const double n1000 = C_d[i].Density * cf_a3inv * UNIT_DENSITY_IN_NHCGS / 1000.;
                                        const double flux_compactHII = DMAX(0.85 * pow(n1000, 1. / 3.), 1) * 2.6e5 * n1000;
                                        C_d[i].Rad_Flux_UV  += flux_compactHII;
                                        C_d[i].Rad_Flux_EUV += flux_compactHII;
                                    }
#endif
                                }
                            });
                        phase_open = false;
                        device_end(phase);
#ifdef ADAPTIVE_TREEFORCE_UPDATE
                        if(borrowed_d_frz) {gpu_gravtree_note_frozen_device_use();}
#endif
                        /* Async completion: hydro_force() follows on DefaultExecutionSpace;
                         * drain via event query (zero fence if complete) at stop/host boundaries. */
                        if(!g_selfshield_done_event) {g_selfshield_done_event = gizmo_gpu_stream_event_create();}
                        g_selfshield_done_event_recorded = g_selfshield_done_event
                            && (gizmo_gpu_stream_event_record(g_selfshield_done_event) == 0);
                        if(g_selfshield_done_event_recorded)
                        {
                            g_selfshield_pending_count = n_act;
                        }
                        else
                        {
                            exec.fence("selfshield_uv_flux");
                            if(gizmo_gpu_check_last_error("selfshield_uv_flux", n_act, 0))
                            {
                                gizmo_request_controlled_stop(7711, "selfshield_local_incident_uv_flux: device kernel failed",
                                                              __FILE__, __LINE__, __FUNCTION__);
                            }
                        }
                        return;
                    }
                    catch(...)
                    {
                        if(phase_open && phase.p) {device_end(phase);}
                        try {exec.fence("selfshield_uv_flux_recover");}
                        catch(...)
                        {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "selfshield_local_incident_uv_flux: recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        gizmo_request_controlled_stop(7711, "selfshield_local_incident_uv_flux: device kernel threw",
                                                      __FILE__, __LINE__, __FUNCTION__);
                        return;
                    }
                }
            }
        }
    }

    selfshield_finish_async();
    particle_arena::wait_host_ready(
        particle_arena::fields(particle_arena::FG_GEOM) | particle_arena::fields(particle_arena::FG_GRAD)
        | particle_arena::fields(particle_arena::FG_HYDRO_PRIM) | particle_arena::fields(particle_arena::FG_THERM_COOL)
        | particle_arena::fields(particle_arena::FG_RT),
        "selfshield_uv_flux_host");
#ifdef ADAPTIVE_TREEFORCE_UPDATE
    gravity_frozen_require_host();
#endif
    OTH_HOST_ACQ_IF(true);
    step_materialize_active();
    const int n_act = (int)ActiveParticleList.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int idx = 0; idx < n_act; ++idx)
    {
        int i = ActiveParticleList[idx];
#ifdef ADAPTIVE_TREEFORCE_UPDATE
        if(!gravity_treeforce_candidate_frozen(idx)) {continue;} /* tree walk skipped this step: the cell still holds the last walk's flux, already converted and attenuated below, so keep it as is */
#endif
        if(P[i].Type==0)
        {
            if((CellP[i].Rad_Flux_UV>0) && (P[i].KernelRadius>0) && (CellP[i].Density>0) && (P[i].Mass>0) && (All.Time>0))
            {
                CellP[i].Rad_Flux_UV *= UNIT_FLUX_IN_CGS * 1276.19; CellP[i].Rad_Flux_EUV *= UNIT_FLUX_IN_CGS * 1276.19; // convert to Habing units (normalize strength to local MW field in this [narrow] band, so not the 'full' Habing flux)
                double surfdensity = evaluate_NH_from_GradRho(P[i].GradRho,P[i].KernelRadius,CellP[i].Density,P[i].NumNgb,1,i); // in CGS
                double tau_nuv = rt_kappa(i,RT_FREQ_BIN_FIRE_UV, P, CellP) * surfdensity; // optical depth: this part is attenuated by dust //
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
                tau_nuv *= (1.0e-3 + (P[i].Metallicity[0]/All.SolarAbundances[0])*return_dust_to_metals_ratio_vs_solar(i,0, P, CellP)); // if using older FIRE defaults, this was manually added instead of rolled into rt_kappa -- annoying but here for completeness //
#endif
                double tau_euv = 3.7e6 * surfdensity * UNIT_SURFDEN_IN_CGS; // optical depth: 912 angstrom kappa_euv: opacity from neutral gas //
                CellP[i].Rad_Flux_UV *= exp(-DMIN(tau_nuv,90.)); // attenuate [important in newer modules depending on UV flux to fully-attenuate down to << 1e-6 in dense gas]
                //CellP[i].Rad_Flux_UV *= 0.01 + 0.99/(1.0 + 0.8*tau_nuv + 0.85*tau_nuv*tau_nuv); // attenuate (for clumpy medium with hard-minimum 1% scattering)
                //CellP[i].Rad_Flux_EUV *= exp(-DMIN(tau_euv,90.)); // attenuate [important in newer modules depending on UV flux to fully-attenuate down to << 1e-6 in dense gas]
                CellP[i].Rad_Flux_EUV *= 0.01 + 0.99/(1.0 + 0.8*tau_euv + 0.85*tau_euv*tau_euv); // attenuate (for clumpy medium with hard-minimum 1% scattering) //
            } else {CellP[i].Rad_Flux_UV = CellP[i].Rad_Flux_EUV = 0;}
#if ((GALSF_FB_FIRE_STELLAREVOLUTION > 2) || !defined(GALSF_FB_FIRE_STELLAREVOLUTION)) && defined(GALSF_FB_FIRE_RT_HIIHEATING) && !defined(CHIMES_HII_REGIONS)
            if(CellP[i].DelayTimeHII > 0)
            {   /* assign typical strong HII region flux + enough flux to maintain cell fully-ionized, regardless (x'safety-factor') */
                double n1000 = CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS / 1000.; // density in 1000 cm^-3
                double flux_compactHII = DMAX(0.85*pow(n1000,1./3.) , 1) * 2.6e5*n1000; // set to typical value in HII region or minimum needed to maintain f_neutral < 1e-5-ish, whichever is larger
                CellP[i].Rad_Flux_UV += flux_compactHII; CellP[i].Rad_Flux_EUV += flux_compactHII;
            }
#endif
        }
    }
}
#endif




/* Safe log-linear interpolation a^f0 * b^f1 without 0 * -inf NaN at endpoints or nonpositive operands. */
static KOKKOS_INLINE_FUNCTION double cooling_log_interp_pos(double f0, double a, double f1, double b)
{
    if(f1 <= 0.0) {return a;}
    if(f0 <= 0.0) {return b;}
    if(a <= 0.0 || b <= 0.0) {return 0.0;}
    return exp(f0 * log(a) + f1 * log(b));
}

/* subroutine to update the molecular fraction using our implicit solver for a simple --single-species-- network (just H2) */
COOLING_MOLEC_NOINLINE_FUNCTION
static void update_explicit_molecular_fraction_impl(int i, double dtime_cgs, struct particle_data *pp, struct gas_cell_data *cell, const struct CoolingFinalState *final_state_opt)
{
    if(dtime_cgs <= 0) {return;}
#ifdef COOL_MOLECFRAC_NONEQM
    // first define a number of environmental variables that are fixed over this update step
    double fH2_initial = cell[i].MolecularMassFraction_perNeutralH; // initial molecular fraction per H atom, entering this subroutine, needed for update below
    double xn_e=1, nh0=0, nHe0=1, nHepp=0, nhp=0, nHep=0, temperature, mu_meanwt=1, rho=cell[i].Density*All.cf_a3inv, u0=cell[i].InternalEnergy;
    /* this runs inside the cooling solver, where the helium ionization state is wanted at full
       accuracy for the molecular rates below, so solve for it here as this always has [assumes a
       fixed value of fH2 at the previous update value] */
    double lgm_mol;
    if(final_state_opt && final_state_opt->valid) {
        temperature = final_state_opt->temperature;
        xn_e        = final_state_opt->ne;
        nh0         = final_state_opt->nHI;
        nhp         = final_state_opt->nHII;
        nHe0        = final_state_opt->nHeI;
        nHep        = final_state_opt->nHeII;
        nHepp       = final_state_opt->nHeIII;
        lgm_mol     = (final_state_opt->lgm >= 0.0) ? final_state_opt->lgm : return_local_gammamultiplier(i, cell);
    } else {
        xn_e = cell[i].Ne; nh0 = cell[i].HI;
        lgm_mol = return_local_gammamultiplier(i, cell);
        struct PhysicsTablesView tables_view_mol = cooling_owner_tables_view();
#if defined(RT_CHEM_PHOTOION)
        double rt_sums_mol[3] = {0.0, 0.0, 0.0};
        cooling_rt_photoion_band_sums(i, cell, &rt_sums_mol[0], &rt_sums_mol[1], &rt_sums_mol[2], nullptr);
        const double *rt_sums_mol_ptr = rt_sums_mol;
#else
        const double *rt_sums_mol_ptr = nullptr;
#endif
        temperature = convert_u_to_temp_impl(u0*UNIT_SPECEGY_IN_CGS, rho*UNIT_DENSITY_IN_CGS, i, &xn_e, &nh0, &nhp, &nHe0, &nHep, &nHepp, &mu_meanwt, pp, cell, &tables_view_mol, rt_sums_mol_ptr, lgm_mol);
    }
    double T=1, f_dustgas_solar=1, urad_G0=1, xH0=1, x_e=0, nH_cgs=HYDROGEN_MASSFRAC*rho*UNIT_DENSITY_IN_NHCGS; // nH_cgs is the number density of hydrogen nuclei, which the abundances below are relative to
    f_dustgas_solar=1; urad_G0=1; // initialize metal/dust and radiation fields. will assume solar-Z and spatially-uniform Habing field for incident FUV radiation unless reset below.
#ifdef RT_ISRF_BACKGROUND
    urad_G0 = All.InterstellarRadiationFieldStrength;
#if !defined(RADTRANSFER) || defined(RT_USE_GRAVTREE)
    urad_G0 = get_FUV_G0(i, 0, 0, pp, cell); /* no transported FUV band: the background as photoelectric heating takes it (Draine field, dust-attenuated along the column); H2 self-shielding is applied below */
#endif
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
    if(cell[i].DelayTimeHII > 0) {cell[i].MolecularMassFraction_perNeutralH=cell[i].MolecularMassFraction=0; return;} // force gas flagged as in HII regions to have zero molecular fraction
#endif
    if(temperature > 3.e5) {cell[i].MolecularMassFraction_perNeutralH=cell[i].MolecularMassFraction=0; return;} else {T=temperature;} // approximations below not designed for high temperatures, should simply give null
    xH0 = DMIN(DMAX(nh0, 0.),1.); // get neutral fraction [given by call to this program]
    if(xH0 <= MIN_REAL_NUMBER) {cell[i].MolecularMassFraction_perNeutralH=cell[i].MolecularMassFraction=0; return;} // no neutral gas, no molecules!
    x_e = DMIN(DMAX(xn_e, 0.),2.); // get free electron ratio [number per H nucleon]
    const struct cooling_tables_t &ct = cooling_tables_active();
    double log_T=log10(T), ln_T=log(T), gamma_12=lgm_mol*ct.gJH0/1.0e-12, shieldfac=return_uvb_shieldfac(i,gamma_12,nH_cgs,log_T, cell), urad_from_uvb_in_G0=sqrt(shieldfac)*(ct.gJH0/2.29e-10); // estimate UVB contribution if we have partial shielding, to full photo-dissociation rates //
#ifdef METALS
    f_dustgas_solar=(pp[i].Metallicity[0]/All.SolarAbundances[0])*return_dust_to_metals_ratio_vs_solar(i,0, pp, cell); // this is only used for the dust-phase formation rates below, so just the dust term here
#endif
    /* get incident radiation field from whatever module we are using to track it */
#ifdef GALSF_FB_FIRE_RT_LONGRANGE
#if defined(RT_ISRF_BACKGROUND) && !defined(CHIMES) && (!defined(RADTRANSFER) || defined(RT_USE_GRAVTREE))
    urad_G0 = DMAX(get_FUV_G0(i, 0, 0, pp, cell), 1.e-10); /* local long-range UV plus dust-attenuated ISRF (UVB added once below) */
#else
    urad_G0 = DMAX(cell[i].Rad_Flux_UV, 1.e-10); // note this is ALREADY self-shielded by dust, so we need to be careful about 2x-counting the self-shielding approximation below; hence limit this to a rather sizeable value  //
#endif
#endif
#if defined(RT_PHOTOELECTRIC) || defined(RT_LYMAN_WERNER)
    int whichbin = RT_FREQ_BIN_LYMAN_WERNER;
#if !defined(RT_LYMAN_WERNER)
    whichbin = RT_FREQ_BIN_PHOTOELECTRIC; // use photo-electric bin as proxy (very close) if don't evolve LW explicitly
#endif
    urad_G0 = cell[i].Rad_E_gamma[whichbin] * (cell[i].Density*All.cf_a3inv/cell[i].Mass) * UNIT_EGY_DENSITY_IN_HABING; // convert to Habing field //
#endif
    urad_G0 += urad_from_uvb_in_G0; // include whatever is contributed from the meta-galactic background, fed into this routine
    urad_G0 = DMIN(DMAX( urad_G0 , 1.e-10 ) , 1.e10 ); // limit values, because otherwise exponential self-shielding approximation easily artificially gives 0 incident field
#ifdef RT_INFRARED
    urad_G0 += rt_irband_egydensity_in_band(i,11.2,500., cell) * UNIT_EGY_DENSITY_IN_HABING; // add contribution from the adaptive band
#endif
    // define a number of variables needed in the shielding module
    double dx_cell = pp[i].Get_Particle_Size() * All.cf_atime; // cell size
    double surface_density_H2_0 = 5.e14 * 2.*PROTONMASS_CGS, x_exp_fac=0.00085, w0=0.2; // mass column of the characteristic H2 column [5e14 molecules per cm^2] for -molecular line- self-shielding
    w0 = 0.035; // actual calibration from Drain, Gnedin, Richings, others: 0.2 is more appropriate as a re-calibration for sims doing local eqm without ability to resolve shielding at higher columns
    //double surface_density_local = xH0 * cell[i].Density * All.cf_a3inv * dx_cell * UNIT_SURFDEN_IN_CGS; // this is -just- the [neutral] depth through the local cell/slab. note G0 is -already- attenuated in the pre-processing by dust.
    double surface_density_local = HYDROGEN_MASSFRAC * xH0 * evaluate_NH_from_GradRho(pp[i].GradRho,pp[i].KernelRadius,cell[i].Density,pp[i].NumNgb,1,i,pp) * UNIT_SURFDEN_IN_CGS; // this is -just- the [neutral] depth to infinity with our Sobolev-type approximation. Note G0 is already attenuated by dust, but we need to include H2 self-shielding, for which it is appropriate to integrate to infinity.
    double v_thermal_rms = 0.111*sqrt(T); // sqrt(3*kB*T/2*mp), since want rms thermal speed of -molecular H2- in kms
    double gradv = cell[i].velocity_gradient_norm();
    double dv_turb=gradv*dx_cell*UNIT_VEL_IN_KMS; // delta-velocity across cell
    double x00 = surface_density_local / surface_density_H2_0, x01 = x00 / (sqrt(1. + 3.*dv_turb*dv_turb/(v_thermal_rms*v_thermal_rms)) * sqrt(2.)*v_thermal_rms), y_ss, x_ss_1, x_ss_sqrt, fH2_tmp, fH2_max, fH2_min, Q_max, Q_min, Q_initial; // variable needed below. note the x01 term corrects following Gnedin+Draine 2014 for the velocity gradient at the sonic scale, assuming a Burgers-type spectrum [their Eq. 3]
    double b_time_Mach = 0.5 * dv_turb / (v_thermal_rms/sqrt(3.)); // cs_thermal for molecular [=rms v_thermal / sqrt(3)], dv_turb to full inside dx, assume "b" prefactor for compressive-to-solenoidal ratio corresponding to the 'natural mix' = 0.5. could further multiply by 1.58 if really needed to by extended dvturb to 2h = H, and vthermal from molecular to atomic for the generating field, but not as well-justified
#if defined(GALSF_ISMDUSTCHEM_MODEL) && defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
    cell[i].ISMDustChem_MachNumber = dv_turb / (v_thermal_rms/sqrt(3.)); // dust evolution model uses local mach number/clumping factors for numerous calculations
#endif
    double clumping_factor = 1. + b_time_Mach*b_time_Mach; // this is the exact clumping factor for a standard lognormal PDF with S=ln[1+b^2 Mach^2] //
    double clumping_factor_3 = clumping_factor*clumping_factor*clumping_factor; // clumping factor N for <rho^n>/<rho>^n = clumping factor^(N*(N-1)/2) //
    
    /* evolve dot[nH2]/nH0 = d_dt[fH2[neutral]] = (1/nH0) * (a_Z*rho_dust*nHI [dust formation] + a_GP*nHI*ne [gas-phase formation] + b_3B*nHI*nHI*(nHI+nH2/8) [3-body collisional form] - b_H2HI*nHI*nH2 [collisional dissociation]
        - b_H2H2*nH2*nH2 [collisional mol-mol dissociation] - Gamma_H2^LW * nH2 [photodissociation] - Gamma_H2^+ [photoionization] - xi_H2*nH2 [CR ionization/dissociation] ) */
    double fH2=0, sqrt_T=sqrt(T), nH0=xH0*nH_cgs, EXPmax=90.; int iter=0; // define some variables for below, including neutral H number density, free electron number, etc.
    double x_p = DMIN(DMAX(nhp , x_e/10.), 2.); // get free H+ fraction [cap because irrelevant to below in very low regime //
    /* use interpolation function from Glover & Abel 2008 [GA08], section 2.1.3, for interpolating between ground state (v=0) and LTE assumptions for states for collisional dissociation rates */
    double xH2_guess=DMAX(DMIN(cell[i].MolecularMassFraction,1.),0.), xH_guess=DMAX(1.-xH2_guess,0), xHe_guess=nHe0+nHep+nHepp; // abundances per hydrogen nucleus, as in GA08
    double logT4=log_T-4., ncr_H=exp(M_LN10*(3.0-0.416*logT4-0.327*logT4*logT4)), ncr_H2=exp(M_LN10*(4.845-1.3*logT4+1.62*logT4*logT4)), ncr_He=exp(M_LN10*(5.0792*(1.-1.23e-5*(T-2000.))));
    double ncrit = 1./(xH_guess/ncr_H + xH2_guess/ncr_H2 + xHe_guess/ncr_He), n_ncrit=nH_cgs/ncrit, f_v0_LTE=1./(1.+n_ncrit), f_LTE_v0 = 1.-f_v0_LTE;

    double b_H2Hp = DMAX(0., -3.3232183e-7 + 3.3735382e-7*ln_T -1.4491368e-7*ln_T*ln_T + 3.4172805e-8*ln_T*ln_T*ln_T -4.7813720e-9*ln_T*ln_T*ln_T*ln_T +3.9731542e-10*ln_T*ln_T*ln_T*ln_T*ln_T -1.8171411e-11*ln_T*ln_T*ln_T*ln_T*ln_T*ln_T +3.5311932e-13*ln_T*ln_T*ln_T*ln_T*ln_T*ln_T*ln_T) * exp(-DMIN(21237.15/T,EXPmax)) * (nhp*nH_cgs) * clumping_factor; // H2-H+ dissociation, GA08-TableA1-7; note their expression (GA08) has an error where they write log[T] but this gives unphysical values. it should be ln[T], as it is correctly written in the original Savin et al. 2004 paper from which this fitting function is taken
    double b_H2e_v0 = 4.49e-9 * pow(T,0.11) * exp(-DMIN(101858./T,EXPmax)), b_H2e_LTE = 1.91e-9 * pow(T,0.136) * exp(-DMIN(53407.1/T,EXPmax)), b_H2e = cooling_log_interp_pos(f_v0_LTE, b_H2e_v0, f_LTE_v0, b_H2e_LTE) * (x_e*nH_cgs) * clumping_factor; // collisional H2-e- dissociation; GA08-A1-8
    double b_H2HI_v0 = 6.67e-12 * sqrt_T * exp(-DMIN(1.+63593./T,EXPmax)), b_H2HI_LTE = 3.52e-9 * exp(-DMIN(43900./T,EXPmax)), b_H2HI = cooling_log_interp_pos(f_v0_LTE, b_H2HI_v0, f_LTE_v0, b_H2HI_LTE) * (xH0*nH_cgs) * clumping_factor; // collisional H2-H dissociation; GA08-A1-10
    double b_H2H2_v0 = 5.996e-30 * pow(T,4.1881) * exp(-DMIN(54657.4/T,EXPmax)) / pow(1. + 6.761e-6*T , 5.6881), b_H2H2_LTE = 1.3e-9 * exp(-DMIN(53300./T,EXPmax)), b_H2H2 = cooling_log_interp_pos(f_v0_LTE, b_H2H2_v0, f_LTE_v0, b_H2H2_LTE) * (xH0*nH_cgs/2.) * clumping_factor; // collisional H2-H2 dissociation; GA08-A1-10
    double b_H2He_v0_log = -27.029 + 3.801*log_T - 29487./T, b_H2He_LTE_log = -2.729 - 1.75*log_T - 23474./T, b_H2He = exp(M_LN10 * (f_v0_LTE*b_H2He_v0_log + f_LTE_v0*b_H2He_LTE_log)) * (nHe0*nH_cgs) * clumping_factor; // collisional H2-He dissociation, GA08-A1-11
    double b_H2Hep = (3.7e-14*exp(DMIN(35./T,EXPmax)) + 7.2e-15) * ((nHep+nHepp)*nH_cgs) * clumping_factor; // collisional H2-He+ dissociation, GA08-A1-24+25
    // D questionable - this will really just convert to HD, should exclude here
    double b_H2D; if(T<=2000.) {b_H2D=exp(M_LN10 * (-56.4737 +5.88886*log_T +7.19692*log_T*log_T +2.25069*log_T*log_T*log_T -2.16903*log_T*log_T*log_T*log_T +0.317887*log_T*log_T*log_T*log_T*log_T));} else {b_H2D=3.17e-10 * exp(-DMIN(5207./T,EXPmax));}
    b_H2D *= (xH0*2.527e-5*nH_cgs) * clumping_factor; // collisional H2-D dissociation, GA08-A1-37, using D abundance from Cooke, Pettini,& Steidel 2018
    double b_H2Dp = 1.e-9 * (DMAX(0.417 + 0.846*log_T - 0.137*log_T*log_T,  0.)) * (nhp*2.527e-5*nH_cgs) * clumping_factor; // collisional H2-D+ dissociation, GA08-A1-39, using D abundance from Cooke, Pettini,& Steidel 2018
    b_H2D*=1.e-10; b_H2Dp*=1.e-10; // see note above on D: include some non-zero here as a 'safety factor', but the overwhelming fraction is going to HD which we account for implicitly in cooling functions so dont explicitly solve here
    double b_H2ext = b_H2Hp + b_H2e + b_H2He + b_H2Hep + b_H2Dp; b_H2HI += b_H2D; b_H2ext*=1./2.; b_H2HI*=1./2.; b_H2H2*=1./2.; // collect dissociation terms where the secondary (e.g. e- does -not- scale with fmol as we define it here, and those where it does to different powers; 1/2 here is to account for nH2 = (1/2) * fH2 * nH because we will solve for fH2 as a mass fraction, becomes 1/4 in H2-H2 equation
    
    double Tdust = 30.; // need to assume something about dust temperature for reaction rates below for dust-phase formation
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2) || defined(SINGLE_STAR_SINK_DYNAMICS)
    Tdust = get_equilibrium_dust_temperature_estimate(i, shieldfac, T, pp, cell);
#endif
    double a_Z = 3.e-18*sqrt_T / ((1. +4.e-2*sqrt(T+Tdust) +2.e-3*T +8.e-6*T*T )*(1. +1.e4/exp(DMIN(EXPmax,600./Tdust)))) * f_dustgas_solar * nH0 * clumping_factor; // dust surface formation (assuming dust-to-metals ratio is 0.5*(Z/solar)*dust-to-gas-relative-to-solar in all regions where this is significant), from Glover & Jappsen 2007

    //double a_GP = (1.833e-18 * pow(T,0.88)) / (1. + x_p*1846.*(1.+T/20000.)/sqrt(T)) * xH0 * x_e*nH_cgs * clumping_factor; // gas-phase formation [Glover & Abel 2008, using fitting functions slightly more convenient and assuming H-->H2 much more rapid than other reactions, from Krumholz & McKee 2010; denominator factor accounts for p+H- -> H + H, instead of H2]; note the Nickerson version of this expression omits the ne,-3 term replacing it with ne from Krumholz+McKee which makes it incorrect by a factor of ~1000 in normalization
    double k1,k2,k5,k15,k16,k17,lnTeV=ln_T-9.35915,R51_n=3.62e-17/nH_cgs; // R51_n is contribution from photo-diss assuming ISRF-like since very low-E threshold (=0.755) photons, serves only as a 'floor' here
    if(T<=6000.) {k1=-17.845 + 0.762*log_T + 0.1523*log_T*log_T - 0.03274*log_T*log_T*log_T;} else {k1=-16.420 + 0.1998*log_T*log_T - 5.447e-3*log_T*log_T*log_T*log_T + 4.0415e-5*log_T*log_T*log_T*log_T*log_T*log_T;}
    k1=pow(10.,DMAX(k1,-50.));
    if(T<=300.) {k2=1.5e-9;} else {k2=4.0e-9 * pow(T,-0.17);}
    k5=5.7e-6/sqrt_T + 6.3e-8 - 9.2e-11*sqrt_T + 4.4e-13*T;
    k15=exp(DMAX(-EXPmax, -1.801849334e1 + 2.36085220e0*lnTeV -2.827443e-1*lnTeV*lnTeV +1.62331664e-2*lnTeV*lnTeV*lnTeV
                 -3.36501203e-2*lnTeV*lnTeV*lnTeV*lnTeV +1.17832978e-2*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV
                 -1.65619470e-3*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV +1.06827520e-4*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV
                 -2.63128581e-6*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV));
    if(T<1160.45) {k16=1.46629e-16 * pow(T,1.78186);} else {
        k16=exp(DMAX(-EXPmax, -2.0372609e1 + 1.13944933e0*lnTeV
                     -1.4210135e-1*lnTeV*lnTeV +8.4644554e-3*lnTeV*lnTeV*lnTeV
                     -1.4327641e-3*lnTeV*lnTeV*lnTeV*lnTeV +2.0122503e-4*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV
                     +8.6639632e-5*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV -2.5850097e-5*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV
                     +2.4555012e-6*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV -8.0683825e-8*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV*lnTeV));}
    if(T<=8000.) {k17=6.9e-9 * pow(T,-0.35);} else {k17=9.6e-7 * pow(T,-0.90);}
    double x_Hminus = k1 * xH0 * x_e / ((k2+k16)*xH0 + (k5+k17)*x_p + k15*x_e + R51_n); // assuming equilibrium H-, using full set of terms from Glover & Jappsen 2007 // use for H- opacity

    double a_GP = k2 * x_Hminus * nH0 * clumping_factor; // actual rate for 2-body gas-phase formation, given x_Hminus calculated above from local equilibrium
    
    double b_3B = (6.0e-32/sqrt(sqrt_T) + 2.0e-31/sqrt_T) * nH0 * nH0 * xH0 * clumping_factor_3; // 3-body collisional formation
    double G_LW = 3.3e-11 * urad_G0 * (1./2.); // photo-dissociation (+ionization); note we're assuming a spectral shape identical to the MW background mean, scaling by G0, 1/2 here is to account for nH2 = (1/2) * fH2 * nH because we will solve for fH2 as a mass fraction
    double xi_cr_H2 = (7.525e-16) * (1./2.); // CR dissociation (+ionization), 1/2 here is to account for nH2 = (1/2) * fH2 * nH because we will solve for fH2 as a mass fraction. Using value favored by Indriolo et al for dense GMCs.
//#if defined(COSMIC_RAY_FLUID) || defined(COSMIC_RAY_SUBGRID_LEBRON) || defined(RT_ISRF_BACKGROUND) // scale ionization+dissociation rates with local CR energy density
    xi_cr_H2 = Get_CosmicRayIonizationRate_cgs(i, pp, cell) * (1./2.); // scales following Cummings et al. 2016 to 1.6e-17 per eV/cm^3 [this function now defined for everything; differs slightly from default assumed above but thats just being consistent about the baseline normalization here]
//#endif
    // want to solve the implicit equation: f_f = f_0 + g[f_f]*dt, where g[f_f] = df_dt evaluated at f=f_f, so root-find: dt*g[f_f] + f_0-f_f = 0
    // can write this as a quadtratic: x_a*f^2 - x_b_0*f - xb_LW*f + x_c = 0, where xb_LW is a non-linear function of f accounting for the H2 self-shielding terms
    double dtime_f = 2. * dtime_cgs; // the rates above are dot[nH2]/nH0, and the variable solved for is the mass fraction f = 2*nH2/nH0, which changes twice as fast
    double G_LW_dt_unshielded = G_LW * dtime_f; // LW term without shielding, multiplied by timestep for dimensions needed below
    double x_a_00 = (b_3B + b_H2HI - b_H2H2) * dtime_f; // terms quadratic in f -- this term can in principle be positive or negative, usually positive
    double x_b_00 = (a_GP + a_Z + 2.*b_3B + b_H2HI + b_H2ext + xi_cr_H2) * dtime_f; // terms linear in f [note sign, pulling the -sign out here] -- positive-definite, not including '1' for f term
    double x_c_00 = (a_GP + a_Z + b_3B) * dtime_f; // terms independent of f -- positive-definite, not including f0 term

    // use the previous-timestep value of fH2 to guess the shielding term and then compute the resulting fH2
    fH2_tmp=fH2_initial; x_ss_1=1.+fH2_tmp*x01; x_ss_sqrt=sqrt(1.+fH2_tmp*x00); y_ss=(1.-w0)/(x_ss_1*x_ss_1) + w0/x_ss_sqrt*exp(-DMIN(EXPmax,x_exp_fac*x_ss_sqrt)); // calculate the shielding term
    double x_a=x_a_00,x_c=x_c_00,y_a=0,x_b=0,y_b=0,z_a=0, x_b_0 = x_b_00 + y_ss*G_LW_dt_unshielded;
    double dfH2_linear = fH2_tmp*fH2_tmp*x_a_00 - fH2_tmp*x_b_0 + x_c_00; // linear derivative term for dependence: ffinal = fH2_tmp + dfH2_linear to linear, explicit order
    int change_in_fH2_is_small = 0; // key to know what to do below
    if(fabs(dfH2_linear) < 0.01*fH2_tmp) {change_in_fH2_is_small=1;} // this should be a sufficient criterion below
    
    if(change_in_fH2_is_small==1) // change is sufficiently small, can linearly approximate, essentially with aleading-order expansion of the non-linear solution for small timesteps
    {
        double order_2_corr = 2.*fH2_tmp*x_a_00 - x_b_0;
        if(fabs(order_2_corr) < 1.) {fH2 = fH2_tmp + dfH2_linear * (1. + order_2_corr);} else {fH2 = fH2_tmp + dfH2_linear;}
    } else { // we do a nonlinear solve
        x_b_0=x_b_00 + 1.; x_c=x_c_00 + fH2_initial; // x_c and x_b re-incorporate their constant terms in this limit to make the math easier
        y_a=x_a/(x_c + MIN_REAL_NUMBER); // convenient to convert to dimensionless variable needed for checking definite-ness
        auto molecfrac_root_fn = [&](double x) { // want to find f_mol such that this is 0
            return molecfrac_rootfind_function(x, x00, x01, x_b_0, x_c, y_a, G_LW_dt_unshielded);
        };
        Q_initial = molecfrac_root_fn(fH2_initial);

        x_b=x_b_0+y_ss*G_LW_dt_unshielded; y_b=x_b/(x_c + MIN_REAL_NUMBER); // recalculate all terms that depend on the shielding
        z_a=4.*y_a/(y_b*y_b + MIN_REAL_NUMBER); if(z_a>1.) {fH2=1.;} else {if(fabs(z_a)<0.1) {fH2=(1.+0.25*z_a*(1.+0.5*z_a))/(y_b + MIN_REAL_NUMBER);} else {fH2=(2./(y_b + MIN_REAL_NUMBER))*(1.-sqrt(1.-z_a))/z_a;}} // calculate f assuming the shielding term is constant
        double fH2_mid = fH2;
        double Q_mid = molecfrac_root_fn(fH2_mid);

        // OK now let's let the initial and previous-shielding values by the candidate bracket, and if that fails then find another value to bracket the other end
        double root_x_a, root_x_b, root_f_a, root_f_b;
        root_x_a = fH2_mid; root_f_a = Q_mid;
        root_x_b = fH2_initial; root_f_b = Q_initial;
            //if not bracketing we must try other bounds
        if(root_f_b * root_f_a > 0){
            // lower bound
            x_b=x_b_0+G_LW_dt_unshielded; y_b=x_b/(x_c + MIN_REAL_NUMBER); if(z_a>1.) {fH2=1.;} else {if(fabs(z_a)<0.1) {fH2=(1.+0.25*z_a*(1.+0.5*z_a))/(y_b + MIN_REAL_NUMBER);} else {fH2=(2./(y_b + MIN_REAL_NUMBER))*(1.-sqrt(1.-z_a))/z_a;}} // recalculate all terms that depend on the shielding
            fH2_min = DMAX(0,DMIN(1,fH2)); // this serves as a lower-limit for fH2
            Q_min = molecfrac_root_fn(fH2_min);
            root_x_b = fH2_min;  root_f_b = Q_min;
            if(Q_min * Q_mid > 0){
            // upper bound
                fH2_tmp=1.; x_ss_1=1.+fH2_tmp*x01; x_ss_sqrt=sqrt(1.+fH2_tmp*x00); y_ss=(1.-w0)/(x_ss_1*x_ss_1) + w0/x_ss_sqrt*exp(-DMIN(EXPmax,x_exp_fac*x_ss_sqrt)); x_b=x_b_0+y_ss*G_LW_dt_unshielded; y_b=x_b/(x_c + MIN_REAL_NUMBER); // recalculate all terms that depend on the shielding
                z_a=4.*y_a/(y_b*y_b + MIN_REAL_NUMBER); if(z_a>1.) {fH2=1.;} else {if(fabs(z_a)<0.1) {fH2=(1.+0.25*z_a*(1.+0.5*z_a))/(y_b + MIN_REAL_NUMBER);} else {fH2=(2./(y_b + MIN_REAL_NUMBER))*(1.-sqrt(1.-z_a))/z_a;}} // calculate f assuming the shielding term is constant
                fH2_max = DMAX(0,DMIN(1,fH2)); // this serves as an upper-limit for fH2
                Q_max = molecfrac_root_fn(fH2_max);
                root_x_b = fH2_max;  root_f_b = Q_max;
                if(Q_max * Q_mid > 0){
                    if(Q_min*Q_max > 0){
                        root_x_a = 0; root_x_b = 1; root_f_a = molecfrac_root_fn(0); root_f_b = molecfrac_root_fn(1.);
                    } else {
                        root_x_a = fH2_min; root_x_b = fH2_max; root_f_a = Q_min; root_f_b = Q_max;
                    }
                }
            }
        }

        if(!isfinite(root_x_a) || !isfinite(root_x_b) || !isfinite(root_f_a) || !isfinite(root_f_b)) {
            PRINT_WARNING("ERROR: Non-finite endpoints in H_2 molecular fraction solver for particle %lld (x_a=%g x_b=%g f_a=%g f_b=%g)\n",
                          (long long)(long long)i, root_x_a, root_x_b, root_f_a, root_f_b);
            endrun(234528);
            return;
        }
        if(root_f_a * root_f_b < 0){
            // specify desired relative error in fH2 and call the rootfinder
            BrentRootfindResult rfr = brent_rootfind<true>(molecfrac_root_fn, root_x_a, root_x_b, root_f_a, root_f_b, 1e-3, 0., MAXITER);
            if(gizmo_gpu_device_has_error()) { return; }
            fH2 = rfr.x;
            if(rfr.iter > MAXITER) { PRINT_WARNING("WARNING: Particle %lld did not converge to desired H_2 abundance tolerance\n",(long long)(long long)i); }
        } else { // must be at 0 or 1 within machine precision of solution but not bracketing - choose the closer bracketing value of 0 or 1
            if(fabs(root_f_a) < fabs(root_f_b)){fH2 = root_x_a;} else {fH2 = root_x_b;}
        }
    } // end nonlinear solve part

    if(!isfinite(fH2)) {fH2=0;} else {if(fH2>1) {fH2=1;} else if(fH2<0) {fH2=0;}} // check vs nans, valid values
    cell[i].MolecularMassFraction_perNeutralH = fH2; // record variable -- this will be used for the next update, meanwhile the total fraction will be used in various routines through the code
    cell[i].MolecularMassFraction = xH0 * cell[i].MolecularMassFraction_perNeutralH; // record variable -- this is largely what is needed below
#else
    (void)i; (void)pp; (void)cell; (void)final_state_opt;
#endif
}

KOKKOS_FUNCTION
void update_explicit_molecular_fraction(int i, double dtime_cgs, struct particle_data *pp, struct gas_cell_data *cell)
{
    update_explicit_molecular_fraction_impl(i, dtime_cgs, pp, cell, nullptr);
}

KOKKOS_FUNCTION double molecfrac_rootfind_function(double fH2, double x00, double x01, double x_b_0, double x_c, double y_a, double G_LW_dt_unshielded){
    const double x_exp_fac=0.00085, w0 = 0.035, EXPmax=90.;
    double x_ss_1=1.+fH2*x01,
	x_ss_sqrt=sqrt(1.+fH2*x00),
	y_ss=(1.-w0)/(x_ss_1*x_ss_1) + w0/x_ss_sqrt*exp(-DMIN(EXPmax,x_exp_fac*x_ss_sqrt)), 
	x_b=x_b_0+y_ss*G_LW_dt_unshielded, 
	y_b=x_b/(x_c + MIN_REAL_NUMBER); // calculate all the terms we need to solve for the zeros of this function
    return 1 + y_a*fH2*fH2 - y_b*fH2; // value of the function we are trying to zero, with the updated value of fH2
}



/* get_equilibrium_dust_temperature_estimate body moved to radiation/rt_functions.h
 * as KOKKOS_INLINE_FUNCTION (single source of truth, device-callable from
 * eos_functions.h's return_dust_to_metals_ratio_vs_solar). The non-inline host
 * external symbol is now emitted by radiation/rt_utilities.cc via its existing
 * #undef KOKKOS_INLINE_FUNCTION re-include of rt_functions.h. */



/* Calculates the coefficient for gas-dust collisional heat transfer, such that LambdaDust = gas_dust_heating_coeff * (T-Tdust) in erg cm^3 s^-1. */
KOKKOS_FUNCTION double gas_dust_heating_coeff(int i, double T, double Tdust, struct particle_data *pp, struct gas_cell_data *cell)
{
    double sputter = 1.0;
    const double base_T_Z = gas_dust_heating_coeff_T_Z(i, T, pp, &sputter);
    double fdust = return_dust_to_metals_ratio_vs_solar(i, Tdust, pp, cell); // accounting for dust destruction; we avoid calling the function for this because it can create a circular dependency
#if !defined(GALSF_ISMDUSTCHEM_MODEL)
    if(T > 3.e5) {fdust *= sputter;} /* grains are sputtered in hot gas: without an explicit dust model, cut the coupling off above ~3e5 K. Here, not only in the gas cooling term, so the dust-temperature solves see the same coupling */
#endif
    return base_T_Z * fdust;  // Meijerink & Spaans 2005; Hollenbach & McKee 1979,1989. Assumes 10 Angstrom minimum grain size.
}

/* Computes the normalized FUV flux in Habing units G0 

Mode 0: Account only for dust-shielded FUV flux
Mode 1: Use for the C photoionization rate: apply cross- and self-shielding factor from Tielens & Hollenbach 1985
*/
KOKKOS_FUNCTION MyFloat get_FUV_G0(int target, MyFloat shieldfac, int mode, struct particle_data *pp, struct gas_cell_data *cell)
{
    if(target < 0) {return 1;} /* for non-gas elements assume the standard Habing value unless otherwise specified by special module behavior */
    MyFloat G0 = 0.;
#if defined(GALSF_FB_FIRE_RT_LONGRANGE) && !defined(CHIMES)
    G0 += cell[target].Rad_Flux_UV;
    const struct cooling_tables_t &ct = cooling_tables_active();
    if(ct.gJH0 > 0 && shieldfac > 0) {G0 += sqrt(shieldfac) * (ct.gJH0 / 2.29e-10);} // uvb contribution //
#endif
#if (defined(RT_ISRF_BACKGROUND) && (!defined(RADTRANSFER) || defined(RT_USE_GRAVTREE))) || defined(SIMPLE_STEADYSTATE_CHEMISTRY)
    double column = evaluate_NH_from_GradRho(pp[target].GradRho, pp[target].KernelRadius, cell[target].Density, pp[target].NumNgb, 1, target, pp) * UNIT_SURFDEN_IN_CGS; // converts to cgs
#endif
#ifdef RT_PHOTOELECTRIC
    G0 += cell[target].Rad_E_gamma[RT_FREQ_BIN_PHOTOELECTRIC] * (cell[target].Density * All.cf_a3inv / cell[target].Mass) * UNIT_EGY_DENSITY_IN_HABING; // convert to Habing field //
#endif
#if defined(RT_ISRF_BACKGROUND) && (!defined(RADTRANSFER) || defined(RT_USE_GRAVTREE))                                                                        // latter flag decides whether we do treecol/sobolev here to get the background intensity // add a constant assumed FUV background, for isolated ISM simulations that don't get FUV from local sources self-consistently    
    G0 += All.InterstellarRadiationFieldStrength * 1.7 * exp(-DMAX(pp[target].Metallicity[0] / All.SolarAbundances[0], 1e-4) * column * 500.);                 // RT_ISRF_BACKGROUND rescales the overal ISRF, factor of 1.7 gives Draine 1978 field in Habing units, extinction factor assumes the same FUV band-integrated dust opacity as RT module
#endif
#ifdef SIMPLE_STEADYSTATE_CHEMISTRY
    if(mode == 1){ // Gong 2017 Eq. 9
        MyFloat tau_C = DMIN(column * pp[target].Metallicity[2] / (12 * PROTONMASS_CGS) * 1.6e-17, 100.);
        MyFloat r_H2 = DMIN(2.8e-22 * cell[target].MolecularMassFraction * column * HYDROGEN_MASSFRAC / (2 * PROTONMASS_CGS), 100.);
        G0 *= exp(-tau_C) * exp(-r_H2) / (1 + r_H2);
    }
#endif
    G0 = DMAX(MIN_REAL_NUMBER, DMIN(G0,1e8));
    return G0;
}

/* this function estimates the free electron fraction from heavy ions, assuming a simple mix of cold molecular gas, Mg, and dust, with the ions from singly-ionized Mg, to prevent artificially low free electron fractions */
KOKKOS_FUNCTION double return_electron_fraction_from_heavy_ions_cached(int target, double temperature, double density_cgs, double n_elec_HHe, struct particle_data *pp, struct gas_cell_data *cell, double zeta_cr_opt)
{
    if(All.ComovingIntegrationOn) {double rhofac=density_cgs/(1000.*COSMIC_BARYON_DENSITY_CGS); if(rhofac<0.2) {return 0;}} // ignore these reactions in the IGM
    double zeta_cr=1.0e-17, f_dustgas=0.01, n_ion_max=4.1533e-5, XH=HYDROGEN_MASSFRAC; // cosmic ray ionization rate (fixed as constant for non-CR runs) and dust-to-gas ratio
    if(target >= 0) {zeta_cr = (zeta_cr_opt >= 0.0) ? zeta_cr_opt : Get_CosmicRayIonizationRate_cgs(target, pp, cell);} // convert to ionization rate, using models as in Cummings et al. 2016
#ifdef METALS
    if(target>=0) {f_dustgas=0.5*pp[target].Metallicity[0]*return_dust_to_metals_ratio_vs_solar(target,0, pp, cell) + 1.e-15;} // constant dust-to-metals ratio [floor purely numerical here, needed to avoid a spurious divergence below]
#ifdef COOL_METAL_LINES_BY_SPECIES
    if(target>=0) {n_ion_max = (All.SolarAbundances[6]/24.3)/XH;} // limit, to avoid over-ionization at low metallicities
#endif
#endif
    /* Regime I: highly/photo-ionized, any contributions here would be negligible -- no need to continue */
    if(n_elec_HHe > 0.01) {return n_ion_max;} // contribute something negligible, doesn't matter here //
    constexpr double a_grain_micron = 0.1, mu_eff = 2.38;
    constexpr double m_neutrals = mu_eff * PROTONMASS_CGS;
    constexpr double m_grain = 4.189e-12 * 2.4 * a_grain_micron * a_grain_micron * a_grain_micron;
    const double ngrain_ngas = (m_neutrals / m_grain) * f_dustgas; // effective size of grains that matter at these densities, and ions [here Mg] that dominate
    constexpr double k_ei = 9.77e-8;
    /* Exact 17-digit IEEE-754 constants for m_ion = 24.305 * PROTONMASS_CGS (1.6726e-24), ELECTRONMASS_CGS (9.10953e-28):
     * y0 = sqrt(m_ion/m_e), y = exp(1)*y0, ln1y = log(1+y), psi_0 = 1 - ln1y + ln1y/(1+ln1y)*log(ln1y*(1+1/y)),
     * exp_psi_0 = exp(psi_0), psi_xmin = 0.5*(1 - sqrt(1 + 4*y0*0.02)). */
    constexpr double y0        = 211.24958950794081;
    constexpr double psi_0     = -3.7554988790989432;
    constexpr double exp_psi_0 = 0.023388779524968321;
    constexpr double psi_xmin  = -1.6154176396538853;
    const double k_eg_00 = 0.0195 * a_grain_micron * a_grain_micron * sqrt(temperature);
    const double k_eg_0  = k_eg_00 * exp_psi_0;
    const double n_crit = k_ei * zeta_cr / (k_eg_0 * ngrain_ngas * k_eg_0 * ngrain_ngas), n_eff = density_cgs / m_neutrals;

    /* Regime II: CR-ionized with high enough ionization fraction that gas-phase recombinations dominate */
    if(n_eff < 0.01*n_crit) {return DMIN(n_ion_max , sqrt(zeta_cr / (k_ei * n_eff)) / (XH*mu_eff) );}
    if(n_eff < 100.*n_crit) {return DMIN(n_ion_max , 0.5 * (sqrt(4.*n_crit/n_eff + 1.) - 1.) * (k_eg_0*ngrain_ngas)/(k_ei*XH*mu_eff));}
    
    /* Regime III: recombination dominated by dust, but dust has a 'normal' efficiency of absorbing grains, and most of the charge is still free+ion */
    const double psi_fac = 16.71 / (a_grain_micron * temperature);
    const double alpha = zeta_cr * psi_fac / (k_eg_00 * ngrain_ngas * ngrain_ngas * n_eff);
    constexpr double alpha_min = 0.02, alpha_max = 10.;
    if(alpha > alpha_max) {return DMIN(n_ion_max , zeta_cr / (k_eg_0*ngrain_ngas * XH*mu_eff*n_eff ) );}
    
    /* Regime IV: recombination dominated by dust and grains dominate the charge, strongly suppressing the free charges */
    if(alpha < 1.e-4) {return DMIN(n_ion_max , zeta_cr / (k_eg_00*ngrain_ngas * XH*mu_eff*n_eff) );}
    if(alpha < alpha_min) {double psi=0.5*(1.-sqrt(1.+4.*y0*alpha)); return DMIN(n_ion_max , zeta_cr / (k_eg_00*exp(psi)*ngrain_ngas * XH*mu_eff*n_eff) );}
    const double psi = psi_0 + (psi_xmin - psi_0) * 2. / (1. + alpha / alpha_min);
    return DMIN(n_ion_max , zeta_cr / (k_eg_00*exp(psi)*ngrain_ngas * XH*mu_eff*n_eff));
}

KOKKOS_FUNCTION double return_electron_fraction_from_heavy_ions(int target, double temperature, double density_cgs, double n_elec_HHe, struct particle_data *pp, struct gas_cell_data *cell)
{
    return return_electron_fraction_from_heavy_ions_cached(target, temperature, density_cgs, n_elec_HHe, pp, cell, -1.0);
}




/* this function evaluates Compton heating+cooling rates and synchrotron cooling for thermal gas populations, accounting for the
    explicitly-evolved radiation field if it is evolved (otherwise assuming a standard background), and B-fields if they
    are evolved, as well as the proper relativistic or non-relativistic effects and two-temperature plasma effects. */
KOKKOS_FUNCTION double evaluate_Compton_heating_cooling_rate(int target, double T, double nHcgs, double n_elec, double shielding_factor_for_exgalbg, struct gas_cell_data *cell)
{
    double Lambda = 0;
    double compton_prefac_eV = 2.16e-35 / nHcgs; // multiply field in eV/cm^3 by this and temperature difference to obtain rate

    double e_CMB_eV=0.262*All.cf_a3inv/All.cf_atime, T_cmb = 2.73/All.cf_atime; // CMB [energy in eV/cm^3, T in K]
    Lambda += compton_prefac_eV * n_elec * e_CMB_eV * (T-T_cmb);

    double uvb_atime_fac;
    KOKKOS_IF_ON_HOST((
        thread_local double last_uvb_a = -1.0, last_uvb_fac = 0.0;
        if(All.cf_atime != last_uvb_a) {
            last_uvb_a = All.cf_atime;
            last_uvb_fac = 7.8e-3 * pow(last_uvb_a, 3.9) / (1. + pow(DMAX(-1. + 1./last_uvb_a, 0.001) / 1.7, 4.4));
        }
        uvb_atime_fac = last_uvb_fac;
    ))
    KOKKOS_IF_ON_DEVICE((
#if !defined(CHIMES)
        if(All.cf_atime == CoolTables.uvb_atime_cached) {
            uvb_atime_fac = CoolTables.uvb_atime_fac;
        } else
#endif
        {
            uvb_atime_fac = 7.8e-3 * pow(All.cf_atime,3.9)/(1.+pow(DMAX(-1.+1./All.cf_atime,0.001)/1.7,4.4));
        }
    ))
    double e_UVB_eV = shielding_factor_for_exgalbg * uvb_atime_fac; // this comes from the cosmic optical+UV backgrounds. small correction, so treat simply, and ignore when self-shielded.
    Lambda += compton_prefac_eV * n_elec * e_UVB_eV * (T-2.e4); // assume very crude approx Compton temp ~2e4 for UVB
    
#if defined(RADTRANSFER) || defined(RT_USE_GRAVTREE_SAVE_RAD_ENERGY) // use actual explicitly-evolved radiation field, if possible
    if(target >= 0)
    {
        int k; double E_tot_to_evol_eVcgs = (cell[target].Density*All.cf_a3inv/cell[target].Mass) * UNIT_PRESSURE_IN_EV;
        for(k=0;k<N_RT_FREQ_BINS;k++)
        {
            double e_tmp = cell[target].Rad_E_gamma_Pred[k] * E_tot_to_evol_eVcgs, Teff = 0;
            
#if defined(GALSF_FB_FIRE_RT_LONGRANGE) /* three-band (UV, OPTICAL, IR) approximate spectra for stars as used in the FIRE (Hopkins et al.) models */
            if(k==RT_FREQ_BIN_FIRE_IR) {Teff=30.;}
            if(k==RT_FREQ_BIN_FIRE_OPT) {Teff=4000.;}
            if(k==RT_FREQ_BIN_FIRE_UV) {Teff=15000.;}
#endif
#if defined(RT_INFRARED) /* special mid-through-far infrared band, which includes IR radiation temperature evolution */
            if(k==RT_FREQ_BIN_INFRARED) {Teff=cell[target].Radiation_Temperature;}
#endif
#if defined(RT_OPTICAL_NIR) /* Optical-NIR approximate spectra for stars as used in the FIRE (Hopkins et al.) models; from 0.41-3.4 eV */
            if(k==RT_FREQ_BIN_OPTICAL_NIR) {Teff=2800.;}
#endif
#if defined(RT_NUV) /* Near-UV approximate spectra (UV/optical spectra, sub-photo-electric, but high-opacity) for stars as used in the FIRE (Hopkins et al.) models; from 3.4-8 eV */
            if(k==RT_FREQ_BIN_NUV) {Teff=12000.;}
#endif
#if defined(RT_PHOTOELECTRIC) /* photo-electric bands (8-13.6 eV, specifically): below is from integrating the spectra from STARBURST99 with the Geneva40 solar-metallicity + lower tracks */
            if(k==RT_FREQ_BIN_PHOTOELECTRIC) {Teff=24400.;}
#endif
#if defined(RT_LYMAN_WERNER) /* lyman-werner bands (11.2-13.6 eV, specifically): below is from integrating the spectra from STARBURST99 with the Geneva40 solar-metallicity + lower tracks */
            if(k==RT_FREQ_BIN_LYMAN_WERNER) {Teff=28800.;}
#endif
#if defined(RT_CHEM_PHOTOION) /* Hydrogen and Helium ionizing bands: H0 here */
            if(k==RT_FREQ_BIN_H0) {Teff=2340.*All.rt_nu_eff_eV[k];}
#endif
#if defined(RT_PHOTOION_MULTIFREQUENCY) /* Hydrogen and Helium ionizing bands: He bands */
            if(k==RT_FREQ_BIN_He0 || k==RT_FREQ_BIN_He1 || k==RT_FREQ_BIN_He2) {Teff=2340.*All.rt_nu_eff_eV[k];}
#endif
#if defined(RT_SOFT_XRAY) /* soft and hard X-rays for e.g. compton heating by X-ray binaries */
            if(k==RT_FREQ_BIN_SOFT_XRAY) {Teff=3.6e6;}
#endif
#if defined(RT_HARD_XRAY) /* soft and hard X-rays for e.g. compton heating by X-ray binaries */
            if(k==RT_FREQ_BIN_HARD_XRAY) {Teff=1.7e7;}
#endif
            if(Teff < 3.e4) {e_tmp *= n_elec;} // low-energy radiation acts inefficiently on neutrals here
            Lambda += compton_prefac_eV * e_tmp * (T - Teff); // add to compton heating/cooling terms
        }
    }
#else // no explicit RHD terms evolved, so assume a MW-like ISRF instead
    double e_IR_eV=0.31, T_IR=DMAX(30.,T_cmb); // Milky way ISRF from Draine (2011), assume peak of dust emission at ~100 microns
    double e_OUV_eV=0.66, T_OUV=5800.; // Milky way ISRF from Draine (2011), assume peak of stellar emission at ~0.6 microns [can still have hot dust, this effect is pretty weak]
    Lambda += compton_prefac_eV * n_elec * (e_IR_eV*(T-T_IR) + e_OUV_eV*(T-T_OUV));
#endif

#ifdef SINK_COMPTON_HEATING /* custom band to represent (non)relativistic X-ray compton cooling from an AGN source without full RHD */
    if(target >= 0)
    {
        double e_agn = (cell[target].Rad_Flux_AGN * UNIT_FLUX_IN_CGS) / (C_LIGHT_CGS * ELECTRONVOLT_IN_ERGS), T_agn=2.e7; /* approximate from Sazonov et al. */
        Lambda += compton_prefac_eV * e_agn * (T-T_agn); // since the heating here is primarily hard X-rays, and the cooling only relevant for very high temps, do not have an n_elec here
    }
#endif

#ifdef MAGNETIC /* include sychrotron losses as well as long as we're here, since these scale more or less identically just using the magnetic instead of radiation energy */
    if(target >= 0)
    {
        double b_muG = cell[target].Bfield_microGauss(), U_mag_ev=0.0248342*b_muG*b_muG, T_rad_background_at_emission = get_background_radiation_temperature_for_emission_corrections(target, cell);
        Lambda += compton_prefac_eV * U_mag_ev * (T-T_rad_background_at_emission); // synchrotron losses proportional to temperature (non-relativistic here), as inverse compton, just here without needing to worry about "T-T_eff", as if T_eff->0
    }
#endif

    double T_eff_for_relativistic_corr = T; /* used below, but can be corrected */
    if(Lambda > 0) /* per CAFG's calculations, we should note that at very high temperatures, the rate-limiting step may be the Coulomb collisions moving energy from protons to e-; which if slow will prevent efficient e- cooling */
    {
        //double Lambda_limiter_var = 1.483e34 * Lambda*Lambda*T; /* = (Lambda/2.6e-22)^2 * (T/1e9): if this >> 1, follow CAFG and cap at cooling rate assuming equilibrium e- temp from Coulomb exchange balancing compton */
        double Lambda_limiter_var = 2.38e33 * Lambda*Lambda*T; /* = (slightly revised with coefficients recalculated to be more general) */
        if(Lambda_limiter_var > 1 && T < 1.e12) { /* at higher temps, protons start to become relativistic */
            Lambda_limiter_var = 1./pow(Lambda_limiter_var, 1./5.); if(T*Lambda_limiter_var > 1.5e9) {Lambda_limiter_var = 1./pow(Lambda_limiter_var, 1./7.);} /* correction factor is different for the relativistic case */
            if(Lambda_limiter_var < 0.01) {Lambda_limiter_var = 0.01;} /* formulae above not valid for too large a ratio here, because then need to include additional proton terms */
            Lambda*=Lambda_limiter_var; T_eff_for_relativistic_corr*=Lambda_limiter_var;}
    }
    if(T_eff_for_relativistic_corr > 3.e7) {double tau=T_eff_for_relativistic_corr/1.5e9; Lambda*=tau; if(tau < 20.) {Lambda/=1.-exp(-tau);}} /* relativistic correction term, becomes important at >1e9 K, enhancing rate */
    
    return Lambda;
}


/* this function defines an effective background radiation temperature for purposes of computing the emission corrections above */
KOKKOS_FUNCTION double get_background_radiation_temperature_for_emission_corrections(int target, struct gas_cell_data *cell)
{
    double T_cmb = 2.73/All.cf_atime;
#ifdef RT_ISRF_BACKGROUND
    if(!All.ComovingIntegrationOn) {T_cmb *= 1.+All.RadiationBackgroundRedshift;}
#endif
#if defined(RT_INFRARED)
    if(target >= 0)
    {
        double e_tot_to_evol_eVcgs = (cell[target].Density*All.cf_a3inv/cell[target].Mass) * UNIT_PRESSURE_IN_EV;
        double e_tmp_IR = cell[target].Rad_E_gamma_Pred[RT_FREQ_BIN_INFRARED] * e_tot_to_evol_eVcgs, T_tmp_IR = cell[target].Radiation_Temperature;
        /* bath for the line-emission correction: the temperature of a blackbody with the energy density of the band plus the CMB
           (a_rad = 4.7222e-3 eV/cm^3/K^4). A diluted field (colour temperature well above this) is a cold bath, and a thermalized one
           gives back its colour temperature, which caps it */
        double a_rad = 4.7222e-3, e_bath = e_tmp_IR;
#ifndef RT_ISRF_BACKGROUND
        e_bath += a_rad * T_cmb*T_cmb*T_cmb*T_cmb; // with the background field the band already holds the CMB
#endif
        double T_u = pow(e_bath / a_rad, 0.25);
        return DMAX(T_cmb, DMIN(T_tmp_IR, T_u));
    }
#endif
    return T_cmb; // default to assume total radiation temperature is cmb-dominated
}



/* ThermalProperties, return_local_gammamultiplier, return_uvb_shieldfac:
   definitions moved to cooling_functions.h for cross-TU GPU callability. */


#ifdef CHIMES
/* This routine updates the ChimesGasVars structure for particle target. */
void chimes_update_gas_vars(int target, struct particle_data *pp, struct gas_cell_data *cell)
{
  double dt = get_particle_timestep_in_physical(target, pp);
  double u_old_cgs = DMAX(All.MinEgySpec, cell[target].InternalEnergy) * UNIT_SPECEGY_IN_CGS;
  double rho_cgs = cell[target].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS;

#ifdef COOL_METAL_LINES_BY_SPECIES
  double H_mass_fraction = 1.0 - (pp[target].Metallicity[0] + pp[target].Metallicity[1]);
#else
  double H_mass_fraction = HYDROGEN_MASSFRAC;
#endif

  ChimesGasVars[target].temperature = (ChimesFloat) chimes_convert_u_to_temp(u_old_cgs, rho_cgs, target, pp, cell);
  ChimesGasVars[target].nH_tot = (ChimesFloat) (H_mass_fraction * rho_cgs / PROTONMASS_CGS);
  ChimesGasVars[target].ThermEvolOn = All.ChimesThermEvolOn;

  // If there is an EoS, need to set TempFloor to that instead.
  ChimesGasVars[target].TempFloor = (ChimesFloat) DMAX(All.MinGasTemp, 10.1);
#if (GALSF_FB_FIRE_STELLAREVOLUTION <= 2) && defined(GALSF_FB_FIRE_RT_HIIHEATING)
    if (cell[target].DelayTimeHII > 0) {ChimesGasVars[target].TempFloor = (ChimesFloat) DMAX(HIIRegion_Temp, 10.1);}
        else {ChimesGasVars[target].TempFloor = (ChimesFloat) DMAX(All.MinGasTemp, 10.1);}
#endif

  // Flag to control how the temperature
  // floor is implemented in CHIMES.
  ChimesGasVars[target].temp_floor_mode = 1;

  // Extragalactic UV background
  ChimesGasVars[target].isotropic_photon_density[0] = chimes_table_spectra.isotropic_photon_density[0];
  ChimesGasVars[target].isotropic_photon_density[0] *= chimes_rad_field_norm_factor;

  ChimesGasVars[target].G0_parameter[0] = chimes_table_spectra.G0_parameter[0];
  ChimesGasVars[target].H2_dissocJ[0] =  chimes_table_spectra.H2_dissocJ[0];

#ifdef CHIMES_STELLAR_FLUXES
  int kc;
  for (kc = 0; kc < CHIMES_LOCAL_UV_NBINS; kc++)
    {
      ChimesGasVars[target].isotropic_photon_density[kc + 1] = (ChimesFloat) (cell[target].Chimes_fluxPhotIon[kc] / C_LIGHT_CGS);

#ifdef CHIMES_HII_REGIONS
    if(cell[target].DelayTimeHII > 0) {
        ChimesGasVars[target].isotropic_photon_density[kc + 1] += (ChimesFloat) (cell[target].Chimes_fluxPhotIon_HII[kc] / C_LIGHT_CGS);
        ChimesGasVars[target].G0_parameter[kc + 1] = (ChimesFloat) ((cell[target].Chimes_G0[kc] + cell[target].Chimes_G0_HII[kc]) / DMAX((cell[target].Chimes_fluxPhotIon[kc] + cell[target].Chimes_fluxPhotIon_HII[kc]), 1.0e-300));
	} else {ChimesGasVars[target].G0_parameter[kc + 1] = (ChimesFloat) (cell[target].Chimes_G0[kc] / DMAX(cell[target].Chimes_fluxPhotIon[kc], 1.0e-300));}
    ChimesGasVars[target].H2_dissocJ[kc + 1] = (ChimesFloat) (ChimesGasVars[target].G0_parameter[kc + 1] * (chimes_table_spectra.H2_dissocJ[kc + 1] / chimes_table_spectra.G0_parameter[kc + 1]));
#else
      ChimesGasVars[target].G0_parameter[kc + 1] = (ChimesFloat) (cell[target].Chimes_G0[kc] / DMAX(cell[target].Chimes_fluxPhotIon[kc], 1.0e-300));
      ChimesGasVars[target].H2_dissocJ[kc + 1] = (ChimesFloat) (ChimesGasVars[target].G0_parameter[kc + 1] * (chimes_table_spectra.H2_dissocJ[kc + 1] / chimes_table_spectra.G0_parameter[kc + 1]));
#endif
    }
#endif

  ChimesGasVars[target].cr_rate = (ChimesFloat) cr_rate;  // For now, assume a constant cr_rate.
  ChimesGasVars[target].hydro_timestep = (ChimesFloat) (dt * UNIT_TIME_IN_CGS);

  ChimesGasVars[target].ForceEqOn = ChimesEqmMode;
  ChimesGasVars[target].divVel = (ChimesFloat) pp[target].Particle_DivVel / UNIT_TIME_IN_CGS;
  if (All.ComovingIntegrationOn)
    {
      ChimesGasVars[target].divVel *= (ChimesFloat) All.cf_a2inv;
      ChimesGasVars[target].divVel += (ChimesFloat) (3 * All.cf_hubble_a / UNIT_TIME_IN_CGS);  /* Term due to Hubble expansion */
    }
  ChimesGasVars[target].divVel = (ChimesFloat) fabs(ChimesGasVars[target].divVel);

#ifndef COOLING_OPERATOR_SPLIT
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
  ChimesGasVars[target].constant_heating_rate = 0.0;
  if(cell[target].CoolingIsOperatorSplitThisTimestep==0) {
      ChimesGasVars[target].constant_heating_rate = (ChimesFloat) (chimes_heating_rate_conversion(rho_cgs) * cell[target].DtInternalEnergy);
  }
#else
  if(cell[target].CoolingIsOperatorSplitThisTimestep==0) {ChimesGasVars[target].constant_heating_rate = ChimesGasVars[target].nH_tot * ((ChimesFloat) cell[target].DtInternalEnergy);}
#endif
#else
  ChimesGasVars[target].constant_heating_rate = 0.0;
#endif

#ifdef CHIMES_SOBOLEV_SHIELDING
  double surface_density;
  surface_density = evaluate_NH_from_GradRho(pp[target].GradRho,pp[target].KernelRadius,cell[target].Density,pp[target].NumNgb,1,target,pp) * UNIT_SURFDEN_IN_CGS; // converts to cgs
  ChimesGasVars[target].cell_size = (ChimesFloat) (shielding_length_factor * surface_density / rho_cgs);
#else
  ChimesGasVars[target].cell_size = 1.0;
#endif

  ChimesGasVars[target].doppler_broad = 7.1;  // km/s. For now, just set this constant. Thermal broadening is also added within CHIMES.

  ChimesGasVars[target].InitIonState = ChimesInitIonState;

#ifdef CHIMES_HII_REGIONS
  if (cell[target].DelayTimeHII > 0.0) {ChimesGasVars[target].cell_size = 1.0;} // switch of shielding in HII regions
#endif

#ifdef CHIMES_TURB_DIFF_IONS
  chimes_update_turbulent_abundances(target, 0, pp, cell);
#endif

#if defined(COOL_METAL_LINES_BY_SPECIES) && !defined(GALSF_FB_NOENRICHMENT)
  chimes_update_element_abundances(target, pp, cell);
#endif

  return;
}

#ifdef COOL_METAL_LINES_BY_SPECIES
/* This routine re-computes the element abundances from
 * the metallicity array and updates the individual ion
 * abundances accordingly. */
void chimes_update_element_abundances(int i, struct particle_data *pp, struct gas_cell_data *cell)
{
  double H_mass_fraction = 1.0 - (pp[i].Metallicity[0] + pp[i].Metallicity[1]);

  /* Update the element abundances in ChimesGasVars. */
  ChimesGasVars[i].element_abundances[0] = (ChimesFloat) (pp[i].Metallicity[1] / (4.0 * H_mass_fraction));   // He
  ChimesGasVars[i].element_abundances[1] = (ChimesFloat) (pp[i].Metallicity[2] / (12.0 * H_mass_fraction));  // C
  ChimesGasVars[i].element_abundances[2] = (ChimesFloat) (pp[i].Metallicity[3] / (14.0 * H_mass_fraction));  // N
  ChimesGasVars[i].element_abundances[3] = (ChimesFloat) (pp[i].Metallicity[4] / (16.0 * H_mass_fraction));  // O
  ChimesGasVars[i].element_abundances[4] = (ChimesFloat) (pp[i].Metallicity[5] / (20.0 * H_mass_fraction));  // Ne
  ChimesGasVars[i].element_abundances[5] = (ChimesFloat) (pp[i].Metallicity[6] / (24.0 * H_mass_fraction));  // Mg
  ChimesGasVars[i].element_abundances[6] = (ChimesFloat) (pp[i].Metallicity[7] / (28.0 * H_mass_fraction));  // Si
  ChimesGasVars[i].element_abundances[7] = (ChimesFloat) (pp[i].Metallicity[8] / (32.0 * H_mass_fraction));  // S
  ChimesGasVars[i].element_abundances[8] = (ChimesFloat) (pp[i].Metallicity[9] / (40.0 * H_mass_fraction));  // Ca
  ChimesGasVars[i].element_abundances[9] = (ChimesFloat) (pp[i].Metallicity[10] / (56.0 * H_mass_fraction)); // Fe

  ChimesGasVars[i].metallicity = (ChimesFloat) (pp[i].Metallicity[0] / 0.0129);  // In Zsol. CHIMES uses Zsol = 0.0129.
  ChimesGasVars[i].dust_ratio = ChimesGasVars[i].metallicity;

#ifdef CHIMES_METAL_DEPLETION
#ifdef _OPENMP
  int ThisThread = omp_get_thread_num();
#else
  int ThisThread = 0;
#endif
  chimes_compute_depletions(ChimesGasVars[i].nH_tot, ChimesGasVars[i].temperature, ThisThread);

  ChimesGasVars[i].element_abundances[1] *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDepletionFactors[0]; // C
  ChimesGasVars[i].element_abundances[2] *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDepletionFactors[1]; // N
  ChimesGasVars[i].element_abundances[3] *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDepletionFactors[2]; // O
  ChimesGasVars[i].element_abundances[5] *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDepletionFactors[3]; // Mg
  ChimesGasVars[i].element_abundances[6] *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDepletionFactors[4]; // Si
  ChimesGasVars[i].element_abundances[7] *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDepletionFactors[5]; // S
  ChimesGasVars[i].element_abundances[9] *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDepletionFactors[6]; // Fe

  ChimesGasVars[i].dust_ratio *= (ChimesFloat) ChimesDepletionData[ThisThread].ChimesDustRatio;
#endif // CHIMES_METAL_DEPLETION

  /* The element abundances may have changed, so use the check_constraint_equations()
   * routine to update the abundance arrays accordingly. If metals have been injected
   * into a particle, it is distributed across all of the metal's atomic/ionic/molecular
   * species, preserving the ion and molecule fractions of that element. */

  check_constraint_equations(&(ChimesGasVars[i]), &ChimesGlobalVars);
}
#endif // COOL_METAL_LINES_BY_SPECIES

#ifdef CHIMES_TURB_DIFF_IONS
/* mode == 0: re-compute the CHIMES abundance array from the ChimesNIons and ChimesHtot
 *            arrays that are used to track turbulent diffusion of ions and molecules.
 * mode == 1: update the ChimeSNIons array from the current CHIMES abundance array.
 */
void chimes_update_turbulent_abundances(int i, int mode, struct particle_data *pp, struct gas_cell_data *cell)
{
  int k_species;
  double NHtot = (1.0 - (pp[i].Metallicity[0] + pp[i].Metallicity[1])) * (cell[i].Mass * UNIT_MASS_IN_CGS) / PROTONMASS_CGS;

  if (mode == 0)
    {
      for (k_species = 0; k_species < ChimesGlobalVars.totalNumberOfSpecies; k_species++)
	ChimesGasVars[i].abundances[k_species] = (ChimesFloat) (cell[i].ChimesNIons[k_species] / NHtot);
    }
  else
    {
      for (k_species = 0; k_species < ChimesGlobalVars.totalNumberOfSpecies; k_species++)
	cell[i].ChimesNIons[k_species] = ((double) ChimesGasVars[i].abundances[k_species]) * NHtot;
    }
}
#endif // CHIMES_TURB_DIFF_IONS

#ifdef CHIMES_METAL_DEPLETION
void chimes_init_depletion_data(void)
{
  int i;

#ifdef _OPENMP
  ChimesDepletionData = (struct Chimes_depletion_data_structure *) malloc(maxThreads * sizeof(struct Chimes_depletion_data_structure));
#else
  ChimesDepletionData = (struct Chimes_depletion_data_structure *) malloc(sizeof(struct Chimes_depletion_data_structure));
#endif

  // Elements in Jenkins (2009) in the order
  // C, N, O, Mg, Si, P, S, Cl, Ti, Cr, Mn, Fe,
  // Ni, Cu, Zn, Ge, Kr
  // Solar abundances are as mass fractions,
  // taken from the Cloudy default values, as
  // used in CHIMES.
  double SolarAbund[DEPL_N_ELEM] = {2.07e-3, 8.36e-4, 5.49e-3, 5.91e-4, 6.83e-4, 7.01e-6, 4.09e-4, 4.72e-6, 3.56e-6, 1.72e-5, 1.12e-5, 1.1e-3, 7.42e-5, 7.32e-7, 1.83e-6, 2.58e-7, 1.36e-7};

  // Fit parameters, using equation 10 of Jenkins (2009).
  // Where possible, we take the updated fit parameters
  // A2 and B2 from De Cia et al. (2016), which we convert
  // to the Ax and Bx of J09 (with zx = 0). Otherwise, we
  // use the original J09 parameters. We list these in the
  // order Ax, Bx, zx.
  double DeplPars[DEPL_N_ELEM][3] = {{-0.101, -0.193, 0.803}, // C
				     {0.0, -0.109, 0.55},     // N
				     {-0.101, -0.172, 0.0},     // O
				     {-0.412, -0.648, 0.0},     // Mg
				     {-0.426, -0.669, 0.0},     // Si
				     {-0.068, -0.091, 0.0},      // P
				     {-0.189, -0.324, 0.0},     // S
				     {-1.242, -0.314, 0.609}, // Cl
				     {-2.048, -1.957, 0.43},  // Ti
				     {-0.892, -1.188, 0.0},      // Cr
				     {-0.642, -0.923, 0.0},      // Mn
				     {-0.851, -1.287, 0.0},     // Fe
				     {-1.490, -1.829, 0.599}, // Ni
				     {-0.710, -1.102, 0.711}, // Cu
				     {-0.182, -0.274, 0.0},       // Zn
				     {-0.615, -0.725, 0.69},  // Ge
				     {-0.166, -0.332, 0.684}}; // Kr

  int n_thread;
#ifdef _OPENMP
  n_thread = maxThreads;
#else
  n_thread = 1;
#endif

  for (i = 0; i < n_thread; i++)
    {
      memcpy(ChimesDepletionData[i].SolarAbund, SolarAbund, DEPL_N_ELEM * sizeof(double));
      memcpy(ChimesDepletionData[i].DeplPars, DeplPars, DEPL_N_ELEM * 3 * sizeof(double));
      // DustToGasSaturated is the dust to gas ratio when F_star = 1.0, i.e. at maximum depletion onto grains.
      ChimesDepletionData[i].DustToGasSaturated = 5.9688e-03;
    }
}

/* Computes the linear fits as in Jenkins (2009)
 * or De Cia et al. (2016). Note that this returns
 * log10(fraction in the gas phase) */
double chimes_depletion_linear_fit(double nH, double T, double Ax, double Bx, double zx)
{
  // First, compute the parameter F_star, using the
  // best-fit relation from Fig. 16 of Jenkins (2009).
  double F_star = 0.772 + (0.461 * log10(nH));
  double depletion;

  // Limit F_star to be no greater than unity
  if (F_star > 1.0)
    F_star = 1.0;

  // All metals are in the gas phase if T > 10^6 K
  if (T > 1.0e6)
    return 0.0;
  else
    {
      depletion = Bx + (Ax * (F_star - zx));

      // Limit depletion to no greater than 0.0 (remember: it is a log)
      if (depletion > 0.0)
	return 0.0;
      else
	return depletion;
    }
}

void chimes_compute_depletions(double nH, double T, int thread_id)
{
  int i;
  double pars[DEPL_N_ELEM][3];
  memcpy(pars, ChimesDepletionData[thread_id].DeplPars, DEPL_N_ELEM * 3 * sizeof(double));

  // ChimesDepletionFactors array is for the metals
  // in the order C, N, O, Mg, Si, S, Fe. The other
  // metals in CHIMES are not depleted.
  ChimesDepletionData[thread_id].ChimesDepletionFactors[0] = pow(10.0, chimes_depletion_linear_fit(nH, T, pars[0][0], pars[0][1], pars[0][2])); // C
  ChimesDepletionData[thread_id].ChimesDepletionFactors[1] = pow(10.0, chimes_depletion_linear_fit(nH, T, pars[1][0], pars[1][1], pars[1][2])); // N
  ChimesDepletionData[thread_id].ChimesDepletionFactors[2] = pow(10.0, chimes_depletion_linear_fit(nH, T, pars[2][0], pars[2][1], pars[2][2])); // O
  ChimesDepletionData[thread_id].ChimesDepletionFactors[3] = pow(10.0, chimes_depletion_linear_fit(nH, T, pars[3][0], pars[3][1], pars[3][2])); // Mg
  ChimesDepletionData[thread_id].ChimesDepletionFactors[4] = pow(10.0, chimes_depletion_linear_fit(nH, T, pars[4][0], pars[4][1], pars[4][2])); // Si
  ChimesDepletionData[thread_id].ChimesDepletionFactors[5] = pow(10.0, chimes_depletion_linear_fit(nH, T, pars[6][0], pars[6][1], pars[6][2])); // S
  ChimesDepletionData[thread_id].ChimesDepletionFactors[6] = pow(10.0, chimes_depletion_linear_fit(nH, T, pars[11][0], pars[11][1], pars[11][2])); // Fe

  // The dust abundance as used in CHIMES will be the
  // metallicity in solar units multiplied by ChimesDustRatio
  ChimesDepletionData[thread_id].ChimesDustRatio = 0.0;
  for (i = 0; i < DEPL_N_ELEM; i++)
    ChimesDepletionData[thread_id].ChimesDustRatio += ChimesDepletionData[thread_id].SolarAbund[i] * (1.0 - pow(10.0, chimes_depletion_linear_fit(nH, T, pars[i][0], pars[i][1], pars[i][2])));

  // The above sum gives the dust to gas mass ratio.
  // Now normalise it by the saturated value.
  ChimesDepletionData[thread_id].ChimesDustRatio /= ChimesDepletionData[thread_id].DustToGasSaturated;
}
#endif // CHIMES_METAL_DEPLETION


void chimes_gizmo_exit(void)
{
  endrun(56275362);
}
#endif // CHIMES

#endif /* COOLING */

/* Kokkos lifecycle and sync functions — OUTSIDE #ifdef COOLING because they
   must exist for any GPU build (e.g. NUCLEAR_NETWORK without COOLING). */
void gizmo_kokkos_initialize(int argc, char *argv[]) {
    Kokkos::initialize(argc, argv);
#if defined(__CUDACC__)
    {/* Per-thread stack. The device reserves this for every thread it can hold at once (~20 GB per
        context at 64 KB on a GB200), so it is kept near what the kernels need: 16 KB covers the
        deepest compiled stack frame of any kernel in the build (about 10 KB when last measured).
        It is a floor -- CUDA raises it by itself, at that kernel's first launch, for a kernel that
        needs more -- so check the resource report if a new kernel's frame approaches it. */
     size_t stack_size = 16384, stack_held = 0;
     cudaError_t _e = cudaDeviceSetLimit(cudaLimitStackSize, stack_size);
     if(_e == cudaSuccess) {_e = cudaDeviceGetLimit(&stack_held, cudaLimitStackSize);}
     if(_e != cudaSuccess) {printf("[GPU] WARNING: setting the CUDA thread stack size to %zu bytes failed: %s\n", stack_size, cudaGetErrorString(_e)); fflush(stdout);}
     else {printf("[GPU] CUDA thread stack size %zu bytes (requested %zu)\n", stack_held, stack_size); fflush(stdout);}}
#elif defined(__HIPCC__)
    {size_t stack_size = 65536;
     hipError_t _e = hipDeviceSetLimit(hipLimitStackSize, stack_size);
     if(_e != hipSuccess) {printf("[GPU] WARNING: hipDeviceSetLimit(stack,%zu) failed: %s\n", stack_size, hipGetErrorString(_e)); fflush(stdout);}
     else {printf("[GPU] HIP thread stack size set to %zu bytes\n", stack_size); fflush(stdout);}}
#endif
}
/* Free and total memory of this rank's device, as the runtime reports them.  Returns 1 when it reports them;
   0 when there is no separate device or the query fails, which callers read as unknown.  Advisory: ranks
   sharing a device can allocate between this query and their own use of the memory. */
int gizmo_gpu_device_memory(size_t *free_bytes, size_t *total_bytes)
{
#if defined(__CUDACC__)
    return (cudaMemGetInfo(free_bytes, total_bytes) == cudaSuccess) ? 1 : 0;
#elif defined(__HIPCC__)
    return (hipMemGetInfo(free_bytes, total_bytes) == hipSuccess) ? 1 : 0;
#else
    (void) free_bytes; (void) total_bytes;
    return 0;
#endif
}
static const std::string g_gizmo_kokkos_finalize_lbl("gizmo_kokkos_finalize");
static const std::string g_gizmo_kokkos_finalize_recover_lbl("gizmo_kokkos_finalize_recover");

extern void density_hbm_gas_mirror_release(void);
extern void mechfb_eventrates_release(void);
extern void gx_device_receiver_release(void);
extern "C" void gpu_let_install_ring_release(void);
extern "C" void gpu_ngb_build_scratch_release(void);
#ifdef TURB_DRIVING
extern "C" void turb_driving_gpu_release(void);
#endif
void gizmo_kokkos_finalize(void)
{
    /* Idempotent: safe even if an early exit reaches here before init or twice. */
    if(!Kokkos::is_initialized() || Kokkos::is_finalized()) { return; }

    /* Drain all in-flight asynchronous device work before releasing any events,
       execution-space instances, or raw Kokkos/CUDA allocations. Wrap with the
       reviewed retry/recovery-fence pattern so a recoverable device fault still
       releases persistent buffers and reaches MPI_Finalize() cleanly. */
    try {
        Kokkos::fence(g_gizmo_kokkos_finalize_lbl);
    } catch(const std::exception &e) {
        try {
            Kokkos::fence(g_gizmo_kokkos_finalize_recover_lbl);
        } catch(const std::exception &re) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "gizmo_kokkos_finalize: recovery fence failed: %s", re.what());
            gizmo_fatal_hard_exit_reviewed(90009005, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009005, "gizmo_kokkos_finalize: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "gizmo_kokkos_finalize: device fence failed: %s", e.what());
        gizmo_request_controlled_stop(90009005, fmsg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        try {
            Kokkos::fence(g_gizmo_kokkos_finalize_recover_lbl);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009005, "gizmo_kokkos_finalize: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009005, "gizmo_kokkos_finalize: device fence failed",
                                      __FILE__, __LINE__, __FUNCTION__);
    }

    /* Persistent device-side state is handed back before Kokkos is torn down;
       finalizing with allocations still tracked is what this ordering avoids.
       This is the single chokepoint every shutdown path already routes through. */
#ifdef OUTPUT_TIMING_BREAKDOWN
    timing_breakdown_release();   /* its callbacks off and its timing events destroyed first */
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
    gpu_ngb_filter_hii_release();
#endif
    nlr_mode_b_neighbor_cache_release();
    gx_touched_set_release();
    gx_device_receiver_release();
    gx_mode_d_staging_release();
    nlr_mode_d_packet_workspace_release();
    nlr_mode_a_staging_release();
    nlr_mode_a_hbm_mirror_release();
    extern void mode_b_host_tree_free(void);
    mode_b_host_tree_free();
    host_walk_shadow_release();
    nlr_mode_b_sym_step_cache_release();
    gpu_kicks_release();
#ifdef GALSF_FB_MECHANICAL
    mechfb_eventrates_release();
#endif
#ifdef KETJU_REGULARIZATION
    kj_mstar_release_device_state();
#endif
    density_hbm_gas_mirror_release();
    gx_qbuild_pool_release();
    gradients_dev_pool_release_all();
    hydro_force_device_ctx_pool_release();
    gx_top_leaf_map_release();
    gx_motion_target_release();
    sidx_raise_workspace_release();
    gpu_node_dirty_release();
    gpu_gravtree_tables_release();
    gpu_gravtree_s3_shutdown_release();
    force_tree_release_retained();
    gpu_let_install_ring_release();
    gpu_ngb_build_scratch_release();
#ifdef TURB_DRIVING
    turb_driving_gpu_release();
#endif
    gpu_gravity_tree_release();
    gpu_leaf_mirror_release();
    gpu_morton_release();
    gpu_peano_walk_release();
    particle_arena::layout_drain("gizmo_kokkos_finalize");
    if(NextInTimeBin) {gizmo_gpu_free_shared(NextInTimeBin); NextInTimeBin = nullptr;}
    if(PrevInTimeBin) {gizmo_gpu_free_shared(PrevInTimeBin); PrevInTimeBin = nullptr;}
    particle_staging_pool_release();
    gpu_drift_workspace_release();
    gpu_force_update_release();
    gpu_timestep_release();
    gpu_step_motion_bound_release();
    source_reach_map_release();
    domain_sumcost_release();
#ifdef TRANSPORT_SUBCYCLE
    extern void transport_substep_kick_hbm_release_all(void);
    transport_substep_kick_hbm_release_all();
    transport_substep_geom_pool_release_all();
    hydro_substep_host_cache_release();
    transport_subcycle_inplace_kick_gpu_buffers_release();
#endif
#if defined(COOLING) && !defined(COOLING_SOLVE_IN_HOST_LIBRARY)
    cooling_gpu_buffers_release();
#endif
#ifdef NUCLEAR_NETWORK
    extern void nuclear_gpu_buffers_release(void);
    nuclear_gpu_buffers_release();
#endif
    extern void grain_drag_gpu_buffers_release(void);
    grain_drag_gpu_buffers_release();
    extern void cbe_collisions_gpu_buffers_release(void);
    cbe_collisions_gpu_buffers_release();
    extern void rt_chem_gpu_buffers_release(void);
    rt_chem_gpu_buffers_release();
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
    metal_exchange_release_touched();
#endif
#ifdef GALSF_FB_MECHANICAL
    mechfb_release_touched_tracker();
#endif
#ifdef GALSF_FB_FIRE_RT_LOCALRP
    radfb_rp_release_persistent_buffers();
#endif
#if defined(RT_SOURCE_INJECTION) && defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    rt_source_injection_release_touched_tracker();
#endif
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
    cbe_rad_packet_scratch_free();
#endif
    gpu_topology_build_release();
    gizmo_gpu_copy_staging_release();
    ghost_refresh_stride_plan_release_all();
    let_w3_mpi_buffers_trim_if_idle();
    mode_d_gpudirect_ring_trim_if_idle();
    gpu_domain_release();
    gpu_domain_release_mpi_direct();
    gizmo_gpu_mpi_direct_release();
    (void) star_direct_gravity_gpu_trim_if_idle();
    gizmo_gpu_device_cache_release();
    gpu_ngb_scratch_release();
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    hermite_ghost_table_release();
    let_foreign_leaf_id_release();
#endif
    {
        void gizmo_gpu_all_mirror_release(void);
        gizmo_gpu_all_mirror_release();
    }
    Kokkos::finalize();
}
/* Best-effort drain of in-flight device work. Used by the reviewed hard-abort
 * path (core/run.cc) to quiesce the GPU before MPI_Abort, reducing (not
 * eliminating) the Vista CG-stuck wedge risk. Guarded so it is safe to call
 * before Kokkos init or after finalize. */
void gizmo_kokkos_fence(void) { if(Kokkos::is_initialized() && !Kokkos::is_finalized()) { Kokkos::fence(); } }

/* Central registry of per-TU AllDeviceMirror symbol resolvers and pure-HBM
 * broadcast publication of `All`.
 *
 * Pre-main constructors register ONLY host function pointers (touching zero
 * GPU runtime APIs before MPI_Init / Kokkos::initialize select the rank's GPU).
 * On first gizmo_gpu_sync_all() after device binding, each TU's pure-HBM
 * `static __device__ AllDeviceMirror` address is resolved once on the rank's
 * bound GPU. When host `All` bytes or the registry change, one single 37 KB H2D
 * DMA publishes into `g_all_device_hbm`, followed by one tiny HBM-bandwidth
 * broadcast kernel populating every registered TU mirror. Fails closed on any
 * allocation, resolution, copy, launch, or sync error so no kernel can ever
 * observe stale or zero-initialized `All`. */
#if defined(GIZMO_GPU_COMPILER)
static std::vector<gizmo_all_device_addr_fn_t> &gizmo_all_device_resolver_registry(void)
{
    static std::vector<gizmo_all_device_addr_fn_t> reg;
    return reg;
}
extern "C" void gizmo_register_all_device_resolver(gizmo_all_device_addr_fn_t resolver)
{
    if(!resolver) return;
    auto &reg = gizmo_all_device_resolver_registry();
    for(auto fn : reg) { if(fn == resolver) return; }
    reg.push_back(resolver);
}

static constexpr int kAllPinnedRingSlots = 4;
static struct global_data_all_processes *g_all_device_hbm = nullptr;
static struct global_data_all_processes *g_all_pinned_ring[kAllPinnedRingSlots] = {};
static GizmoGpuEvent g_all_ring_event[kAllPinnedRingSlots] = {};
static bool   g_all_ring_event_ready[kAllPinnedRingSlots] = {};
static bool   g_all_ring_pending[kAllPinnedRingSlots] = {};
static int    g_all_ring_cursor = 0;
static GizmoGpuEvent g_all_war_event = {};
static bool   g_all_war_event_ready = false;
static std::vector<Kokkos::DefaultExecutionSpace> g_all_side_instances;
static std::vector<void *> g_all_side_raw_streams;
static std::vector<void *> g_all_side_scratch;
static int g_all_last_bcast_slot = -1;

static void gizmo_gpu_all_mirror_order_new_stream(void *sp)
{
    if(!sp || g_all_last_bcast_slot < 0) {return;}
    const int s = g_all_last_bcast_slot;
    if(!g_all_ring_pending[s] || !g_all_ring_event_ready[s]) {return;}
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
    if(hipStreamWaitEvent(reinterpret_cast<hipStream_t>(sp), g_all_ring_event[s].event, 0) != hipSuccess) {
        (void) hipGetLastError();
        Kokkos::DefaultExecutionSpace().fence("gizmo_gpu_sync_all_reg_fallback");
        for(int k = 0; k < kAllPinnedRingSlots; ++k) {g_all_ring_pending[k] = false;}
        g_all_last_bcast_slot = -1;
    }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
    if(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(sp), g_all_ring_event[s].event, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        Kokkos::DefaultExecutionSpace().fence("gizmo_gpu_sync_all_reg_fallback");
        for(int k = 0; k < kAllPinnedRingSlots; ++k) {g_all_ring_pending[k] = false;}
        g_all_last_bcast_slot = -1;
    }
#endif
}
static void **g_all_dst_ptrs_dev = nullptr;
static void **g_all_dst_ptrs_pinned = nullptr;
static size_t g_all_dst_ptrs_cap = 0;
static std::vector<void *> g_all_resolved_ptrs;
static size_t g_all_resolved_reg_count = 0;
static int    g_all_bound_device = -1;
static int    g_all_has_synced = 0;
static struct global_data_all_processes g_all_last_synced;

static void *gizmo_gpu_all_space_stream_ptr(const Kokkos::DefaultExecutionSpace &space)
{
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
    return reinterpret_cast<void *>(space.hip_stream());
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
    return reinterpret_cast<void *>(space.cuda_stream());
#else
    (void) space;
    return nullptr;
#endif
}
#endif

void gizmo_gpu_all_mirror_register_instance(const Kokkos::DefaultExecutionSpace &space)
{
#if defined(GIZMO_GPU_COMPILER)
    void *s = gizmo_gpu_all_space_stream_ptr(space);
    if(!s) {return;}
    for(const auto &inst : g_all_side_instances) {
        if(gizmo_gpu_all_space_stream_ptr(inst) == s) {return;}
    }
    g_all_side_instances.push_back(space);
    gizmo_gpu_all_mirror_order_new_stream(s);
#else
    (void) space;
#endif
}

extern "C" void gizmo_gpu_all_mirror_register_raw_stream(void *stream)
{
#if defined(GIZMO_GPU_COMPILER)
    if(!stream) {return;}
    for(void *existing : g_all_side_raw_streams) {
        if(existing == stream) {return;}
    }
    g_all_side_raw_streams.push_back(stream);
    gizmo_gpu_all_mirror_order_new_stream(stream);
#else
    (void) stream;
#endif
}

extern "C" void gizmo_gpu_all_mirror_unregister_raw_stream(void *stream)
{
#if defined(GIZMO_GPU_COMPILER)
    if(!stream) {return;}
    for(size_t i = 0; i < g_all_side_raw_streams.size(); ++i) {
        if(g_all_side_raw_streams[i] == stream) {
            g_all_side_raw_streams.erase(g_all_side_raw_streams.begin() + (ptrdiff_t) i);
            return;
        }
    }
#else
    (void) stream;
#endif
}

void gizmo_gpu_all_mirror_release(void)
{
#if defined(GIZMO_GPU_COMPILER)
    if(g_all_bound_device >= 0) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
        (void) hipSetDevice(g_all_bound_device);
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
        (void) cudaSetDevice(g_all_bound_device);
#endif
    }
    for(int s = 0; s < kAllPinnedRingSlots; ++s) {
        if(g_all_ring_pending[s] && g_all_ring_event_ready[s]) {
            (void) g_all_ring_event[s].synchronize();
        }
        g_all_ring_pending[s] = false;
        if(g_all_ring_event_ready[s]) {
            g_all_ring_event[s].destroy();
            g_all_ring_event_ready[s] = false;
        }
    }
    if(g_all_war_event_ready) {
        g_all_war_event.destroy();
        g_all_war_event_ready = false;
    }
    g_all_side_instances.clear();
    g_all_side_raw_streams.clear();
    g_all_side_scratch.clear();
    g_all_ring_cursor = 0;
    g_all_last_bcast_slot = -1;
    if(g_all_device_hbm) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
        (void) hipFree(g_all_device_hbm);
        (void) hipGetLastError();
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
        (void) cudaFree(g_all_device_hbm);
        (void) cudaGetLastError();
#endif
        g_all_device_hbm = nullptr;
    }
    if(g_all_dst_ptrs_dev) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
        (void) hipFree(g_all_dst_ptrs_dev);
        (void) hipGetLastError();
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
        (void) cudaFree(g_all_dst_ptrs_dev);
        (void) cudaGetLastError();
#endif
        g_all_dst_ptrs_dev = nullptr;
        g_all_dst_ptrs_cap = 0;
    }
    if(g_all_dst_ptrs_pinned) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
        (void) hipHostFree(g_all_dst_ptrs_pinned);
        (void) hipGetLastError();
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
        (void) cudaFreeHost(g_all_dst_ptrs_pinned);
        (void) cudaGetLastError();
#endif
        g_all_dst_ptrs_pinned = nullptr;
    }
    for(int s = 0; s < kAllPinnedRingSlots; ++s) {
        if(g_all_pinned_ring[s]) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
            (void) hipHostFree(g_all_pinned_ring[s]);
            (void) hipGetLastError();
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
            (void) cudaFreeHost(g_all_pinned_ring[s]);
            (void) cudaGetLastError();
#endif
            g_all_pinned_ring[s] = nullptr;
        }
    }
    g_all_resolved_ptrs.clear();
    g_all_resolved_reg_count = 0;
    g_all_bound_device = -1;
    g_all_has_synced = 0;
#endif
}

/* Central host->device sync. Resolves per-TU pure-HBM AllDeviceMirror symbols
   after Kokkos device selection, stages host All via one single H2D copy, and
   broadcasts at HBM bandwidth to all registered TUs whenever All bytes or the
   registry changed. On steady-state updates (!need_resolve), uses a bounded
   pinned host ring + GPU-side WAR/RAW stream events against registered non-default
   streams so default-stream callers pay zero host fences. On host-only Kokkos
   backends this is a no-op. */
void gizmo_gpu_sync_all(void) {
#if defined(GIZMO_GPU_COMPILER)
    const struct global_data_all_processes *host_all = gizmo_host_all_ptr();
    auto &reg = gizmo_all_device_resolver_registry();
    const bool need_resolve = (g_all_device_hbm == nullptr || g_all_resolved_reg_count < reg.size());
    const bool need_copy = (!g_all_has_synced || !gizmo_all_mirror_equal(g_all_last_synced, *host_all));
    if(!need_resolve && !need_copy) {
        return;
    }

    Kokkos::DefaultExecutionSpace exec;
    int cur_dev = 0;
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
    if(hipGetDevice(&cur_dev) != hipSuccess) {
        gizmo_fatal_hard_exit_reviewed(914501, "gizmo_gpu_sync_all: hipGetDevice failed", __FILE__, __LINE__, __FUNCTION__);
    }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
    if(cudaGetDevice(&cur_dev) != cudaSuccess) {
        gizmo_fatal_hard_exit_reviewed(914501, "gizmo_gpu_sync_all: cudaGetDevice failed", __FILE__, __LINE__, __FUNCTION__);
    }
#endif
    if(g_all_bound_device >= 0 && cur_dev != g_all_bound_device) {
        gizmo_fatal_hard_exit_reviewed(914502, "gizmo_gpu_sync_all: active GPU device changed after AllDeviceMirror resolution", __FILE__, __LINE__, __FUNCTION__);
    }

    const int slot = g_all_ring_cursor;
    const bool ring_slot_ok = (!need_resolve && g_all_pinned_ring[slot] != nullptr);
    bool async_path = ring_slot_ok;
    if(async_path && !g_all_ring_event_ready[slot]) {
        g_all_ring_event_ready[slot] = (g_all_ring_event[slot].create() == 0);
        if(!g_all_ring_event_ready[slot]) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
            (void) hipGetLastError();
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
            (void) cudaGetLastError();
#endif
            async_path = false;
        }
    }

    /* Gather all distinct live non-default side streams for WAR (before overwrite) and RAW (after bcast). */
    void *exec_stream_ptr = gizmo_gpu_all_space_stream_ptr(exec);
    g_all_side_scratch.clear();
    auto add_side = [&](void *sp) {
        if(!sp || sp == exec_stream_ptr) {return;}
        for(void *existing : g_all_side_scratch) {if(existing == sp) {return;}}
        g_all_side_scratch.push_back(sp);
    };
    for(const auto &inst : g_all_side_instances) {add_side(gizmo_gpu_all_space_stream_ptr(inst));}
    for(void *sp : g_all_side_raw_streams) {add_side(sp);}
    const size_t n_side = g_all_side_scratch.size();
    if(async_path && n_side > 0 && !g_all_war_event_ready) {
        g_all_war_event_ready = (g_all_war_event.create() == 0);
        if(!g_all_war_event_ready) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
            (void) hipGetLastError();
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
            (void) cudaGetLastError();
#endif
            async_path = false;
        }
    }

    if(!async_path) {
        exec.fence("gizmo_gpu_sync_all");
        for(int s = 0; s < kAllPinnedRingSlots; ++s) {g_all_ring_pending[s] = false;}
        g_all_last_bcast_slot = -1;
        for(size_t k = 0; k < n_side; ++k) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
            (void) hipStreamSynchronize(reinterpret_cast<hipStream_t>(g_all_side_scratch[k]));
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
            (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(g_all_side_scratch[k]));
#endif
        }
    } else {
        /* Non-blocking fault check on the most recent async broadcast (catches faults within 1 sync). */
        if(g_all_last_bcast_slot >= 0 && g_all_ring_pending[g_all_last_bcast_slot]
           && g_all_ring_event_ready[g_all_last_bcast_slot]) {
            const int q_prev = g_all_ring_event[g_all_last_bcast_slot].query();
            if(q_prev == GIZMO_GPU_EVENT_ERROR) {
                gizmo_fatal_hard_exit_reviewed(914508, "gizmo_gpu_sync_all: prior async HBM broadcast faulted", __FILE__, __LINE__, __FUNCTION__);
            }
            if(q_prev == GIZMO_GPU_EVENT_COMPLETE) {
                g_all_ring_pending[g_all_last_bcast_slot] = false;
                g_all_last_bcast_slot = -1;
            }
        }
        /* Bounded ring wrap check: ensure prior H2D+bcast reading g_all_pinned_ring[slot] finished. */
        if(g_all_ring_pending[slot]) {
            const int q = g_all_ring_event[slot].query();
            if(q == GIZMO_GPU_EVENT_ERROR) {
                gizmo_fatal_hard_exit_reviewed(914508, "gizmo_gpu_sync_all: prior async HBM broadcast faulted", __FILE__, __LINE__, __FUNCTION__);
            }
            if(q != GIZMO_GPU_EVENT_COMPLETE) {
                if(g_all_ring_event[slot].synchronize() != 0) {
                    gizmo_fatal_hard_exit_reviewed(914508, "gizmo_gpu_sync_all: ring slot event sync failed", __FILE__, __LINE__, __FUNCTION__);
                }
            }
            g_all_ring_pending[slot] = false;
            if(g_all_last_bcast_slot == slot) {g_all_last_bcast_slot = -1;}
        }
        /* WAR dependency: wait (GPU-only, zero host fence) for any live side-stream readers of image N
         * before overwriting shared g_all_device_hbm and per-TU AllDeviceMirror symbols with image N+1. */
        for(size_t k = 0; k < n_side; ++k) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
            const hipStream_t ss = reinterpret_cast<hipStream_t>(g_all_side_scratch[k]);
            if(hipEventRecord(g_all_war_event.event, ss) != hipSuccess
               || hipStreamWaitEvent(exec.hip_stream(), g_all_war_event.event, 0) != hipSuccess) {
                (void) hipGetLastError();
                async_path = false;
                break;
            }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
            const cudaStream_t ss = reinterpret_cast<cudaStream_t>(g_all_side_scratch[k]);
            if(cudaEventRecord(g_all_war_event.event, ss) != cudaSuccess
               || cudaStreamWaitEvent(exec.cuda_stream(), g_all_war_event.event, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                async_path = false;
                break;
            }
#endif
        }
        if(!async_path) {
            exec.fence("gizmo_gpu_sync_all");
            for(int s = 0; s < kAllPinnedRingSlots; ++s) {g_all_ring_pending[s] = false;}
            g_all_last_bcast_slot = -1;
            for(size_t k = 0; k < n_side; ++k) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
                (void) hipStreamSynchronize(reinterpret_cast<hipStream_t>(g_all_side_scratch[k]));
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
                (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(g_all_side_scratch[k]));
#endif
            }
        }
    }

    if(g_all_device_hbm == nullptr) {
        void *dev_buf = nullptr;
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
        if(hipMalloc(&dev_buf, sizeof(*host_all)) != hipSuccess || !dev_buf) {
            gizmo_fatal_hard_exit_reviewed(914503, "gizmo_gpu_sync_all: hipMalloc failed for HBM All staging buffer", __FILE__, __LINE__, __FUNCTION__);
        }
        for(int s = 0; s < kAllPinnedRingSlots; ++s) {
            void *pin_buf = nullptr;
            if(hipHostMalloc(&pin_buf, sizeof(*host_all), hipHostMallocDefault) == hipSuccess && pin_buf) {
                g_all_pinned_ring[s] = static_cast<struct global_data_all_processes *>(pin_buf);
            } else {
                (void) hipGetLastError();
            }
        }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
        if(cudaMalloc(&dev_buf, sizeof(*host_all)) != cudaSuccess || !dev_buf) {
            gizmo_fatal_hard_exit_reviewed(914503, "gizmo_gpu_sync_all: cudaMalloc failed for HBM All staging buffer", __FILE__, __LINE__, __FUNCTION__);
        }
        for(int s = 0; s < kAllPinnedRingSlots; ++s) {
            void *pin_buf = nullptr;
            if(cudaMallocHost(&pin_buf, sizeof(*host_all)) == cudaSuccess && pin_buf) {
                g_all_pinned_ring[s] = static_cast<struct global_data_all_processes *>(pin_buf);
            } else {
                (void) cudaGetLastError();
            }
        }
#endif
        g_all_device_hbm = static_cast<struct global_data_all_processes *>(dev_buf);
        g_all_bound_device = cur_dev;
        g_all_resolved_ptrs.clear();
        g_all_resolved_reg_count = 0;
    }

    const size_t prev_ptrs_count = g_all_resolved_ptrs.size();
    if(g_all_resolved_reg_count < reg.size()) {
        for(size_t i = g_all_resolved_reg_count; i < reg.size(); ++i) {
            void *sym_ptr = reg[i] ? reg[i]() : nullptr;
            if(!sym_ptr) {
                gizmo_fatal_hard_exit_reviewed(914504, "gizmo_gpu_sync_all: failed to resolve TU AllDeviceMirror symbol", __FILE__, __LINE__, __FUNCTION__);
            }
            bool dup = false;
            for(void *existing : g_all_resolved_ptrs) { if(existing == sym_ptr) { dup = true; break; } }
            if(dup) {
                gizmo_fatal_hard_exit_reviewed(914509, "gizmo_gpu_sync_all: duplicate device symbol address resolved for distinct TU AllDeviceMirror", __FILE__, __LINE__, __FUNCTION__);
            }
            g_all_resolved_ptrs.push_back(sym_ptr);
        }
        g_all_resolved_reg_count = reg.size();
        const size_t n_ptrs = g_all_resolved_ptrs.size();
        if(n_ptrs > g_all_dst_ptrs_cap) {
            if(g_all_dst_ptrs_dev) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
                (void) hipFree(g_all_dst_ptrs_dev);
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
                (void) cudaFree(g_all_dst_ptrs_dev);
#endif
                g_all_dst_ptrs_dev = nullptr;
                g_all_dst_ptrs_cap = 0;
            }
            if(g_all_dst_ptrs_pinned) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
                (void) hipHostFree(g_all_dst_ptrs_pinned);
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
                (void) cudaFreeHost(g_all_dst_ptrs_pinned);
#endif
                g_all_dst_ptrs_pinned = nullptr;
            }
            void *pbuf = nullptr;
            void *ppin = nullptr;
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
            if(hipMalloc(&pbuf, n_ptrs * sizeof(void *)) != hipSuccess || !pbuf) {
                gizmo_fatal_hard_exit_reviewed(914506, "gizmo_gpu_sync_all: hipMalloc failed for mirror pointer table", __FILE__, __LINE__, __FUNCTION__);
            }
            if(hipHostMalloc(&ppin, n_ptrs * sizeof(void *), hipHostMallocDefault) == hipSuccess && ppin) {
                g_all_dst_ptrs_pinned = static_cast<void **>(ppin);
            } else {
                (void) hipGetLastError();
            }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
            if(cudaMalloc(&pbuf, n_ptrs * sizeof(void *)) != cudaSuccess || !pbuf) {
                gizmo_fatal_hard_exit_reviewed(914506, "gizmo_gpu_sync_all: cudaMalloc failed for mirror pointer table", __FILE__, __LINE__, __FUNCTION__);
            }
            if(cudaMallocHost(&ppin, n_ptrs * sizeof(void *)) == cudaSuccess && ppin) {
                g_all_dst_ptrs_pinned = static_cast<void **>(ppin);
            } else {
                (void) cudaGetLastError();
            }
#endif
            g_all_dst_ptrs_dev = static_cast<void **>(pbuf);
            g_all_dst_ptrs_cap = n_ptrs;
        }
        if(n_ptrs > 0) {
            const void *ptrs_src = g_all_resolved_ptrs.data();
            if(g_all_dst_ptrs_pinned) {
                memcpy(g_all_dst_ptrs_pinned, g_all_resolved_ptrs.data(), n_ptrs * sizeof(void *));
                ptrs_src = g_all_dst_ptrs_pinned;
            }
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
            if(hipMemcpyAsync(g_all_dst_ptrs_dev, ptrs_src, n_ptrs * sizeof(void *), hipMemcpyHostToDevice, exec.hip_stream()) != hipSuccess) {
                gizmo_fatal_hard_exit_reviewed(914507, "gizmo_gpu_sync_all: hipMemcpyAsync failed for mirror pointer table", __FILE__, __LINE__, __FUNCTION__);
            }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
            if(cudaMemcpyAsync(g_all_dst_ptrs_dev, ptrs_src, n_ptrs * sizeof(void *), cudaMemcpyHostToDevice, exec.cuda_stream()) != cudaSuccess) {
                gizmo_fatal_hard_exit_reviewed(914507, "gizmo_gpu_sync_all: cudaMemcpyAsync failed for mirror pointer table", __FILE__, __LINE__, __FUNCTION__);
            }
#endif
        }
    }

    /* Stage host All via one single H2D copy whenever All changed. */
    if(need_copy) {
        struct global_data_all_processes *pin_slot = g_all_pinned_ring[slot];
        const void *src = host_all;
        if(pin_slot) {
            memcpy(pin_slot, host_all, sizeof(*host_all));
            src = pin_slot;
        }
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
        if(hipMemcpyAsync(g_all_device_hbm, src, sizeof(*host_all), hipMemcpyHostToDevice, exec.hip_stream()) != hipSuccess) {
            gizmo_fatal_hard_exit_reviewed(914505, "gizmo_gpu_sync_all: hipMemcpyAsync failed for HBM All mirror", __FILE__, __LINE__, __FUNCTION__);
        }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
        if(cudaMemcpyAsync(g_all_device_hbm, src, sizeof(*host_all), cudaMemcpyHostToDevice, exec.cuda_stream()) != cudaSuccess) {
            gizmo_fatal_hard_exit_reviewed(914505, "gizmo_gpu_sync_all: cudaMemcpyAsync failed for HBM All mirror", __FILE__, __LINE__, __FUNCTION__);
        }
#endif
    }

    /* Broadcast from single HBM staging buffer to all registered TU mirrors at HBM bandwidth
     * using strict-aliasing-legal byte/memcpy object-representation copies on `exec`. */
    const size_t n_dst = g_all_resolved_ptrs.size();
    if(n_dst > 0) {
        constexpr size_t kAllBytes = sizeof(struct global_data_all_processes);
        constexpr size_t kChunkBytes = sizeof(uint64_t);
        constexpr size_t kAllChunks = (kAllBytes + kChunkBytes - 1) / kChunkBytes;
        const unsigned char *src_b = reinterpret_cast<const unsigned char *>(g_all_device_hbm);
        void * const *dst_ptrs = g_all_dst_ptrs_dev;
        const size_t start_tu = need_copy ? 0 : prev_ptrs_count;
        const size_t count_tu = (n_dst > start_tu) ? (n_dst - start_tu) : 0;
        if(count_tu > 0) {
            Kokkos::parallel_for("gizmo_all_mirror_bcast",
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<size_t>>(exec, 0, count_tu * kAllChunks),
                KOKKOS_LAMBDA(const size_t idx) {
                    const size_t t = start_tu + (idx / kAllChunks);
                    const size_t c = idx % kAllChunks;
                    const size_t off = c * kChunkBytes;
                    unsigned char *dst_b = reinterpret_cast<unsigned char *>(dst_ptrs[t]);
                    if(off + kChunkBytes <= kAllBytes) {
                        uint64_t tmp;
                        memcpy(&tmp, src_b + off, kChunkBytes);
                        memcpy(dst_b + off, &tmp, kChunkBytes);
                    } else {
                        for(size_t b = off; b < kAllBytes; ++b) {
                            dst_b[b] = src_b[b];
                        }
                    }
                });
        }
    }

    if(async_path) {
        if(gizmo_gpu_check_launch_error("gizmo_all_mirror_bcast", (long long) n_dst) != 0) {
            gizmo_fatal_hard_exit_reviewed(914508, "gizmo_gpu_sync_all: HBM broadcast kernel launch failed", __FILE__, __LINE__, __FUNCTION__);
        }
        bool tracked = (g_all_ring_event[slot].record(exec) == 0);
        if(tracked) {
            /* RAW dependency: order all live side-stream readers strictly after broadcast image N+1. */
            for(size_t k = 0; k < n_side; ++k) {
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
                if(hipStreamWaitEvent(reinterpret_cast<hipStream_t>(g_all_side_scratch[k]), g_all_ring_event[slot].event, 0) != hipSuccess) {
                    (void) hipGetLastError();
                    tracked = false;
                    break;
                }
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
                if(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(g_all_side_scratch[k]), g_all_ring_event[slot].event, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    tracked = false;
                    break;
                }
#endif
            }
        }
        if(tracked) {
            g_all_ring_pending[slot] = true;
            g_all_last_bcast_slot = slot;
            g_all_ring_cursor = (slot + 1) % kAllPinnedRingSlots;
        } else {
            /* Post-submission tracking fallback: drain submitted work and verify zero GPU errors
             * before releasing the ring slot or advancing g_all_last_synced. */
            exec.fence("gizmo_gpu_sync_all_ev_fallback");
            for(int s = 0; s < kAllPinnedRingSlots; ++s) {g_all_ring_pending[s] = false;}
            g_all_last_bcast_slot = -1;
            if(gizmo_gpu_check_last_error("gizmo_all_mirror_bcast", (long long) n_dst, -1) != 0) {
                gizmo_fatal_hard_exit_reviewed(914508, "gizmo_gpu_sync_all: HBM broadcast kernel failed", __FILE__, __LINE__, __FUNCTION__);
            }
        }
    } else {
        exec.fence("gizmo_gpu_sync_all_done");
        g_all_last_bcast_slot = -1;
        if(gizmo_gpu_check_last_error("gizmo_all_mirror_bcast", (long long) n_dst, -1) != 0) {
            gizmo_fatal_hard_exit_reviewed(914508, "gizmo_gpu_sync_all: HBM broadcast kernel failed", __FILE__, __LINE__, __FUNCTION__);
        }
    }
    if(need_copy) {
        memcpy(&g_all_last_synced, host_all, sizeof(*host_all));
        g_all_has_synced = 1;
    }
#endif
}

#ifndef COOLING
/* Builds without the tables still need this symbol, so that code taking a view
   reads the same in every configuration and no call site has to ask which one
   it is in. The view is empty; the physics that would consult it is compiled
   out alongside the tables. A CHIMES build is NOT one of these: it still
   compiles the definition above, whose body is what the CHIMES gate empties. */
struct PhysicsTablesView gizmo_physics_tables_view(void)
{
    struct PhysicsTablesView view = {};
    return view;
}
#endif

#ifdef TRANSPORT_SUBCYCLE
/* ============================================================================
 * Pure-HBM GPU transport sub-step kick (Wave C3-2).
 *
 * Precomputes all step-invariant gas/dust opacity contexts ONCE per step on
 * host OpenMP (strictly O(n_rows_all)), keeps all active kick state resident
 * in device HBM across all sub-steps, consumes deferred g_substep_dev_out
 * directly on the same in-order stream (zero per-substep Dt_Rad_* D2H/scatter),
 * writes updated dynamic fields straight into g_substep_dev_cells in HBM,
 * downloads ONLY MPI-exported boundary rows between sub-steps, and flushes all
 * final active state back to P/CellP ONCE at the end of the step.
 * ============================================================================ */
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
static int *g_tsub_inplace_active_device = nullptr;
static int g_tsub_inplace_borrow_dev_csr = 0;
static int g_tsub_inplace_active_cap = 0;
static int g_tsub_inplace_active_n = 0;
static int g_tsub_inplace_kick_valid = 0;
static constexpr int TSUB_INPLACE_ACTIVE_RETAIN_CAP = 4 * 1024 * 1024; /* 16 MiB */

#if defined(COSMIC_RAY_FLUID) && !defined(RADTRANSFER) && !defined(COOLING_OPERATOR_SPLIT) \
    && !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_INJECTION_AT_SHOCKS) \
    && (N_CR_PARTICLE_BINS >= 4)
#define TSUB_CR_BIN_KICK_GPU 1
#if !defined(RT_SOLVER_EXPLICIT) && !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)) \
    && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#define TSUB_CR_INPLACE_ASYNC_OVERLAP 1
extern int transport_substep_generic_ghost_pack_device_enqueue(const int *, char *, int, size_t);
extern int transport_subcycle_level_row_bounds(int *bounds_out, int max_bounds, int n_rows_limit);
static constexpr int TSUB_CR_INPLACE_MAX_BOUNDS = 17;
static int *g_tsub_inplace_exp_rows = nullptr;
static int *g_tsub_inplace_int_rows = nullptr;
static int g_tsub_inplace_part_cap = 0;
static int *g_tsub_inplace_part_meta_dev = nullptr;
static int *g_tsub_inplace_part_meta_pin = nullptr;
static int g_tsub_inplace_bound_rows[TSUB_CR_INPLACE_MAX_BOUNDS] = {};
static int g_tsub_inplace_bound_exp[TSUB_CR_INPLACE_MAX_BOUNDS] = {};
static int g_tsub_inplace_n_bounds = 0;
static int g_tsub_inplace_part_valid = 0;
static int g_tsub_inplace_has_sink_cr = 1;
static unsigned long long g_tsub_inplace_part_epoch = 0;
#endif
#endif

static void transport_substep_kick_inplace_gpu_release(void)
{
    transport_substep_async_drain("tsub_inplace_release");
    g_tsub_inplace_borrow_dev_csr = 0;
    if(g_tsub_inplace_active_device) {gizmo_gpu_free_device(g_tsub_inplace_active_device);}
    g_tsub_inplace_active_device = nullptr;
    g_tsub_inplace_active_cap = 0;
    g_tsub_inplace_active_n = 0;
    g_tsub_inplace_kick_valid = 0;
#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
    if(g_tsub_inplace_exp_rows) {gizmo_gpu_free_device(g_tsub_inplace_exp_rows); g_tsub_inplace_exp_rows = nullptr;}
    if(g_tsub_inplace_int_rows) {gizmo_gpu_free_device(g_tsub_inplace_int_rows); g_tsub_inplace_int_rows = nullptr;}
    g_tsub_inplace_part_cap = 0;
    if(g_tsub_inplace_part_meta_dev) {gizmo_gpu_free_device(g_tsub_inplace_part_meta_dev); g_tsub_inplace_part_meta_dev = nullptr;}
    if(g_tsub_inplace_part_meta_pin) {gizmo_gpu_free_pinned_host(g_tsub_inplace_part_meta_pin); g_tsub_inplace_part_meta_pin = nullptr;}
    g_tsub_inplace_n_bounds = 0;
    g_tsub_inplace_part_valid = 0;
    g_tsub_inplace_part_epoch = 0;
#endif
}

#if defined(TSUB_CR_BIN_KICK_GPU) && defined(SINK_CR_INJECTION_AT_TERMINATION)
static int *g_tsub_sink_cr_rem_pin = nullptr;
static int *g_tsub_sink_cr_rem_dev = nullptr;
static int  g_tsub_sink_cr_rem_armed = 0;
#endif

void transport_substep_kick_inplace_gpu_invalidate(void)
{
    transport_substep_async_drain("tsub_inplace_invalidate");
    g_tsub_inplace_kick_valid = 0;
    g_tsub_inplace_active_n = 0;
    g_tsub_inplace_borrow_dev_csr = 0;
#if defined(TSUB_CR_BIN_KICK_GPU) && defined(SINK_CR_INJECTION_AT_TERMINATION)
    g_tsub_sink_cr_rem_armed = 0;
#endif
    if(g_tsub_inplace_active_device && g_tsub_inplace_active_cap > TSUB_INPLACE_ACTIVE_RETAIN_CAP) {
        gizmo_gpu_free_device(g_tsub_inplace_active_device);
        g_tsub_inplace_active_device = nullptr;
        g_tsub_inplace_active_cap = 0;
    }
#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
    g_tsub_inplace_n_bounds = 0;
    g_tsub_inplace_part_valid = 0;
    g_tsub_inplace_part_epoch = 0;
    if(g_tsub_inplace_part_cap > TSUB_INPLACE_ACTIVE_RETAIN_CAP) {
        if(g_tsub_inplace_exp_rows) {gizmo_gpu_free_device(g_tsub_inplace_exp_rows); g_tsub_inplace_exp_rows = nullptr;}
        if(g_tsub_inplace_int_rows) {gizmo_gpu_free_device(g_tsub_inplace_int_rows); g_tsub_inplace_int_rows = nullptr;}
        g_tsub_inplace_part_cap = 0;
    }
#endif
}

int transport_substep_kick_inplace_gpu_is_valid(void)
{
    return g_tsub_inplace_kick_valid;
}

#ifdef TSUB_CR_BIN_KICK_GPU
struct TransportSubstepCrKickBin {
    struct particle_data *P_d;
    struct gas_cell_data *C_d;
    const int *active_d;
    const int *orig_rows;
    double sub_frac;
    struct transport_level_rows levels_now;
    int use_levels_d;

    KOKKOS_INLINE_FUNCTION
    void operator()(int64_t flat_idx) const
    {
        const int q_idx = (int)(flat_idx / N_CR_PARTICLE_BINS);
        const int k     = (int)(flat_idx - (int64_t)q_idx * N_CR_PARTICLE_BINS);
        const int aa    = orig_rows ? orig_rows[q_idx] : q_idx;
        const int i     = active_d[aa];
        if(P_d[i].Type != 0 || !(P_d[i].Mass > 0)) {return;}
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
        if(C_d[i].Sink_CR_Energy_Available_For_Injection > 0) {return;}
#endif
        const int span = use_levels_d ? transport_level_span_of_row(levels_now, aa) : 1;
        const double sub_dt = get_particle_timestep_in_physical(i, P_d) * sub_frac;
        if(!(sub_dt > 0)) {return;}
        const struct cr_driftkick_cell_precomp pre = CosmicRay_DriftKick_CellPrecomp(i, 0, P_d, C_d);
        for(int s_cov = 0; s_cov < span; s_cov++) {
            CosmicRay_Update_DriftKick_Bin(i, k, sub_dt, 0, pre, P_d, C_d);
            C_d[i].CosmicRayEnergyPred[k] = C_d[i].CosmicRayEnergy[k];
            C_d[i].CosmicRayFluxPred[k] = C_d[i].CosmicRayFlux[k];
        }
    }
};

#if defined(SINK_CR_INJECTION_AT_TERMINATION)
struct TransportSubstepCrKickSinkEpilogue {
    struct particle_data *P_d;
    struct gas_cell_data *C_d;
    const int *active_d;
    const int *orig_rows;
    double sub_frac;
    struct transport_level_rows levels_now;
    int use_levels_d;
    int *rem_flag_d;

    KOKKOS_INLINE_FUNCTION
    void operator()(int q_idx) const
    {
        const int aa = orig_rows ? orig_rows[q_idx] : q_idx;
        const int i = active_d[aa];
        if(P_d[i].Type != 0 || !(P_d[i].Mass > 0)) {return;}
        if(!(C_d[i].Sink_CR_Energy_Available_For_Injection > 0)) {return;}
        const int span = use_levels_d ? transport_level_span_of_row(levels_now, aa) : 1;
        const double sub_dt = get_particle_timestep_in_physical(i, P_d) * sub_frac;
        if(!(sub_dt > 0)) {
            if(rem_flag_d) {*rem_flag_d = 1;}
            return;
        }
        for(int s_cov = 0; s_cov < span; s_cov++) {
            CosmicRay_Update_DriftKick(i, sub_dt, 0, P_d, C_d);
            for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
                C_d[i].CosmicRayEnergyPred[kb] = C_d[i].CosmicRayEnergy[kb];
                C_d[i].CosmicRayFluxPred[kb] = C_d[i].CosmicRayFlux[kb];
            }
        }
        if(rem_flag_d && C_d[i].Sink_CR_Energy_Available_For_Injection > 0) {*rem_flag_d = 1;}
    }
};
#endif

#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
static void transport_substep_cr_inplace_prepare_partition(const int *active_d, int n_act)
{
    g_tsub_inplace_part_valid = 0;
    g_tsub_inplace_part_epoch = 0;
    g_tsub_inplace_n_bounds = 0;
    g_tsub_inplace_has_sink_cr = 1;
    if(!active_d || n_act < 256 || NTask <= 1 || All.Transport_Subcycle_N <= 1
       || N_gas <= 0 || !ghost_refresh_stride_plan_gpu_direct_ready()
       || gizmo_controlled_stop_local_reason() != NULL) {
        return;
    }
    struct CrBoundTable {
        int n = 0;
        int row[TSUB_CR_INPLACE_MAX_BOUNDS] = {};
    } kbounds;
    kbounds.n = transport_subcycle_level_row_bounds(kbounds.row, TSUB_CR_INPLACE_MAX_BOUNDS, n_act);
    if(kbounds.n <= 0 || kbounds.n > TSUB_CR_INPLACE_MAX_BOUNDS) {return;}

    const int n_send_home = ghost_get_send_home_count();
    if(n_send_home <= 0) {
        /* No exported senders on this rank: every active row is interior; zero scan needed. */
        g_tsub_inplace_n_bounds = kbounds.n;
        for(int bk = 0; bk < kbounds.n; ++bk) {
            g_tsub_inplace_bound_rows[bk] = kbounds.row[bk];
            g_tsub_inplace_bound_exp[bk]  = 0;
        }
        g_tsub_inplace_part_epoch = ghost_provenance_epoch();
        g_tsub_inplace_part_valid = 1;
        return;
    }

    int bmp_span = 0;
    const unsigned char *d_send_bmp = ghost_send_home_device_bitmap(N_gas, &bmp_span);
    if(!d_send_bmp || bmp_span <= 0) {return;}
    if(bmp_span > N_gas) {bmp_span = N_gas;}

    constexpr bool pin_ok =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
    const size_t row_b = (size_t)n_act * sizeof(int);
    const size_t meta_len = (size_t)TSUB_CR_INPLACE_MAX_BOUNDS + 1;
    const size_t meta_b = meta_len * sizeof(int);
    const bool need_rows = (!g_tsub_inplace_exp_rows || !g_tsub_inplace_int_rows || g_tsub_inplace_part_cap < n_act);
    const bool need_meta_dev = (!pin_ok && !g_tsub_inplace_part_meta_dev);
    const size_t add_b = (need_rows ? 2ULL * row_b : 0ULL) + (need_meta_dev ? meta_b : 0ULL);
    if(add_b > 0 && !gizmo_device_has_room(add_b, 0.5)) {return;}
    if(need_rows) {
        if(g_tsub_inplace_exp_rows) {gizmo_gpu_free_device(g_tsub_inplace_exp_rows); g_tsub_inplace_exp_rows = nullptr;}
        if(g_tsub_inplace_int_rows) {gizmo_gpu_free_device(g_tsub_inplace_int_rows); g_tsub_inplace_int_rows = nullptr;}
        g_tsub_inplace_part_cap = 0;
        g_tsub_inplace_exp_rows = (int *)gizmo_gpu_alloc_device(row_b, "tsub_cr_inplace_exp_rows");
        g_tsub_inplace_int_rows = (int *)gizmo_gpu_alloc_device(row_b, "tsub_cr_inplace_int_rows");
        if(!g_tsub_inplace_exp_rows || !g_tsub_inplace_int_rows) {
            if(g_tsub_inplace_exp_rows) {gizmo_gpu_free_device(g_tsub_inplace_exp_rows); g_tsub_inplace_exp_rows = nullptr;}
            if(g_tsub_inplace_int_rows) {gizmo_gpu_free_device(g_tsub_inplace_int_rows); g_tsub_inplace_int_rows = nullptr;}
            return;
        }
        g_tsub_inplace_part_cap = n_act;
    }
    if(need_meta_dev) {
        g_tsub_inplace_part_meta_dev = (int *)gizmo_gpu_alloc_device(meta_b, "tsub_cr_inplace_part_meta");
        if(!g_tsub_inplace_part_meta_dev) {return;}
    }
    if(!g_tsub_inplace_part_meta_pin) {
        g_tsub_inplace_part_meta_pin = (int *)gizmo_gpu_alloc_pinned_host(meta_b, "tsub_cr_inplace_part_meta_pin");
        if(!g_tsub_inplace_part_meta_pin) {return;}
    }

    Kokkos::DefaultExecutionSpace exec;
    int *d_exp = g_tsub_inplace_exp_rows;
    int *d_int = g_tsub_inplace_int_rows;
    int *d_meta = pin_ok ? g_tsub_inplace_part_meta_pin : g_tsub_inplace_part_meta_dev;
#ifdef SINK_CR_INJECTION_AT_TERMINATION
    const struct gas_cell_data *C_d = CellP;
    const int n_gas = N_gas;
#endif
    using DevInt = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using PinInt = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    int part_err = 0;
    try {
        if constexpr (pin_ok) {
            memset(g_tsub_inplace_part_meta_pin, 0, meta_b);
        } else {
            Kokkos::deep_copy(exec, DevInt(d_meta, meta_len), 0);
        }
        Kokkos::parallel_scan("tsub_cr_inplace_part_dev",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_act),
            KOKKOS_LAMBDA(const int aa, uint64_t &running, const bool final) {
                const int i = active_d[aa];
                const uint64_t is_e = (i >= 0 && i < bmp_span && d_send_bmp[i] != 0) ? 1ULL : 0ULL;
#ifdef SINK_CR_INJECTION_AT_TERMINATION
                const uint64_t is_sink = (i >= 0 && i < n_gas && C_d[i].Sink_CR_Energy_Available_For_Injection > 0) ? 1ULL : 0ULL;
#else
                const uint64_t is_sink = 0ULL;
#endif
                const uint64_t inc = is_e | (is_sink << 32);
                if(final) {
                    const int w = (int)(running & 0xffffffffULL);
                    const uint64_t total_after = running + inc;
                    const int w_after = (int)(total_after & 0xffffffffULL);
                    if(is_e) {d_exp[w] = aa;}
                    else     {d_int[aa - w] = aa;}
                    for(int bk = 0; bk < kbounds.n; ++bk) {
                        if(aa + 1 == kbounds.row[bk]) {d_meta[bk] = w_after;}
                    }
                    if(aa + 1 == n_act) {
                        d_meta[TSUB_CR_INPLACE_MAX_BOUNDS] = ((total_after >> 32) != 0ULL) ? 1 : 0;
                    }
                }
                running += inc;
            });
        if constexpr (!pin_ok) {
            Kokkos::deep_copy(exec,
                PinInt(g_tsub_inplace_part_meta_pin, meta_len),
                DevInt(d_meta, meta_len));
        }
        exec.fence("tsub_cr_inplace_part_fence");
        transport_substep_async_note_fenced();
        if(gizmo_gpu_check_last_error("tsub_cr_inplace_part_dev", n_act, 0) != 0) {part_err = 1;}
    } catch(...) {
        part_err = 1;
    }
    if(part_err) {
        try { exec.fence("tsub_cr_inplace_part_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_substep_cr_inplace_prepare_partition: recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        transport_substep_async_note_fenced();
        gizmo_request_controlled_stop(90009001, "transport_substep_cr_inplace_prepare_partition: kernel failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return;
    }

    g_tsub_inplace_n_bounds = kbounds.n;
    for(int bk = 0; bk < kbounds.n; ++bk) {
        g_tsub_inplace_bound_rows[bk] = kbounds.row[bk];
        g_tsub_inplace_bound_exp[bk]  = g_tsub_inplace_part_meta_pin[bk];
    }
    g_tsub_inplace_part_epoch = ghost_provenance_epoch();
    g_tsub_inplace_has_sink_cr = (g_tsub_inplace_part_meta_pin[TSUB_CR_INPLACE_MAX_BOUNDS] != 0) ? 1 : 0;
    g_tsub_inplace_part_valid = 1;
}
#endif
#endif /* TSUB_CR_BIN_KICK_GPU */
#if defined(TSUB_CR_GPU_PIPELINE_ELIGIBLE) && !defined(TSUB_CR_BIN_KICK_GPU)
static_assert(false, "TSUB_CR_GPU_PIPELINE_ELIGIBLE requires TSUB_CR_BIN_KICK_GPU");
#endif

int transport_substep_kick_inplace_gpu_prepare(const int *active, int n_act, int force_gpu_backend, int can_borrow_dev_csr)
{
    g_tsub_inplace_kick_valid = 0;
    g_tsub_inplace_active_n = 0;
    g_tsub_inplace_borrow_dev_csr = 0;
#if defined(TSUB_CR_BIN_KICK_GPU) && defined(SINK_CR_INJECTION_AT_TERMINATION)
    g_tsub_sink_cr_rem_armed = 0;
#endif
#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
    g_tsub_inplace_part_valid = 0;
    g_tsub_inplace_has_sink_cr = 1;
    g_tsub_inplace_part_epoch = 0;
    g_tsub_inplace_n_bounds = 0;
#endif
    if(force_gpu_backend < 0) {return 0;}
    const bool offload_ok = (force_gpu_backend > 0)
        ? (All.GPUParticleLoopOffloadMinCount != INT_MAX)
        : ((!gizmo_gpu_memory_is_host_coherent() ? (n_act >= 256) : true)
           && gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_act));
    if(n_act <= 0 || !offload_ok
       || !gizmo_particle_storage_device_reads_in_place()
       || gizmo_particle_storage_is_host_resident()
       || gizmo_gpu_default_space_is_host()
       || hydro_substep_dev_cache_is_cells_active()) {return 0;}
    if(can_borrow_dev_csr) {
        int csr_rows = 0;
        int *dev_active = nullptr;
        hydro_substep_dev_cache_get_kick_views(&csr_rows, &dev_active, nullptr, nullptr,
                                               nullptr, nullptr, nullptr, nullptr);
        if(dev_active && csr_rows == n_act) {
            /* hydro_substep_dev_cache_acquire() populates dev_active after transport_level_assign()
             * sorts gizmo_sym_active_indices (or directly from the borrowed native CSR on one-round
             * steps without host-row download), so dev_active matches row order exactly.
             * Resolve the live pointer at each launch so any direct CSR release can never dangle. */
            g_tsub_inplace_borrow_dev_csr = 1;
            g_tsub_inplace_active_n = n_act;
            g_tsub_inplace_kick_valid = 1;
#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
            transport_substep_cr_inplace_prepare_partition(dev_active, n_act);
#endif
            return 1;
        }
    }
    const bool copy_from_dev_csr = (!active && can_borrow_dev_csr
        && gizmo_sym_neighbor_list_device.d_active
        && gizmo_sym_neighbor_list_device.num_active == n_act);
    if(!active && !copy_from_dev_csr) {return 0;}
    if(n_act > g_tsub_inplace_active_cap) {
        int *next = (int *) gizmo_gpu_alloc_device((size_t)n_act * sizeof(int), "tsub_inplace_active");
        if(!next) {return 0;}
        if(g_tsub_inplace_active_device) {gizmo_gpu_free_device(g_tsub_inplace_active_device);}
        g_tsub_inplace_active_device = next;
        g_tsub_inplace_active_cap = n_act;
    }
    if(copy_from_dev_csr) {
        try {
            Kokkos::DefaultExecutionSpace exec;
            Kokkos::deep_copy(exec,
                Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_tsub_inplace_active_device, (size_t)n_act),
                Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(gizmo_sym_neighbor_list_device.d_active, (size_t)n_act));
        } catch(...) {return 0;}
    } else {
        /* The host list is reused and transport_level_sort_rows may permute it in
         * place between macro-steps; prepare() is called once at sub-step 0 (or after
         * a mid-subcycle rebuild), so this is one H2D copy when CSR borrow is unavailable. */
        if(!gizmo_gpu_copy_to_device_staged(g_tsub_inplace_active_device, active, (size_t)n_act * sizeof(int))) {return 0;}
    }
    g_tsub_inplace_active_n = n_act;
    g_tsub_inplace_kick_valid = 1;
#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
    transport_substep_cr_inplace_prepare_partition(g_tsub_inplace_active_device, n_act);
#endif
    return 1;
}

int transport_subcycle_kick_inplace_gpu(int n_act, double sub_frac, struct transport_level_rows levels_now, int use_levels, int force_gpu_backend,
                                        int async_next_class, size_t async_rb)
{
    if(force_gpu_backend < 0) {return 0;}
    if(!g_tsub_inplace_kick_valid || n_act <= 0 || n_act > g_tsub_inplace_active_n
       || hydro_substep_dev_cache_is_cells_active()) {return 0;}
    const int *active_d = nullptr;
    if(g_tsub_inplace_borrow_dev_csr) {
        int csr_rows = 0;
        int *dev_active = nullptr;
        hydro_substep_dev_cache_get_kick_views(&csr_rows, &dev_active, nullptr, nullptr,
                                               nullptr, nullptr, nullptr, nullptr);
        if(!dev_active || csr_rows != g_tsub_inplace_active_n) {return 0;}
        active_d = dev_active;
    } else {
        if(!g_tsub_inplace_active_device || n_act > g_tsub_inplace_active_cap) {return 0;}
        active_d = g_tsub_inplace_active_device;
    }
    const bool offload_ok = (force_gpu_backend > 0)
        ? (All.GPUParticleLoopOffloadMinCount != INT_MAX)
        : ((!gizmo_gpu_memory_is_host_coherent() ? (n_act >= 256) : true)
           && gizmo_gpu_offload_takes(GPU_OFFLOAD_PARTICLE_LOOP, n_act));
    if(!offload_ok
       || !gizmo_particle_storage_device_reads_in_place() || gizmo_particle_storage_is_host_resident()
       || gizmo_gpu_default_space_is_host()) {return 0;}
    GIZMO_GPU_ENSURE_ALL_FRESH();
    struct particle_data *P_d = P;
    struct gas_cell_data *C_d = CellP;
    const int use_levels_d = use_levels;
    Kokkos::DefaultExecutionSpace exec;
    try {
#ifdef TSUB_CR_BIN_KICK_GPU
#ifdef KOKKOS_ENABLE_HIP
        using CrKickBinPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>, Kokkos::LaunchBounds<64, 1>>;
        using CrKickSinkPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 1>>;
#else
        using CrKickBinPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<int64_t>>;
        using CrKickSinkPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
#endif
        auto launch_cr_slice = [&](const char *bin_lbl, const char *sink_lbl, int count, const int *orig_rows_d) {
            if(count <= 0) {return;}
            const TransportSubstepCrKickBin cr_kick_body{P_d, C_d, active_d, orig_rows_d, sub_frac, levels_now, use_levels_d};
            Kokkos::parallel_for(bin_lbl, CrKickBinPolicy(exec, 0, (int64_t)count * N_CR_PARTICLE_BINS), cr_kick_body);
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
            const bool run_sink_epilogue =
                (transport_substep_get_sink_cr_injection_pending() != 0)
#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
                && (!g_tsub_inplace_part_valid || g_tsub_inplace_has_sink_cr != 0)
#endif
                ;
            /* Exact post-fullstep reservoir proof (zero blind clears): on a full-step final
             * non-split launch covering all active gas cells, arm rem_flag_d so the epilogue
             * proves whether any cell still holds Sink_CR_Energy_Available_For_Injection > 0
             * (wind cells keep reservoir energy until vmag drops below termination threshold). */
            const bool arm_fullstep_clear = (Flag_FullStep && async_next_class < 0
                                             && orig_rows_d == nullptr && count == g_tsub_inplace_active_n);
            if(run_sink_epilogue) {
                int *rem_flag_d = nullptr;
                if(arm_fullstep_clear) {
                    constexpr bool pin_rem_ok =
                        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
                    if(!g_tsub_sink_cr_rem_pin) {
                        g_tsub_sink_cr_rem_pin = (int *)gizmo_gpu_alloc_pinned_host(sizeof(int), "tsub_sink_cr_rem_pin");
                    }
                    if constexpr (!pin_rem_ok) {
                        if(!g_tsub_sink_cr_rem_dev) {
                            g_tsub_sink_cr_rem_dev = (int *)gizmo_gpu_alloc_device(sizeof(int), "tsub_sink_cr_rem_dev");
                        }
                    }
                    if(g_tsub_sink_cr_rem_pin && (pin_rem_ok || g_tsub_sink_cr_rem_dev)) {
                        *g_tsub_sink_cr_rem_pin = 0;
                        if constexpr (pin_rem_ok) {
                            rem_flag_d = g_tsub_sink_cr_rem_pin;
                        } else {
                            using DevI = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                            Kokkos::deep_copy(exec, DevI(g_tsub_sink_cr_rem_dev, 1), 0);
                            rem_flag_d = g_tsub_sink_cr_rem_dev;
                        }
                        g_tsub_sink_cr_rem_armed = 1;
                    }
                }
                const TransportSubstepCrKickSinkEpilogue sink_epilogue{P_d, C_d, active_d, orig_rows_d, sub_frac, levels_now, use_levels_d, rem_flag_d};
                Kokkos::parallel_for(sink_lbl, CrKickSinkPolicy(exec, 0, count), sink_epilogue);
                if(rem_flag_d) {
                    constexpr bool pin_rem_ok =
                        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
                    if constexpr (!pin_rem_ok) {
                        using DevI = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        using PinI = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                        Kokkos::deep_copy(exec, PinI(g_tsub_sink_cr_rem_pin, 1), DevI(g_tsub_sink_cr_rem_dev, 1));
                    }
                }
            } else if(arm_fullstep_clear && transport_substep_get_sink_cr_injection_pending() != 0) {
                /* Part scan already proved 0 active cells had reservoir energy on this full step. */
                g_tsub_sink_cr_rem_armed = 2;
            }
#else
            (void)sink_lbl;
#endif
        };

#ifdef TSUB_CR_INPLACE_ASYNC_OVERLAP
        if(async_next_class >= 0 && async_rb > 0 && use_levels && NTask > 1
           && g_tsub_inplace_part_valid && g_tsub_inplace_part_epoch == ghost_provenance_epoch()
           && ghost_refresh_stride_plan_gpu_direct_ready()
           && transport_substep_generic_ghost_pack_device_enqueue(nullptr, nullptr, 0, async_rb) == 1
           && gizmo_controlled_stop_local_reason() == NULL) {
            int n_exp_now = -1;
            for(int bk = 0; bk < g_tsub_inplace_n_bounds; ++bk) {
                if(g_tsub_inplace_bound_rows[bk] == n_act) {
                    n_exp_now = g_tsub_inplace_bound_exp[bk];
                    break;
                }
            }
            const int n_int_now = (n_exp_now >= 0 && n_exp_now <= n_act) ? (n_act - n_exp_now) : -1;
            if(n_int_now > 0) {
                const int *d_send_slots = nullptr;
                char *d_send_buf = nullptr;
                int tot_send = 0;
                if(ghost_refresh_stride_plan_async_prepare_send(async_next_class, async_rb,
                                                                &d_send_slots, &d_send_buf, &tot_send)) {
                    int ov_err = 0;
                    try {
                        if(n_exp_now > 0) {
                            launch_cr_slice("transport_substep_inplace_kick_cr_bin_exp",
                                            "transport_substep_inplace_kick_cr_sink_exp",
                                            n_exp_now, g_tsub_inplace_exp_rows);
                        }
                        if(tot_send > 0) {
                            if(transport_substep_generic_ghost_pack_device_enqueue(d_send_slots, d_send_buf, tot_send, async_rb) != 1) {
                                ov_err = 1;
                            } else {
                                (void)ghost_refresh_stride_plan_async_stage_send_enqueue(async_next_class, async_rb);
                            }
                        }
                        if(!ov_err) {
                            exec.fence("tsub_cr_inplace_halo_fence");
                            transport_substep_async_note_fenced();
                            if(gizmo_gpu_check_last_error("tsub_cr_inplace_halo", n_exp_now, 0) != 0) {ov_err = 1;}
                        }
                    } catch(...) {
                        ov_err = 1;
                    }
                    if(ov_err) {
                        try { exec.fence("tsub_cr_inplace_halo_recover"); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "transport_subcycle_kick_inplace_gpu: overlap halo recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        transport_substep_async_note_fenced();
                        if(gizmo_controlled_stop_local_reason() == NULL) {
                            gizmo_request_controlled_stop(90009001,
                                "transport_subcycle_kick_inplace_gpu: overlap halo kick/pack failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        (void)ghost_refresh_stride_plan_begin_async(async_next_class, async_rb, /*local_aborted=*/1);
                        return 1;
                    }
                    (void)ghost_refresh_stride_plan_begin_async(async_next_class, async_rb, /*local_aborted=*/0);
                    /* When n_exp_now == 0, every active row is interior (contiguous 0..n_act),
                     * so pass orig_rows = nullptr to skip indirection entirely. */
                    const int *int_rows_ptr = (n_exp_now > 0) ? g_tsub_inplace_int_rows : nullptr;
                    launch_cr_slice("transport_substep_inplace_kick_cr_bin_int",
                                    "transport_substep_inplace_kick_cr_sink_int",
                                    n_int_now, int_rows_ptr);
                    ghost_refresh_stride_plan_progress_async();
                    (void)transport_substep_check_launch_error_unfenced("transport_substep_inplace_kick_int", n_int_now);
                    transport_substep_async_note_pending();
                    return 1;
                }
            }
        }
#else
        (void)async_next_class;
        (void)async_rb;
#endif
        launch_cr_slice("transport_substep_inplace_kick_cr_bin",
                        "transport_substep_inplace_kick_cr_sink",
                        n_act, nullptr);
#else
        (void)async_next_class;
        (void)async_rb;
#ifdef KOKKOS_ENABLE_HIP
        using InplaceKickPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 2>>;
#else
        using InplaceKickPolicy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>;
#endif
        Kokkos::parallel_for("transport_substep_inplace_kick", InplaceKickPolicy(exec, 0, n_act),
            KOKKOS_LAMBDA(const int aa) {
                const int i = active_d[aa];
                if(P_d[i].Type != 0 || !(P_d[i].Mass > 0)) {return;}
                const int span = use_levels_d ? transport_level_span_of_row(levels_now, aa) : 1;
                const double sub_dt = get_particle_timestep_in_physical(i, P_d) * sub_frac;
                if(!(sub_dt > 0)) {return;}
#ifdef RADTRANSFER
#if defined(RT_INFRARED) && !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
                C_d[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = rt_update_driftkick_and_ir_kappa(i, sub_dt * span, P_d, C_d);
                rt_eddington_update_calculation(i, P_d, C_d);
#else
                rt_update_driftkick(i, sub_dt * span, 0, P_d, C_d);
                rt_eddington_update_calculation(i, P_d, C_d);
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {C_d[i].Rad_Kappa[kf] = rt_kappa(i, kf, P_d, C_d);}
#endif
#endif
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    C_d[i].Rad_E_gamma_Pred[kf] = C_d[i].Rad_E_gamma[kf];
#ifdef RT_EVOLVE_FLUX
                    C_d[i].Rad_Flux_Pred[kf] = C_d[i].Rad_Flux[kf];
#endif
#ifdef RT_EVOLVE_INTENSITIES
                    for(int ka = 0; ka < N_RT_INTENSITY_BINS; ka++) {
                        C_d[i].Rad_Intensity_Pred[kf][ka] = C_d[i].Rad_Intensity[kf][ka];
                    }
#endif
                }
#endif
#ifdef COSMIC_RAY_FLUID
                for(int s_cov = 0; s_cov < span; s_cov++) {
                    CosmicRay_Update_DriftKick(i, sub_dt, 0, P_d, C_d);
                    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
                        C_d[i].CosmicRayEnergyPred[kb] = C_d[i].CosmicRayEnergy[kb];
                        C_d[i].CosmicRayFluxPred[kb] = C_d[i].CosmicRayFlux[kb];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
                        for(int kAlf = 0; kAlf < 2; kAlf++) {
                            C_d[i].CosmicRayAlfvenEnergyPred[kb][kAlf] = C_d[i].CosmicRayAlfvenEnergy[kb][kAlf];
                        }
#endif
                    }
                }
#endif
            });
#endif
        const bool kick_needs_host_shadow =
#if defined(RADTRANSFER) && (defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE))
            (host_walk_shadow_is_populated() != 0);
#else
            false;
#endif
        if(!kick_needs_host_shadow) {
            (void)transport_substep_check_launch_error_unfenced("transport_substep_inplace_kick", n_act);
            transport_substep_async_note_pending();
        } else {
            exec.fence("transport_substep_inplace_kick_fence");
            transport_substep_async_note_fenced();
            if(gizmo_gpu_check_last_error("transport_substep_inplace_kick", n_act, 0) != 0) {
                gizmo_request_controlled_stop(90009001, "transport_subcycle_kick_inplace_gpu: post-launch GPU error", __FILE__, __LINE__, __FUNCTION__);
            }
        }
    } catch(...) {
        try { Kokkos::fence("transport_substep_inplace_kick_recover"); }
        catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "transport_subcycle_kick_inplace_gpu: recovery fence failed", __FILE__, __LINE__, __FUNCTION__);
        }
        transport_substep_async_note_fenced();
        gizmo_request_controlled_stop(90009001, "transport_subcycle_kick_inplace_gpu: kernel failed", __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
    return 1;
}

void transport_substep_cr_sink_finish_fullstep_check(void)
{
#if defined(TSUB_CR_BIN_KICK_GPU) && defined(SINK_CR_INJECTION_AT_TERMINATION)
    const int armed = g_tsub_sink_cr_rem_armed;
    g_tsub_sink_cr_rem_armed = 0;
    if(armed == 2) {
        transport_substep_set_sink_cr_injection_pending(0);
    } else if(armed == 1 && g_tsub_sink_cr_rem_pin) {
        transport_substep_set_sink_cr_injection_pending((*g_tsub_sink_cr_rem_pin != 0) ? 1 : 0);
    }
#endif
}
#endif
#if defined(TSUB_RT_GPU_PIPELINE_ELIGIBLE) && !defined(TRANSPORT_SUBSTEP_KICK_INPLACE_GPU)
static_assert(false, "TSUB_RT_GPU_PIPELINE_ELIGIBLE requires TRANSPORT_SUBSTEP_KICK_INPLACE_GPU");
#endif

void transport_subcycle_inplace_kick_gpu_buffers_release(void)
{
#ifdef TRANSPORT_SUBSTEP_KICK_INPLACE_GPU
    transport_substep_kick_inplace_gpu_release();
#endif
}

#ifdef TRANSPORT_SUBSTEP_KICK_COMPACT_HBM
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) \
    && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#define TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
/* The fused CAAR kick meets the three-wave resource gate. GMC retains its
 * separate wire gather because its kick exceeds the register limit. */
#ifdef FIF_CAAR_RESOLUTION_LEVEL
#define TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
#endif
#endif
#if (defined(RT_M1) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && !defined(RT_OTVET)) || defined(RT_OTVET)
#define TSUB_KICK_TRACK_ET 1
#else
#define TSUB_KICK_TRACK_ET 0
#endif

/* Every scalar plane occupies a multiple of 128 B. HIP/CUDA device allocation
 * bases are 128 B aligned. Keep natural type alignment for host staging copies. */
static constexpr int kick_tile_shift = 7;
static constexpr int kick_tile_rows = 1 << kick_tile_shift;
static constexpr int kick_tile_mask = kick_tile_rows - 1;
static_assert(RT_FREQ_BIN_INFRARED == N_RT_FREQ_BINS - 1, "IR is the final kick band");

static constexpr size_t kick_tile_count(int rows)
{
    return ((size_t)rows + kick_tile_mask) >> kick_tile_shift;
}

template<typename T>
struct kick_vec_planes {
    T component[3][kick_tile_rows];

    KOKKOS_INLINE_FUNCTION Vec3<T> load(int lane) const
    {
        return {component[0][lane], component[1][lane], component[2][lane]};
    }
    KOKKOS_INLINE_FUNCTION void store(int lane, const Vec3<T> &value)
    {
        for(int k = 0; k < 3; k++) {component[k][lane] = value[k];}
    }
};

#if TSUB_KICK_TRACK_ET
struct kick_et_planes {
    MyFloat component[6][kick_tile_rows];

    KOKKOS_INLINE_FUNCTION SymmetricTensor2<MyFloat> load(int lane) const
    {
        return {{component[0][lane], component[1][lane], component[2][lane],
                 component[3][lane], component[4][lane], component[5][lane]}};
    }
    KOKKOS_INLINE_FUNCTION void store(int lane, const SymmetricTensor2<MyFloat> &value)
    {
        for(int k = 0; k < 6; k++) {component[k][lane] = value.data[k];}
    }
};
#endif

/* The four optional dynamic dust bands form one contiguous range in the
 * frequency enum. Remove that range and the final IR band from fixed storage. */
#define TSUB_KICK_FIXED_BANDS (RT_FREQ_BIN_INFRARED - (RT_FREQ_BIN_OPTICAL_NIR - RT_FREQ_BIN_HARD_XRAY))

#if TSUB_KICK_FIXED_BANDS > 0
static KOKKOS_INLINE_FUNCTION int kick_fixed_band_slot(int bin)
{
    if(bin <= RT_FREQ_BIN_HARD_XRAY) {return bin;}
    if(bin <= RT_FREQ_BIN_OPTICAL_NIR || bin == RT_FREQ_BIN_INFRARED) {return -1;}
    return bin - (RT_FREQ_BIN_OPTICAL_NIR - RT_FREQ_BIN_HARD_XRAY);
}
#endif

struct kick_ir_gas_planes {
    double Zfac[kick_tile_rows];
    double zmetals[kick_tile_rows];
    double x_elec[kick_tile_rows];
    double f_neutral_approx[kick_tile_rows];
    double sqrt_Tgas[kick_tile_rows];
    double rho_cgs[kick_tile_rows];
    double k_electron_T_denom[kick_tile_rows];
    double k_mol_scale[kick_tile_rows];
#ifdef COOLING
    double x_Hminus[kick_tile_rows];
    double hminus_ff_poly[kick_tile_rows];
#else
    double hminus_prefac[kick_tile_rows];
#endif

    KOKKOS_INLINE_FUNCTION rt_ir_gas_cell_state load(int lane) const
    {
        rt_ir_gas_cell_state value;
        value.Zfac = Zfac[lane];
        value.zmetals = zmetals[lane];
        value.x_elec = x_elec[lane];
        value.f_neutral_approx = f_neutral_approx[lane];
        value.sqrt_Tgas = sqrt_Tgas[lane];
        value.rho_cgs = rho_cgs[lane];
        value.k_electron_T_denom = k_electron_T_denom[lane];
        value.k_mol_scale = k_mol_scale[lane];
        value.Tgas = 0.0; /* Used only by rt_ir_gas_cell_state_init_vals. */
#ifdef COOLING
        value.x_Hminus = x_Hminus[lane];
        value.hminus_ff_poly = hminus_ff_poly[lane];
#else
        value.hminus_prefac = hminus_prefac[lane];
#endif
        return value;
    }
    KOKKOS_INLINE_FUNCTION void store(int lane, const rt_ir_gas_cell_state &value)
    {
        Zfac[lane] = value.Zfac;
        zmetals[lane] = value.zmetals;
        x_elec[lane] = value.x_elec;
        f_neutral_approx[lane] = value.f_neutral_approx;
        sqrt_Tgas[lane] = value.sqrt_Tgas;
        rho_cgs[lane] = value.rho_cgs;
        k_electron_T_denom[lane] = value.k_electron_T_denom;
        k_mol_scale[lane] = value.k_mol_scale;
#ifdef COOLING
        x_Hminus[lane] = value.x_Hminus;
        hminus_ff_poly[lane] = value.hminus_ff_poly;
#else
        hminus_prefac[lane] = value.hminus_prefac;
#endif
    }
};

#ifdef COOLING
struct kick_dust_planes {
    double fac_emission[kick_tile_rows];
    double Zfac[kick_tile_rows];
    double gdh_prefac[kick_tile_rows];
    double gdh_sputter[kick_tile_rows];

    KOKKOS_INLINE_FUNCTION dust_dEdt_context load(int lane) const
    {
        dust_dEdt_context value;
        value.fac_emission = fac_emission[lane];
        value.Zfac = Zfac[lane];
        value.gdh_prefac = gdh_prefac[lane];
        value.gdh_sputter = gdh_sputter[lane];
#if !defined(RT_INFRARED)
        value.column = 0.0;
#endif
        return value;
    }
    KOKKOS_INLINE_FUNCTION void store(int lane, const dust_dEdt_context &value)
    {
        fac_emission[lane] = value.fac_emission;
        Zfac[lane] = value.Zfac;
        gdh_prefac[lane] = value.gdh_prefac;
        gdh_sputter[lane] = value.gdh_sputter;
    }
};
#endif

struct transport_substep_kick_static_tile {
    int cell_idx[kick_tile_rows];
    int exp_slot[kick_tile_rows]; /* -1 if not exported to MPI ghosts; else [0, n_exp) slot in g_kick_dev_exp_buf */
    int out_row[kick_tile_rows];  /* CSR active-row index aa into g_substep_dev_out[] (-1 on padding lanes) */
    double Mass[kick_tile_rows];
#if TSUB_KICK_TRACK_ET
    double Density[kick_tile_rows];
#endif
    double dt_phys[kick_tile_rows];
    double dt_nom[kick_tile_rows];
    double vol_inv_phys[kick_tile_rows];
    double rho_phys[kick_tile_rows];
    double T_gas[kick_tile_rows];
    double nonir_Zfac[kick_tile_rows];
    double nonir_kappa_HHe[kick_tile_rows];
    kick_ir_gas_planes ir_gas_st;
#ifdef COOLING
    kick_dust_planes dedt_ctx;
#endif
#if TSUB_KICK_FIXED_BANDS > 0
    double a0_abs_fixed[TSUB_KICK_FIXED_BANDS][kick_tile_rows];
    double fixed_eabs_nom[TSUB_KICK_FIXED_BANDS][kick_tile_rows];
    double fixed_slab_nom[TSUB_KICK_FIXED_BANDS][kick_tile_rows];
#endif
    MyFloat Rad_Je[N_RT_FREQ_BINS][kick_tile_rows];
#if RT_FREQ_BIN_INFRARED > 0
    MyFloat Rad_Kappa_static[RT_FREQ_BIN_INFRARED][kick_tile_rows];
    double nonir_f00_nom[RT_FREQ_BIN_INFRARED][kick_tile_rows];
    double nonir_f11_nom[RT_FREQ_BIN_INFRARED][kick_tile_rows];
#endif
#ifdef RT_RAD_PRESSURE_FORCES
    MyFloat Dt_Rad_E_gamma_Work[N_RT_FREQ_BINS][kick_tile_rows];
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    kick_vec_planes<MyDouble> Grad_Rad_E_ET[N_RT_FREQ_BINS];
#endif
#ifdef RT_COMOVING
#if TSUB_KICK_TRACK_ET
    kick_vec_planes<MyDouble> GradV[3];
#else
    double et_iso_gradv[kick_tile_rows];
#endif
#endif
#ifdef RT_ISRF_BACKGROUND
    kick_vec_planes<MyDouble> Pos;
#endif
};

struct transport_substep_kick_dyn_tile {
    MyFloat Rad_E_gamma[N_RT_FREQ_BINS][kick_tile_rows];
    kick_vec_planes<MyFloat> Rad_Flux[N_RT_FREQ_BINS];
#if TSUB_KICK_TRACK_ET
    kick_et_planes ET[N_RT_FREQ_BINS];
#endif
    MyFloat Rad_Kappa_IR[kick_tile_rows];
    MyFloat Radiation_Temperature[kick_tile_rows];
    MyFloat Dust_Temperature[kick_tile_rows];
    kick_vec_planes<MyDouble> Vel;
    kick_vec_planes<MyDouble> dp;
#ifdef COOLING
    MyDouble InternalEnergy_FromIR_Pending[kick_tile_rows];
#endif
    MyFloat Last_Dt_Rad_E_gamma[N_RT_FREQ_BINS][kick_tile_rows];
    MyFloat Last_Dt_Rad_E_gamma_T_weighted_IR[kick_tile_rows];
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
    uint16_t kick_excess_evals[kick_tile_rows];
    uint8_t  kick_sub_count[kick_tile_rows];
#endif
};

/* Device-only cross-substep IR opacity cache keyed on stored MyFloat temperatures
 * (bit-exact skip of substep Call #1; initialized on device every prepare and never
 * transferred over PCIe/IF on H2D prepare or D2H flush). */
struct transport_substep_kick_ir_cache_tile {
    MyFloat cached_ir_tdust[kick_tile_rows];
    MyFloat cached_ir_trad[kick_tile_rows];
    double  cached_ir_ktot[kick_tile_rows];
    double  cached_ir_kd_abs[kick_tile_rows];
    double  cached_ir_kg_abs[kick_tile_rows];
};

KOKKOS_INLINE_FUNCTION void tsub_kick_init_static_band_invariants(
    struct transport_substep_kick_static_tile &ks, int lane, int aa,
    bool has_levels, const struct transport_level_rows &levels, double sub_frac,
    double rho_phys, double cell_mass)
{
    int nom_span = 1;
    if(has_levels && levels.n_classes > 0) {
        int c_lvl = 0;
        while(c_lvl < levels.n_classes - 1 && aa >= levels.row_end[c_lvl]) {c_lvl++;}
        nom_span = 1 << c_lvl;
    }
    const double dt_nom = ks.dt_phys[lane] * sub_frac * (double)nom_span;
    ks.dt_nom[lane] = dt_nom;
#if RT_FREQ_BIN_INFRARED > 0
    for(int kf = 0; kf < RT_FREQ_BIN_INFRARED; ++kf) {
        const double teqm_inv = (double)ks.Rad_Kappa_static[kf][lane] * rho_phys * C_LIGHT_CODE_REDUCED + MIN_REAL_NUMBER;
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
        const double gfac = (cell_mass / rho_phys) * (C_LIGHT_CODE_REDUCED * C_LIGHT_CODE_REDUCED / teqm_inv) * All.cf_a3inv / All.cf_atime;
        ks.Grad_Rad_E_ET[kf].component[0][lane] *= gfac;
        ks.Grad_Rad_E_ET[kf].component[1][lane] *= gfac;
        ks.Grad_Rad_E_ET[kf].component[2][lane] *= gfac;
#else
        (void)cell_mass;
#endif
        const double tau = dt_nom * teqm_inv;
        if(tau > 0. && isfinite(tau)) {
            double f00, f11;
            if(tau <= 0.04) {
                f11 = tau - 0.5 * tau * tau + tau * tau * tau / 6.;
                f00 = 1. - f11;
            } else {
                f00 = rt_dust_exp(-tau);
                f11 = 1. - f00;
            }
            if(!isfinite(f00) || !isfinite(f11)) {f00 = 1.; f11 = 0.;}
            if(tau >= 20.) {f00 = DMAX(0., DMIN(1.e-11, f00)); f11 = 1. - f00;}
            ks.nonir_f00_nom[kf][lane] = f00;
            ks.nonir_f11_nom[kf][lane] = f11;
        } else {
            ks.nonir_f00_nom[kf][lane] = 1.0;
            ks.nonir_f11_nom[kf][lane] = -1.0;
        }
    }
#else
    (void)rho_phys; (void)cell_mass;
#endif
#if TSUB_KICK_FIXED_BANDS > 0
    for(int fs = 0; fs < TSUB_KICK_FIXED_BANDS; ++fs) {
        double a0_abs = ks.a0_abs_fixed[fs][lane];
        if(dt_nom > 0. && fabs(a0_abs) * dt_nom > 50.) {a0_abs *= 50. / (fabs(a0_abs) * dt_nom);}
        const double abs_0 = DMAX(0., fabs(a0_abs) * dt_nom);
        double slabfac, e_abs_0;
        if((dt_nom <= 0.) || (a0_abs >= 0.) || (abs_0 <= 0.)) {slabfac = e_abs_0 = 1.;}
        else if(abs_0 < 1.e-5) {slabfac = 1. - 0.5 * abs_0; e_abs_0 = 1. - abs_0;}
        else if(abs_0 > 100.)  {slabfac = 1. / abs_0; e_abs_0 = 0.;}
        else {
            slabfac = slab_averaging_function(abs_0);
            e_abs_0 = rt_dust_exp(-abs_0);
        }
        ks.fixed_eabs_nom[fs][lane] = e_abs_0;
        ks.fixed_slab_nom[fs][lane] = slabfac;
    }
#endif
}

static_assert(sizeof(transport_substep_kick_static_tile) % 128 == 0
              && sizeof(transport_substep_kick_dyn_tile) % 128 == 0
              && sizeof(transport_substep_kick_ir_cache_tile) % 128 == 0,
              "Kick tile stride must preserve device plane alignment");

/* transport_substep_kick_ghost_export is defined in hydro/hydro_pair_types.h (SSOT). */

/* Raw host-gather payload uploaded in <= 8 MiB chunks and expanded on GPU by
 * tsub_kick_init_gpu into g_kick_dev_{static,dyn,ir_cache}, reading Density,
 * dt_phys, Rad_Kappa[], and Radiation_Temperature directly from g_substep_dev_cells. */
struct transport_substep_kick_raw_in {
    int cell_idx;
    int exp_slot;
    double Mass;
    double Tgas_pred;
#ifdef COOLING
    double T_gas;
    double Ne;
#ifdef RT_CHEM_PHOTOION
    double HI;
    double HII;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
    double HeI;
    double HeII;
#endif
#else
    double x_H0;
    double x_Hp;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    double fmol_noneqm;
#endif
#else /* !COOLING */
#ifdef RT_CHEM_PHOTOION
    double HI;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
    double HeI;
    double HeII;
#endif
#endif
#endif /* COOLING */
#ifdef METALS
    double Z_met0;
#endif
    MyFloat Rad_Je[N_RT_FREQ_BINS];
#ifdef RT_RAD_PRESSURE_FORCES
    MyFloat Dt_Rad_E_gamma_Work[N_RT_FREQ_BINS];
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
    Vec3<MyDouble> Grad_Rad_E_ET[N_RT_FREQ_BINS];
#endif
#ifdef RT_COMOVING
    Mat3<MyDouble> GradV;
#endif
#ifdef RT_ISRF_BACKGROUND
    Vec3<MyDouble> Pos;
#endif
    MyFloat Rad_E_gamma[N_RT_FREQ_BINS];
    Vec3<MyFloat> Rad_Flux[N_RT_FREQ_BINS];
#if TSUB_KICK_TRACK_ET
    SymmetricTensor2<MyFloat> ET[N_RT_FREQ_BINS];
#endif
    MyFloat Dust_Temperature;
    Vec3<MyDouble> Vel;
    Vec3<MyDouble> dp;
#ifdef COOLING
    MyDouble InternalEnergy_FromIR_Pending;
#endif
    MyFloat Last_Dt_Rad_E_gamma[N_RT_FREQ_BINS];
    MyFloat Last_Dt_Rad_E_gamma_T_weighted_IR;
};

static struct transport_substep_kick_static_tile *g_kick_dev_static = nullptr;
static struct transport_substep_kick_dyn_tile    *g_kick_dev_dyn    = nullptr;
static struct transport_substep_kick_ir_cache_tile *g_kick_dev_ir_cache = nullptr;
static struct transport_substep_kick_ghost_export *g_kick_dev_exp_buf = nullptr;
static struct transport_substep_kick_raw_in *g_kick_dev_raw_buf = nullptr;
static int *g_kick_dev_warn_flags = nullptr; /* [0]: NaN Rad_E_gamma count, [1]: large mom_fac count */
static int *g_kick_dev_exp_rows = nullptr;
static int *g_kick_dev_int_rows = nullptr;
static int *g_kick_dev_cidx = nullptr;
static int *g_kick_dev_part_meta = nullptr;       /* [68]: 0..16 exp_cnt, 17..33 exp_long, 34..50 int_long, 51..67 i1_cnt */
static int *g_kick_host_part_meta_pin = nullptr;
static constexpr int GIZMO_KICK_PART_META_INTS = 68;
static int  g_kick_dev_cidx_cap = 0;
static int  g_kick_dev_partitioned = 0;
static int  g_kick_dev_cidx_is_dev_active = 0;
static int  g_kick_dev_n_bounds = 0;
static int  g_kick_dev_bound_rows[17] = {};
static int  g_kick_dev_bound_exp[17] = {};
static int  g_kick_dev_bound_i1[17] = {};
static int  g_kick_hbm_tiled_stiff = 0;
static int  g_kick_hbm_tile_slots = 0;
static int  g_kick_dev_int_tile_base = 0;
static int  g_kick_dev_i2_tile_base = 0;
static int  g_kick_dev_ring_split_valid = 0;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
static unsigned char *g_kick_dev_ring1_bmp = nullptr;
static int  g_kick_dev_ring1_bmp_cap = 0;
static int *g_kick_dev_i1_rows = nullptr;
static int  g_kick_dev_i1_rows_cap = 0;
static int *g_kick_dev_i2_rows = nullptr;
static int  g_kick_dev_i2_rows_cap = 0;
static int *g_kick_dev_tile_to_row = nullptr;
static int  g_kick_dev_tile_to_row_cap = 0;
static int *g_kick_dev_bucket_hist = nullptr; /* [3 * 17 * 16]: side (0=exp,1=i1,2=i2), seg 0..16, bucket 0..15 */
static constexpr int GIZMO_KICK_STIFF_BUCKETS = 16;
static constexpr int GIZMO_KICK_STIFF_HIST_INTS = 3 * 17 * GIZMO_KICK_STIFF_BUCKETS;
struct TsubKickStiffBounds {
    int n_segs;
    int exp_end[17];
    int i1_end[17];
    int i2_end[17];
};
KOKKOS_INLINE_FUNCTION int tsub_kick_stiff_bucket(uint8_t hint)
{
    /* Sentinel-first dispatch: unhinted (255) -> bucket 14, proven fast (0) -> bucket 15;
     * positive hints map stiffest-first into 14 fine log-spaced buckets [0..13]. */
    if(hint == 255u) {return 14;}
    if(hint == 0u)   {return 15;}
    if(hint >= 240u) {return 0;}
    if(hint >= 200u) {return 1;}
    if(hint >= 160u) {return 2;}
    if(hint >= 128u) {return 3;}
    if(hint >= 96u)  {return 4;}
    if(hint >= 64u)  {return 5;}
    if(hint >= 48u)  {return 6;}
    if(hint >= 32u)  {return 7;}
    if(hint >= 24u)  {return 8;}
    if(hint >= 16u)  {return 9;}
    if(hint >= 12u)  {return 10;}
    if(hint >= 8u)   {return 11;}
    if(hint >= 4u)   {return 12;}
    return 13;
}
#endif
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
static std::vector<int> g_kick_exp_long_ids, g_kick_int_long_ids;
static int *g_kick_dev_long_ids = nullptr; // Export IDs followed by interior IDs.
static size_t g_kick_dev_long_cap = 0;
static bool g_kick_long_ids_valid = false;
static int  g_kick_dev_long_stride = 0;    // When device-partitioned: interior long IDs start at +g_kick_dev_long_stride.
static int  g_kick_dev_bound_exp_long[17] = {};
static int  g_kick_dev_bound_int_long[17] = {};

static int transport_substep_kick_find_bound_idx(int n_act)
{
    int lo = 0, hi = g_kick_dev_n_bounds - 1;
    while(lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const int v = g_kick_dev_bound_rows[mid];
        if(v == n_act) {return mid;}
        if(v < n_act) {lo = mid + 1;} else {hi = mid - 1;}
    }
    return -1;
}

static TransportLongRowSlice transport_substep_kick_long_slice(bool exported, int n_act)
{
    if(!g_kick_long_ids_valid) {return {};}
    if(g_kick_dev_partitioned) {
        if(g_kick_dev_long_stride <= 0) {return {nullptr, 0};}
        const int bi = transport_substep_kick_find_bound_idx(n_act);
        if(bi < 0) {return {};}
        const int cnt = exported ? g_kick_dev_bound_exp_long[bi] : g_kick_dev_bound_int_long[bi];
        const int *device_ids = g_kick_dev_long_ids;
        if(!exported && device_ids) {device_ids += g_kick_dev_long_stride;}
        return {cnt > 0 ? device_ids : nullptr, cnt};
    }
    const auto &ids = exported ? g_kick_exp_long_ids : g_kick_int_long_ids;
    const int *device_ids = g_kick_dev_long_ids;
    if(!exported && device_ids) {device_ids += g_kick_exp_long_ids.size();}
    return hydro_substep_long_row_slice(ids, device_ids, n_act);
}
#else
static int transport_substep_kick_find_bound_idx(int n_act)
{
    int lo = 0, hi = g_kick_dev_n_bounds - 1;
    while(lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        const int v = g_kick_dev_bound_rows[mid];
        if(v == n_act) {return mid;}
        if(v < n_act) {lo = mid + 1;} else {hi = mid - 1;}
    }
    return -1;
}
#endif

static int *g_kick_dev_row_to_exp_slot = nullptr;
static int g_kick_dev_rows_cap = 0;          /* allocated row capacity of static/dyn/ir_cache */
static int g_kick_dev_exp_cap  = 0;          /* allocated export capacity of g_kick_dev_exp_buf */
static int g_kick_dev_exp_rows_cap = 0;
static int g_kick_dev_int_rows_cap = 0;
static int g_kick_dev_row_to_exp_cap = 0;
static int g_kick_dev_raw_cap  = 0;          /* allocated chunk capacity (<= 8 MiB) of g_kick_dev_raw_buf */
static int g_kick_pool_acquiring = 0;        /* pin during prepare() so OOM trims never free in-flight allocs */

static struct transport_substep_kick_ghost_export *g_kick_host_exp_buf = nullptr;
static int g_kick_host_exp_cap    = 0;
static int g_kick_host_exp_pinned = 0;
static void *g_kick_host_chunk_buf = nullptr;
static size_t g_kick_host_chunk_cap_bytes = 0;
static int *g_kick_host_warn_pin  = nullptr;
/* Per-kick O(n_exp)-sized open-addressed lookup table (with bounded-probe sorted fallback)
 * mapping exported cell_idx -> export slot q_exp; send-list membership comes from the
 * ghost-pool-owned O(n_exported) set built lazily on first compact-HBM transport use
 * (preserved across park/restore, freed on cleanup) so non-HBM imports pay zero overhead
 * and active-row probing stays strictly O(n_rows_all) with bounded worst-case probes. */
static constexpr int KICK_HT_MAX_PROBE = 64;
static std::vector<int> g_kick_exp_ht_key;
static std::vector<int> g_kick_exp_ht_val;
static uint32_t g_kick_exp_ht_mask = 0;
static std::vector<std::pair<int, int>> g_kick_exp_sorted;
static int g_kick_exp_use_sorted = 0;

static void transport_substep_kick_exp_lookup_release(void)
{
    g_kick_exp_ht_mask = 0;
    g_kick_exp_use_sorted = 0;
    std::vector<int>().swap(g_kick_exp_ht_key);
    std::vector<int>().swap(g_kick_exp_ht_val);
    std::vector<std::pair<int, int>>().swap(g_kick_exp_sorted);
}

static std::vector<int> g_kick_export_rows;
static std::vector<int> g_kick_interior_rows;
static std::vector<int> g_kick_cell_idx;
static std::vector<int> g_kick_row_to_exp_slot;
static std::vector<uint8_t> g_kick_is_exp_scratch;
static int g_kick_exp_lookup_deferred = 0;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
#ifndef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
static uint64_t *g_kick_wire_lookup = nullptr;
static int g_kick_wire_lookup_cap = 0;
static uint32_t g_kick_wire_lookup_gen = 0;
static bool g_kick_wire_lut_pending = false;
#endif
static bool g_kick_wire_map_ready = false;
static struct {
    const struct transport_substep_pair_geom *geom = nullptr;
    int64_t geom_pairs = 0;
    int c_max = -1;
    const int *send_slots = nullptr;
    char *send_buf = nullptr;
    int send_count = 0;
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    GhostStrideKickSend fanout;
#endif
} g_kick_pipeline;
#endif
static int g_kick_row_maps_valid = 0;
static int g_kick_hbm_active = 0;
static int g_kick_hbm_rows   = 0;
static int g_kick_hbm_exp_n  = 0;
static int g_kick_host_exp_high_n = 0;
static int g_kick_hbm_dirty  = 0;
static int g_kick_host_dyn_h2d_inflight = 0;
static int g_kick_exp_dl_pending = 0;
static int g_kick_exp_dev_dirty_hi = 0;
static int g_kick_warn_async_pending = 0;
static int g_kick_last_n_act = 0;

static constexpr size_t GIZMO_KICK_PINNED_RETAIN_CAP_BYTES = 128ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_KICK_HOST_RETAIN_CAP_BYTES   = 256ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_KICK_DEV_RETAIN_CAP_BYTES    = 1536ULL * 1024ULL * 1024ULL;
static constexpr size_t GIZMO_KICK_RAW_CHUNK_CAP_BYTES     = 8ULL * 1024ULL * 1024ULL;
static const std::string g_tsub_kick_err_recover_lbl("tsub_kick_err_recover");
static const std::string g_tsub_kick_release_lbl("transport_substep_kick_release");
static const std::string g_tsub_kick_flush_lbl("transport_substep_kick_hbm_flush");
static const std::string g_tsub_kick_compact_kernel_lbl("transport_substep_kick_compact_kernel");
static const std::string g_tsub_kick_halo_kernel_lbl("transport_substep_kick_halo_kernel");
static const std::string g_tsub_kick_halo_fence_lbl("transport_substep_kick_halo_fence");
static unsigned long long g_tsub_kick_ov_calls = 0;
static double g_tsub_kick_ov_halo_fence_s = 0;
static double g_tsub_kick_ov_begin_async_s = 0;
static double g_tsub_kick_ov_int_launch_s = 0;
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
static int g_tsub_causal_trace_enabled = 0;
static int g_tsub_causal_trace_inited = 0;
static unsigned long long g_tsub_causal_round_seq = 0;

static inline bool tsub_causal_trace_enabled()
{
#ifdef OTH_P0_SCOREBOARD
    return g_tsub_causal_trace_enabled != 0;
#else
    return false;
#endif
}

enum class TsubWireStage : int { SplitOffer, Kick, Count };
enum class TsubWireProbe : int {
    Host, NoRows, Cache, Geometry, RowMap, Fanout, Plan, Fused, Ordinary, ClassMismatch, Stop, Count
};
static constexpr int TSUB_WIRE_STAGE_COUNT = static_cast<int>(TsubWireStage::Count);
static constexpr int TSUB_WIRE_PROBE_COUNT = static_cast<int>(TsubWireProbe::Count);
static double g_tsub_wire_probes[TSUB_WIRE_STAGE_COUNT][TSUB_WIRE_PROBE_COUNT] = {};

static void transport_substep_note_wire_probe(TsubWireStage stage, TsubWireProbe outcome)
{
    if(tsub_causal_trace_enabled()) {
        ++g_tsub_wire_probes[static_cast<int>(stage)][static_cast<int>(outcome)];
    }
}

bool transport_substep_wire_census_enabled(void) {return tsub_causal_trace_enabled();}

/* Observe skipped split offers separately from attempts made by the kick. */
void transport_substep_note_skipped_wire_producer(int n_act, bool stop, bool host_path)
{
    const auto stage = TsubWireStage::SplitOffer;
    if(stop) {transport_substep_note_wire_probe(stage, TsubWireProbe::Stop);}
    else if(n_act == 0) {transport_substep_note_wire_probe(stage, TsubWireProbe::NoRows);}
    else {transport_substep_note_wire_probe(stage, host_path ? TsubWireProbe::Host : TsubWireProbe::Cache);}
}

struct TransportKickSplitTimer {
    GizmoGpuEvent events[4];
    GizmoGpuEvent int_events[2];
    bool ready = false;
    bool unavailable = false;
    bool int_ready = false;
    bool int_unavailable = false;
    bool int_pending = false;
    unsigned long long samples = 0, flux_samples = 0, degree_samples = 0;
    int64_t max_boundary_pairs_per_row = 0;
    double boundary_flux_s = 0., rt_kick_s = 0., wire_pack_s = 0.;

    /* All-rank same-round causal window counters (zero overhead when GIZMO_TSUB_CAUSAL_TRACE=0). */
    double win_samples = 0., win_halo_fence_s = 0., win_enq_s = 0., win_backlog_s = 0.;
    double win_flux_s = 0., win_kick_s = 0., win_pack_s = 0.;
    double win_int_samples = 0., win_int_gpu_s = 0.;
    double win_b_rows = 0., win_int_rows = 0., win_send_slots = 0.;
    double win_b_edges = 0., win_int_edges = 0., win_max_b_deg = 0.;

    void reset_window()
    {
        win_samples = win_halo_fence_s = win_enq_s = win_backlog_s = 0.;
        win_flux_s = win_kick_s = win_pack_s = 0.;
        win_int_samples = win_int_gpu_s = 0.;
        win_b_rows = win_int_rows = win_send_slots = 0.;
        win_b_edges = win_int_edges = win_max_b_deg = 0.;
    }

    void release()
    {
        for(auto &event : events) {event.destroy();}
        for(auto &event : int_events) {event.destroy();}
        ready = false;
        int_ready = false;
        int_pending = false;
    }

    bool begin(const Kokkos::DefaultExecutionSpace &exec)
    {
        if(unavailable || GizmoGpuEvent::error_pending()) {return false;}
        if(!ready) {
            for(auto &event : events) {
                if(event.create_timed()) {
                    for(auto &ev : events) {ev.destroy();}
                    ready = false;
                    unavailable = true;
                    return false;
                }
            }
            ready = true;
        }
        return events[0].record(exec) == 0;
    }

    bool begin_interior(const Kokkos::DefaultExecutionSpace &exec)
    {
        if(int_unavailable || GizmoGpuEvent::error_pending()) {return false;}
        if(!int_ready) {
            for(auto &event : int_events) {
                if(event.create_timed()) {
                    for(auto &ev : int_events) {ev.destroy();}
                    int_ready = false;
                    int_unavailable = true;
                    return false;
                }
            }
            int_ready = true;
        }
        return int_events[0].record(exec) == 0;
    }

    void collect_interior_if_pending(bool force_fence = false)
    {
        if(!int_pending) {return;}
        int_pending = false;
        if(!int_ready) {return;}
        if(force_fence) {
            try { Kokkos::DefaultExecutionSpace().fence("tsub_causal_int_flush"); }
            catch(...) { return; }
        }
        const double dt = GizmoGpuEvent::elapsed_seconds(int_events[0], int_events[1]);
        if(dt >= 0.) {
            win_int_samples += 1.0;
            win_int_gpu_s += dt;
        }
    }

    void collect(bool split_flux, int n_act, int n_exp, int n_int, int n_send,
                 double total_wait_s, double enq_s, bool record_r0_cum, bool record_causal)
    {
        const double flux = split_flux && n_exp > 0 ? GizmoGpuEvent::elapsed_seconds(events[0], events[1]) : 0.;
        const double kick = n_exp > 0 ? GizmoGpuEvent::elapsed_seconds(events[1], events[2]) : 0.;
        const double pack = n_send > 0 ? GizmoGpuEvent::elapsed_seconds(events[2], events[3]) : 0.;
        if(flux < 0. || kick < 0. || pack < 0.) {return;}
        int64_t b_edges = 0, int_edges = 0, round_max_deg = 0;
        bool deg_ok = false;
        if(split_flux) {
            const int64_t *offsets = gizmo_sym_csr_offsets();
            if(offsets && n_exp > 0 && (n_int == 0 || (int)g_kick_export_rows.size() >= n_exp)) {
                if(n_act <= gizmo_sym_neighbor_list.num_active) {
                    deg_ok = true;
                    for(int q = 0; q < n_exp; q++) {
                        const int row = n_int == 0 ? q : g_kick_export_rows[q];
                        if(row < 0 || row >= gizmo_sym_neighbor_list.num_active) {deg_ok = false; break;}
                        const int64_t deg = offsets[row + 1] - offsets[row];
                        if(record_causal) {b_edges += deg;}
                        if(deg > round_max_deg) {round_max_deg = deg;}
                    }
                    if(deg_ok && record_causal) {
                        const int64_t tot_edges = offsets[n_act];
                        int_edges = (tot_edges >= b_edges) ? (tot_edges - b_edges) : 0;
                    }
                }
            } else if(record_causal && offsets && n_exp == 0 && n_act <= gizmo_sym_neighbor_list.num_active) {
                int_edges = offsets[n_act];
            }
        }
        if(record_r0_cum) {
            samples++;
            boundary_flux_s += flux; rt_kick_s += kick; wire_pack_s += pack;
            if(split_flux) {
                flux_samples++;
                if(deg_ok) {
                    degree_samples++;
                    if(round_max_deg > max_boundary_pairs_per_row) {max_boundary_pairs_per_row = round_max_deg;}
                }
            }
        }
        if(record_causal) {
            const double gpu_halo = flux + kick + pack;
            const double fence_wait = (total_wait_s > enq_s) ? (total_wait_s - enq_s) : 0.;
            const double backlog = (fence_wait > gpu_halo) ? (fence_wait - gpu_halo) : 0.;
            win_samples += 1.0;
            win_halo_fence_s += total_wait_s;
            win_enq_s += enq_s;
            win_backlog_s += backlog;
            win_flux_s += flux;
            win_kick_s += kick;
            win_pack_s += pack;
            win_b_rows += (double)n_exp;
            win_int_rows += (double)n_int;
            win_send_slots += (double)n_send;
            win_b_edges += (double)b_edges;
            win_int_edges += (double)int_edges;
            if((double)round_max_deg > win_max_b_deg) {win_max_b_deg = (double)round_max_deg;}
        }
    }
};
static TransportKickSplitTimer g_tsub_kick_split;
#endif
void transport_substep_kick_init_causal_trace(void)
{
#if defined(OTH_P0_SCOREBOARD) && defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    if(g_tsub_causal_trace_inited) {return;}
    int flag = 0;
    if(ThisTask == 0) {
        const char *env = getenv("GIZMO_TSUB_CAUSAL_TRACE");
        flag = (env && env[0] != '\0' && env[0] != '0') ? 1 : 0;
    }
    MPI_Bcast(&flag, 1, MPI_INT, 0, MPI_COMM_WORLD);
    g_tsub_causal_trace_enabled = flag;
    g_tsub_causal_trace_inited = 1;
#endif
}
void transport_substep_kick_note_causal_round(void)
{
#if defined(OTH_P0_SCOREBOARD) && defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    g_tsub_causal_round_seq++;
#endif
}
void transport_substep_kick_report_causal_window(unsigned long long topo_calls)
{
#if defined(OTH_P0_SCOREBOARD) && defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    if(!tsub_causal_trace_enabled() || topo_calls == 0ULL || (topo_calls % 100ULL) != 0ULL) {return;}
    g_tsub_kick_split.collect_interior_if_pending(/*force_fence=*/true);
    const auto &s = g_tsub_kick_split;
    static constexpr size_t TIMING_N = 15U;
    static constexpr size_t CAUSAL_N = TIMING_N + TSUB_WIRE_STAGE_COUNT * TSUB_WIRE_PROBE_COUNT;
    double loc[CAUSAL_N] = {
        s.win_samples, s.win_halo_fence_s, s.win_backlog_s,
        s.win_flux_s, s.win_kick_s, s.win_pack_s,
        s.win_int_samples, s.win_int_gpu_s,
        s.win_b_rows, s.win_int_rows, s.win_send_slots,
        s.win_b_edges, s.win_int_edges, s.win_max_b_deg, s.win_enq_s
    };
    for(int stage = 0; stage < TSUB_WIRE_STAGE_COUNT; ++stage) {
        std::copy_n(g_tsub_wire_probes[stage], TSUB_WIRE_PROBE_COUNT,
                    loc + TIMING_N + stage * TSUB_WIRE_PROBE_COUNT);
        std::fill_n(g_tsub_wire_probes[stage], TSUB_WIRE_PROBE_COUNT, 0.);
    }
    std::vector<double> all_buf;
    int gather_ok = 1;
    if(ThisTask == 0) {
        try { all_buf.assign((size_t)NTask * CAUSAL_N, 0.); }
        catch(...) { gather_ok = 0; }
    }
    MPI_Bcast(&gather_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(!gather_ok) {g_tsub_kick_split.reset_window(); return;}
    MPI_Gather(loc, (int)CAUSAL_N, MPI_DOUBLE, ThisTask == 0 ? all_buf.data() : nullptr, (int)CAUSAL_N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        int active_ranks = 0, rmax = -1;
        double max_halo_ms = -1.0;
        double sum_per_round[13] = {0.};
        double sum_int_ms = 0.;
        int int_ranks = 0;
        double max_deg_mean_sum = 0.;
        double wire_probes[TSUB_WIRE_STAGE_COUNT][TSUB_WIRE_PROBE_COUNT] = {};
        for(int r = 0; r < NTask; r++) {
            const double *v = &all_buf[(size_t)r * CAUSAL_N];
            for(int stage = 0; stage < TSUB_WIRE_STAGE_COUNT; ++stage) {
                for(int gate = 0; gate < TSUB_WIRE_PROBE_COUNT; ++gate) {
                    wire_probes[stage][gate] += v[TIMING_N + stage * TSUB_WIRE_PROBE_COUNT + gate];
                }
            }
            if(v[0] <= 0.) {continue;}
            active_ranks++;
            const double inv = 1.0 / v[0];
            const double halo_ms = v[1] * inv * 1000.0;
            if(halo_ms > max_halo_ms) {max_halo_ms = halo_ms; rmax = r;}
            sum_per_round[0] += halo_ms;
            sum_per_round[1] += v[2] * inv * 1000.0;
            sum_per_round[2] += v[3] * inv * 1000.0;
            sum_per_round[3] += v[4] * inv * 1000.0;
            sum_per_round[4] += v[5] * inv * 1000.0;
            sum_per_round[5] += v[8] * inv;
            sum_per_round[6] += v[9] * inv;
            sum_per_round[7] += v[10] * inv;
            sum_per_round[8] += v[11] * inv;
            sum_per_round[9] += v[12] * inv;
            sum_per_round[10] += v[14] * inv * 1000.0;
            max_deg_mean_sum += v[13];
            if(v[6] > 0.) {
                int_ranks++;
                sum_int_ms += (v[7] / v[6]) * 1000.0;
            }
        }
        for(int stage = 0; stage < TSUB_WIRE_STAGE_COUNT; ++stage) {
            const auto &v = wire_probes[stage];
            printf("..tsub_wire_probes (topo=%llu, stage=%s, rank-local probes summed): "
                   "host=%.0f no_rows=%.0f cache=%.0f geometry=%.0f row_map=%.0f fanout=%.0f "
                   "plan=%.0f fused_prepared=%.0f ordinary_prepared=%.0f class_mismatch=%.0f stop_latched=%.0f\n",
                   topo_calls, stage == static_cast<int>(TsubWireStage::SplitOffer) ? "split_offer" : "kick",
                   v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]);
        }
        if(active_ranks > 0 && rmax >= 0) {
            const double *m = &all_buf[(size_t)rmax * CAUSAL_N];
            const double minv = 1.0 / m[0];
            const double rinv = 1.0 / (double)active_ranks;
            const double m_int_ms = (m[6] > 0.) ? (m[7] / m[6]) * 1000.0 : 0.0;
            const double avg_int_ms = (int_ranks > 0) ? (sum_int_ms / (double)int_ranks) : 0.0;
            printf("..tsub_causal (topo=%llu, rmax=r%d, nr=%d): halo_ms=%.3f/%.3f | enq=%.3f/%.3f backlog=%.3f/%.3f b_flux=%.3f/%.3f b_kick=%.3f/%.3f b_pack=%.3f/%.3f int_gpu=%.3f/%.3f | b_rows=%.0f/%.0f int_rows=%.0f/%.0f b_edges=%.0f/%.0f int_edges=%.0f/%.0f max_b_deg=%.0f/%.0f send=%.0f/%.0f\n",
                   topo_calls, rmax, active_ranks,
                   m[1] * minv * 1000.0, sum_per_round[0] * rinv,
                   m[14] * minv * 1000.0, sum_per_round[10] * rinv,
                   m[2] * minv * 1000.0, sum_per_round[1] * rinv,
                   m[3] * minv * 1000.0, sum_per_round[2] * rinv,
                   m[4] * minv * 1000.0, sum_per_round[3] * rinv,
                   m[5] * minv * 1000.0, sum_per_round[4] * rinv,
                   m_int_ms, avg_int_ms,
                   m[8] * minv, sum_per_round[5] * rinv,
                   m[9] * minv, sum_per_round[6] * rinv,
                   m[11] * minv, sum_per_round[8] * rinv,
                   m[12] * minv, sum_per_round[9] * rinv,
                   m[13], max_deg_mean_sum * rinv,
                   m[10] * minv, sum_per_round[7] * rinv);
        }
    }
    g_tsub_kick_split.reset_window();
#else
    (void)topo_calls;
#endif
}
extern void transport_substep_kick_note_window_stats(unsigned long long n_act,
                                                      unsigned long long b_rows,
                                                      unsigned long long n_rows,
                                                      unsigned long long d_rows,
                                                      double halo_fence_s,
                                                      unsigned long long pairs_act = 0ULL);

static const std::string g_tsub_kick_int_kernel_lbl("transport_substep_kick_int_kernel");
static const std::string g_tsub_kick_init_gpu_lbl("transport_substep_kick_init_gpu");
static const std::string g_tsub_kick_init_inplace_lbl("transport_substep_kick_init_inplace");
static const std::string g_tsub_kick_flush_inplace_lbl("transport_substep_kick_flush_inplace");
static const std::string g_tsub_kick_flush_inplace_fence_lbl("transport_substep_kick_flush_inplace_fence");

static void transport_substep_kick_release_fence_checked(const char *site)
{
    try {
        Kokkos::fence(g_tsub_kick_release_lbl);
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
#ifndef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
        g_kick_wire_lut_pending = false;
#endif
#endif
    } catch(const std::exception &e) {
        try {
            Kokkos::fence(g_tsub_kick_err_recover_lbl);
        } catch(const std::exception &re) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "%s: recovery fence failed: %s", site, re.what());
            gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "transport_substep_kick_release_fence_checked: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "%s: device fence failed: %s", site, e.what());
        gizmo_request_controlled_stop(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
    } catch(...) {
        try {
            Kokkos::fence(g_tsub_kick_err_recover_lbl);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "transport_substep_kick_release_fence_checked: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        char fmsg[256];
        snprintf(fmsg, sizeof(fmsg), "%s: device fence failed", site);
        gizmo_request_controlled_stop(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
    }
}

static size_t transport_substep_kick_dev_pool_bytes(void)
{
    size_t b = 0;
    if(g_kick_dev_static)          {b += kick_tile_count(g_kick_dev_rows_cap) * sizeof(struct transport_substep_kick_static_tile);}
    if(g_kick_dev_dyn)             {b += kick_tile_count(g_kick_dev_rows_cap) * sizeof(struct transport_substep_kick_dyn_tile);}
    if(g_kick_dev_ir_cache)        {b += kick_tile_count(g_kick_dev_rows_cap) * sizeof(struct transport_substep_kick_ir_cache_tile);}
    if(g_kick_dev_exp_buf)         {b += (size_t)g_kick_dev_exp_cap      * sizeof(struct transport_substep_kick_ghost_export);}
    if(g_kick_dev_exp_rows)        {b += (size_t)g_kick_dev_exp_rows_cap * sizeof(int);}
    if(g_kick_dev_int_rows)        {b += (size_t)g_kick_dev_int_rows_cap * sizeof(int);}
    if(g_kick_dev_cidx)            {b += (size_t)g_kick_dev_cidx_cap     * sizeof(int);}
    if(g_kick_dev_part_meta)       {b += (size_t)GIZMO_KICK_PART_META_INTS * sizeof(int);}
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    if(g_kick_dev_ring1_bmp)       {b += (size_t)g_kick_dev_ring1_bmp_cap * sizeof(unsigned char);}
    if(g_kick_dev_i1_rows)         {b += (size_t)g_kick_dev_i1_rows_cap * sizeof(int);}
    if(g_kick_dev_i2_rows)         {b += (size_t)g_kick_dev_i2_rows_cap * sizeof(int);}
    if(g_kick_dev_tile_to_row)     {b += (size_t)g_kick_dev_tile_to_row_cap * sizeof(int);}
    if(g_kick_dev_bucket_hist)     {b += (size_t)GIZMO_KICK_STIFF_HIST_INTS * sizeof(int);}
#endif
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
#ifndef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    b += (size_t)g_kick_wire_lookup_cap * sizeof(uint64_t);
#endif
    b += g_kick_dev_long_cap * sizeof(int);
#endif
    if(g_kick_dev_row_to_exp_slot) {b += (size_t)g_kick_dev_row_to_exp_cap * sizeof(int);}
    if(g_kick_dev_raw_buf)         {b += (size_t)g_kick_dev_raw_cap      * sizeof(struct transport_substep_kick_raw_in);}
    if(g_kick_dev_warn_flags)      {b += 2 * sizeof(int);}
    return b;
}

static void transport_substep_kick_dev_free_unfenced(void)
{
    if(g_kick_dev_warn_flags)      {gizmo_gpu_free_device_unfenced(g_kick_dev_warn_flags);      g_kick_dev_warn_flags = nullptr;}
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    if(g_kick_dev_long_ids) {gizmo_gpu_free_device_unfenced(g_kick_dev_long_ids);}
    g_kick_dev_long_ids = nullptr;
    g_kick_dev_long_cap = 0;
    g_kick_long_ids_valid = false;
#ifndef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    if(g_kick_wire_lut_pending) {
        transport_substep_kick_release_fence_checked("tsub_kick_wire_lut_free");
    }
    if(g_kick_wire_lookup) {gizmo_gpu_free_device_unfenced(g_kick_wire_lookup);}
    g_kick_wire_lookup = nullptr;
    g_kick_wire_lookup_cap = 0;
    g_kick_wire_lookup_gen = 0;
#endif
#endif
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    if(g_kick_dev_ring1_bmp)       {gizmo_gpu_free_device_unfenced(g_kick_dev_ring1_bmp);       g_kick_dev_ring1_bmp = nullptr; g_kick_dev_ring1_bmp_cap = 0;}
    if(g_kick_dev_i1_rows)         {gizmo_gpu_free_device_unfenced(g_kick_dev_i1_rows);         g_kick_dev_i1_rows = nullptr;   g_kick_dev_i1_rows_cap = 0;}
    if(g_kick_dev_i2_rows)         {gizmo_gpu_free_device_unfenced(g_kick_dev_i2_rows);         g_kick_dev_i2_rows = nullptr;   g_kick_dev_i2_rows_cap = 0;}
    if(g_kick_dev_bucket_hist)     {gizmo_gpu_free_device_unfenced(g_kick_dev_bucket_hist);     g_kick_dev_bucket_hist = nullptr;}
    if(g_kick_dev_tile_to_row)     {gizmo_gpu_free_device_unfenced(g_kick_dev_tile_to_row);     g_kick_dev_tile_to_row = nullptr;}
    g_kick_dev_tile_to_row_cap = 0;
#endif
    if(g_kick_dev_part_meta)       {gizmo_gpu_free_device_unfenced(g_kick_dev_part_meta);       g_kick_dev_part_meta = nullptr;}
    if(g_kick_dev_cidx)            {gizmo_gpu_free_device_unfenced(g_kick_dev_cidx);            g_kick_dev_cidx = nullptr;}
    if(g_kick_dev_row_to_exp_slot) {gizmo_gpu_free_device_unfenced(g_kick_dev_row_to_exp_slot); g_kick_dev_row_to_exp_slot = nullptr;}
    if(g_kick_dev_int_rows)        {gizmo_gpu_free_device_unfenced(g_kick_dev_int_rows);        g_kick_dev_int_rows = nullptr;}
    if(g_kick_dev_exp_rows)        {gizmo_gpu_free_device_unfenced(g_kick_dev_exp_rows);        g_kick_dev_exp_rows = nullptr;}
    if(g_kick_dev_raw_buf)         {gizmo_gpu_free_device_unfenced(g_kick_dev_raw_buf);         g_kick_dev_raw_buf = nullptr;}
    if(g_kick_dev_exp_buf)         {gizmo_gpu_free_device_unfenced(g_kick_dev_exp_buf);         g_kick_dev_exp_buf = nullptr;}
    if(g_kick_dev_ir_cache)        {gizmo_gpu_free_device_unfenced(g_kick_dev_ir_cache);        g_kick_dev_ir_cache = nullptr;}
    if(g_kick_dev_dyn)             {gizmo_gpu_free_device_unfenced(g_kick_dev_dyn);             g_kick_dev_dyn = nullptr;}
    if(g_kick_dev_static)          {gizmo_gpu_free_device_unfenced(g_kick_dev_static);          g_kick_dev_static = nullptr;}
    g_kick_dev_rows_cap     = 0;
    g_kick_dev_exp_cap      = 0;
    g_kick_dev_exp_rows_cap = 0;
    g_kick_dev_int_rows_cap = 0;
    g_kick_dev_cidx_cap     = 0;
    g_kick_dev_row_to_exp_cap = 0;
    g_kick_dev_raw_cap      = 0;
}

#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && defined(TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE) && defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
#define GIZMO_TSUB_KICK_DUAL_STREAM 1
struct TsubKickDualStreams {
#ifdef KOKKOS_ENABLE_HIP
    using RawStream = hipStream_t;
    using RawEvent  = hipEvent_t;
#else
    using RawStream = cudaStream_t;
    using RawEvent  = cudaEvent_t;
#endif
    RawStream s_hi = nullptr;
    RawStream s_int = nullptr;
    Kokkos::DefaultExecutionSpace *exec_hi = nullptr;
    Kokkos::DefaultExecutionSpace *exec_int = nullptr;
    RawEvent ev_int_flux_done = nullptr;
    RawEvent ev_i2_kick_done = nullptr;
    RawEvent ev_hi_done = nullptr;
    RawEvent ev_default_handoff = nullptr;
    bool ready = false;
    bool failed = false;
    bool hi_inflight = false;
    bool i2_inflight = false;
    bool hi_needs_default_join = true;

    static RawStream raw_of(const Kokkos::DefaultExecutionSpace &ex)
    {
#ifdef KOKKOS_ENABLE_HIP
        return ex.hip_stream();
#else
        return ex.cuda_stream();
#endif
    }
    static bool create_event(RawEvent *ev)
    {
#ifdef KOKKOS_ENABLE_HIP
        return hipEventCreateWithFlags(ev, hipEventDisableTiming) == hipSuccess;
#else
        return cudaEventCreateWithFlags(ev, cudaEventDisableTiming) == cudaSuccess;
#endif
    }
    static void destroy_event(RawEvent &ev)
    {
        if(!ev) {return;}
#ifdef KOKKOS_ENABLE_HIP
        (void)hipEventDestroy(ev);
#else
        (void)cudaEventDestroy(ev);
#endif
        ev = nullptr;
    }
    static bool record_ev(RawEvent ev, RawStream s)
    {
#ifdef KOKKOS_ENABLE_HIP
        return hipEventRecord(ev, s) == hipSuccess;
#else
        return cudaEventRecord(ev, s) == cudaSuccess;
#endif
    }
    static bool wait_ev(RawStream s, RawEvent ev)
    {
#ifdef KOKKOS_ENABLE_HIP
        return hipStreamWaitEvent(s, ev, 0) == hipSuccess;
#else
        return cudaStreamWaitEvent(s, ev, 0) == cudaSuccess;
#endif
    }
    bool ensure_ready()
    {
        if(ready) {return true;}
        if(failed || gizmo_gpu_default_space_is_host()) {return false;}
        int lo_prio = 0, hi_prio = 0;
#ifdef KOKKOS_ENABLE_HIP
        (void)hipDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
        const bool ok_hi  = hipStreamCreateWithPriority(&s_hi, hipStreamNonBlocking, hi_prio) == hipSuccess;
        const bool ok_int = ok_hi && (hipStreamCreateWithPriority(&s_int, hipStreamNonBlocking, lo_prio) == hipSuccess);
#else
        (void)cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
        const bool ok_hi  = cudaStreamCreateWithPriority(&s_hi, cudaStreamNonBlocking, hi_prio) == cudaSuccess;
        const bool ok_int = ok_hi && (cudaStreamCreateWithPriority(&s_int, cudaStreamNonBlocking, lo_prio) == cudaSuccess);
#endif
        if(!ok_int || !create_event(&ev_int_flux_done) || !create_event(&ev_i2_kick_done)
           || !create_event(&ev_hi_done) || !create_event(&ev_default_handoff)) {
            destroy();
            failed = true;
            return false;
        }
        try {
            exec_hi  = new Kokkos::DefaultExecutionSpace(s_hi);
            exec_int = new Kokkos::DefaultExecutionSpace(s_int);
        } catch(...) {
            destroy();
            failed = true;
            return false;
        }
        gizmo_gpu_all_mirror_register_raw_stream(reinterpret_cast<void *>(s_hi));
        gizmo_gpu_all_mirror_register_raw_stream(reinterpret_cast<void *>(s_int));
        ready = true;
        hi_needs_default_join = true;
        return true;
    }
    bool is_managed_stream(const Kokkos::DefaultExecutionSpace &ex) const
    {
        if(!ready) {return false;}
        const RawStream rs = raw_of(ex);
        return (rs == s_hi || rs == s_int);
    }
    bool join_default_to_hi()
    {
        if(!ready) {return true;}
        Kokkos::DefaultExecutionSpace def_ex;
        if(!record_ev(ev_default_handoff, raw_of(def_ex)) || !wait_ev(s_hi, ev_default_handoff)) {
            return false;
        }
        hi_needs_default_join = false;
        return true;
    }
    void join_to_default(const Kokkos::DefaultExecutionSpace &def_ex)
    {
        if(!ready || is_managed_stream(def_ex)) {return;}
        const RawStream ds = raw_of(def_ex);
        const bool is_canonical_default = (ds == raw_of(Kokkos::DefaultExecutionSpace()));
        if(!hi_inflight && !i2_inflight) {
            if(is_canonical_default) {hi_needs_default_join = true;}
            return;
        }
        bool ok = true;
        if(hi_inflight) {
            ok = ok && record_ev(ev_hi_done, s_hi) && wait_ev(ds, ev_hi_done);
        }
        if(i2_inflight) {
            ok = ok && wait_ev(ds, ev_i2_kick_done);
        }
        if(!ok) {
            drain("tsub_kick_join_to_default_fb");
        } else if(is_canonical_default) {
            hi_inflight = false;
            i2_inflight = false;
            hi_needs_default_join = true;
        }
    }
    void drain(const char *who)
    {
        if(!ready || (!hi_inflight && !i2_inflight)) {return;}
        const char *lbl = (who && who[0]) ? who : "tsub_kick_dual_drain";
        bool err = false;
        if(hi_inflight && exec_hi) {
            try { exec_hi->fence(lbl); } catch(...) { err = true; }
        }
        if(i2_inflight && exec_int) {
            try { exec_int->fence(lbl); } catch(...) { err = true; }
        }
        hi_inflight = false;
        i2_inflight = false;
        hi_needs_default_join = true;
        if(err) {
            try { Kokkos::fence("tsub_kick_dual_drain_recover"); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "transport_substep_kick_drain_dual_streams: recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009004,
                "transport_substep_kick_drain_dual_streams: dual-stream fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        } else if(gizmo_gpu_check_last_error(lbl, 0, 0) != 0) {
            gizmo_request_controlled_stop(90009001,
                "transport_substep_kick_drain_dual_streams: deferred dual-stream GPU error",
                __FILE__, __LINE__, __FUNCTION__);
        }
    }
    void destroy()
    {
        drain("tsub_kick_dual_destroy");
        /* Destroy Kokkos execution space instances BEFORE destroying raw streams. */
        if(exec_hi)  {delete exec_hi;  exec_hi = nullptr;}
        if(exec_int) {delete exec_int; exec_int = nullptr;}
        destroy_event(ev_int_flux_done);
        destroy_event(ev_i2_kick_done);
        destroy_event(ev_hi_done);
        destroy_event(ev_default_handoff);
        if(s_hi) {
            gizmo_gpu_all_mirror_unregister_raw_stream(reinterpret_cast<void *>(s_hi));
#ifdef KOKKOS_ENABLE_HIP
            (void)hipStreamDestroy(s_hi);
#else
            (void)cudaStreamDestroy(s_hi);
#endif
            s_hi = nullptr;
        }
        if(s_int) {
            gizmo_gpu_all_mirror_unregister_raw_stream(reinterpret_cast<void *>(s_int));
#ifdef KOKKOS_ENABLE_HIP
            (void)hipStreamDestroy(s_int);
#else
            (void)cudaStreamDestroy(s_int);
#endif
            s_int = nullptr;
        }
        ready = false;
        hi_inflight = false;
        i2_inflight = false;
        hi_needs_default_join = true;
    }
};
static TsubKickDualStreams g_kick_dual;

static int tsub_kick_unpack_on_hi_exec(const Kokkos::DefaultExecutionSpace &exec,
                                       const int *d_slots, const char *d_buf, int n,
                                       size_t rb, const int *h_slots, int class_idx, void *)
{
    if(n == -2) {
        g_kick_dual.drain("tsub_kick_hi_unpack_drain");
    }
    return hydro_substep_dev_cache_unpack_ghosts_device_on_exec(exec, d_slots, d_buf, n, rb, h_slots, class_idx);
}
#else
#define GIZMO_TSUB_KICK_DUAL_STREAM 0
#endif

void transport_substep_kick_join_to_default_exec(const Kokkos::DefaultExecutionSpace &def_exec)
{
#if GIZMO_TSUB_KICK_DUAL_STREAM
    g_kick_dual.join_to_default(def_exec);
#else
    (void)def_exec;
#endif
}

void transport_substep_kick_drain_dual_streams(const char *who)
{
#if GIZMO_TSUB_KICK_DUAL_STREAM
    g_kick_dual.drain(who);
#else
    (void)who;
#endif
}

int transport_substep_kick_dual_stream_finish_async(const struct ghost_compact_record *rec)
{
#if GIZMO_TSUB_KICK_DUAL_STREAM
    if(!g_kick_hbm_active || !g_kick_hbm_tiled_stiff || !g_kick_dev_ring_split_valid || !g_kick_dual.ready) {
        return 0;
    }
    if(!g_kick_dual.join_default_to_hi()) {
        g_kick_dual.drain("tsub_kick_dual_finish_join_fb");
        return 0;
    }
    const int rc = ghost_refresh_stride_plan_finish_async_on_exec(
        *g_kick_dual.exec_hi, rec, tsub_kick_unpack_on_hi_exec, nullptr);
    if(rc) {g_kick_dual.hi_inflight = true;}
    return rc;
#else
    (void)rec;
    return 0;
#endif
}

extern "C" int transport_substep_kick_pool_trim_if_idle(void)
{
    if(g_kick_hbm_active || g_kick_pool_acquiring) {return 0;}
    transport_substep_kick_drain_dual_streams("transport_substep_kick_pool_trim_if_idle");
    if(!g_kick_dev_warn_flags && !g_kick_dev_part_meta && !g_kick_dev_cidx
       && !g_kick_dev_row_to_exp_slot && !g_kick_dev_int_rows && !g_kick_dev_exp_rows
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
       && !g_kick_dev_ring1_bmp && !g_kick_dev_i1_rows && !g_kick_dev_i2_rows
       && !g_kick_dev_tile_to_row && !g_kick_dev_bucket_hist
#endif
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
       && !g_kick_dev_long_ids
#endif
       && !g_kick_dev_raw_buf && !g_kick_dev_exp_buf && !g_kick_dev_ir_cache
       && !g_kick_dev_dyn && !g_kick_dev_static) {
        return 0;
    }
    if(g_kick_host_dyn_h2d_inflight) {
        transport_substep_kick_release_fence_checked("transport_substep_kick_pool_trim_if_idle");
        g_kick_host_dyn_h2d_inflight = 0;
        hydro_substep_dev_cache_note_stream_fenced();
    }
    transport_substep_kick_dev_free_unfenced();
    return 1;
}

void transport_substep_kick_hbm_release_all(void)
{
#if GIZMO_TSUB_KICK_DUAL_STREAM
    g_kick_dual.destroy();
#endif
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    g_tsub_kick_split.release();
#endif
    if(g_kick_hbm_active || g_kick_host_dyn_h2d_inflight || g_kick_dev_warn_flags
       || g_kick_dev_part_meta || g_kick_dev_cidx
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
       || g_kick_dev_ring1_bmp || g_kick_dev_i1_rows || g_kick_dev_i2_rows
       || g_kick_dev_tile_to_row || g_kick_dev_bucket_hist
#endif
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
       || g_kick_dev_long_ids
#endif
       || g_kick_dev_row_to_exp_slot || g_kick_dev_int_rows || g_kick_dev_exp_rows
       || g_kick_dev_raw_buf || g_kick_dev_exp_buf || g_kick_dev_ir_cache || g_kick_dev_dyn || g_kick_dev_static) {
        transport_substep_kick_release_fence_checked("transport_substep_kick_hbm_release_all");
        g_kick_host_dyn_h2d_inflight = 0;
        hydro_substep_dev_cache_note_stream_fenced();
    }
    transport_substep_kick_dev_free_unfenced();
    g_kick_hbm_active = 0; g_kick_hbm_rows = 0; g_kick_hbm_exp_n = 0; g_kick_host_exp_high_n = 0; g_kick_hbm_dirty = 0;
    g_kick_exp_dl_pending = 0; g_kick_exp_dev_dirty_hi = 0; g_kick_warn_async_pending = 0; g_kick_last_n_act = 0;
    g_kick_exp_lookup_deferred = 0;
    g_kick_row_maps_valid = 0;
    g_kick_dev_partitioned = 0;
    g_kick_dev_cidx_is_dev_active = 0;
    g_kick_dev_n_bounds = 0;
    g_kick_hbm_tiled_stiff = 0;
    g_kick_hbm_tile_slots = 0;
    g_kick_dev_int_tile_base = 0;
    g_kick_dev_i2_tile_base = 0;
    g_kick_dev_ring_split_valid = 0;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    g_kick_dev_long_stride = 0;
    g_kick_wire_map_ready = false;
    g_kick_pipeline = {};
#endif
    hydro_substep_dev_cache_set_defer_out_dl(0);
    if(g_kick_host_exp_buf) {
        if(g_kick_host_exp_pinned) {gizmo_gpu_free_pinned_host(g_kick_host_exp_buf);}
        else                       {free(g_kick_host_exp_buf);}
        g_kick_host_exp_buf = nullptr; g_kick_host_exp_pinned = 0; g_kick_host_exp_cap = 0;
    }
    if(g_kick_host_chunk_buf) {free(g_kick_host_chunk_buf); g_kick_host_chunk_buf = nullptr; g_kick_host_chunk_cap_bytes = 0;}
    if(g_kick_host_warn_pin) {gizmo_gpu_free_pinned_host(g_kick_host_warn_pin); g_kick_host_warn_pin = nullptr;}
    if(g_kick_host_part_meta_pin) {gizmo_gpu_free_pinned_host(g_kick_host_part_meta_pin); g_kick_host_part_meta_pin = nullptr;}
    transport_substep_kick_exp_lookup_release();
    std::vector<int>().swap(g_kick_export_rows);
    std::vector<int>().swap(g_kick_interior_rows);
    std::vector<int>().swap(g_kick_cell_idx);
    std::vector<int>().swap(g_kick_row_to_exp_slot);
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    std::vector<int>().swap(g_kick_exp_long_ids);
    std::vector<int>().swap(g_kick_int_long_ids);
#endif
    std::vector<uint8_t>().swap(g_kick_is_exp_scratch);
}

static void transport_substep_kick_hbm_device_release(int already_fenced = 0, int free_dev_pool = 0)
{
    transport_substep_kick_drain_dual_streams("transport_substep_kick_hbm_device_release");
    hydro_substep_dev_cache_clear_pending_boundary_publish();
    const int need_free_dev = free_dev_pool || (transport_substep_kick_dev_pool_bytes() > GIZMO_KICK_DEV_RETAIN_CAP_BYTES);
    const int has_dev_ptrs = (g_kick_dev_warn_flags || g_kick_dev_part_meta || g_kick_dev_cidx
                              || g_kick_dev_row_to_exp_slot
                              || g_kick_dev_int_rows || g_kick_dev_exp_rows
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
                              || g_kick_dev_ring1_bmp || g_kick_dev_i1_rows || g_kick_dev_i2_rows
                              || g_kick_dev_tile_to_row || g_kick_dev_bucket_hist
#endif
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                              || g_kick_dev_long_ids
#endif
                              || g_kick_dev_raw_buf || g_kick_dev_exp_buf || g_kick_dev_ir_cache
                              || g_kick_dev_dyn || g_kick_dev_static) ? 1 : 0;
    if(!already_fenced && (g_kick_hbm_active || g_kick_host_dyn_h2d_inflight || (need_free_dev && has_dev_ptrs))) {
        transport_substep_kick_release_fence_checked("transport_substep_kick_hbm_device_release");
        g_kick_host_dyn_h2d_inflight = 0;
        hydro_substep_dev_cache_note_stream_fenced();
    } else if(already_fenced) {
        g_kick_host_dyn_h2d_inflight = 0;
    }
    if(need_free_dev) {
        transport_substep_kick_dev_free_unfenced();
    }
    g_kick_exp_ht_mask = 0;
    g_kick_exp_use_sorted = 0;
    g_kick_exp_lookup_deferred = 0;
    g_kick_row_maps_valid = 0;
    g_kick_dev_partitioned = 0;
    g_kick_dev_cidx_is_dev_active = 0;
    g_kick_dev_n_bounds = 0;
    g_kick_hbm_tiled_stiff = 0;
    g_kick_hbm_tile_slots = 0;
    g_kick_dev_int_tile_base = 0;
    g_kick_dev_i2_tile_base = 0;
    g_kick_dev_ring_split_valid = 0;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    g_kick_dev_long_stride = 0;
    g_kick_long_ids_valid = false;
    g_kick_exp_long_ids.clear();
    g_kick_int_long_ids.clear();
    g_kick_wire_map_ready = false;
    g_kick_pipeline = {};
#endif
    g_kick_exp_ht_key.clear();
    g_kick_exp_ht_val.clear();
    g_kick_exp_sorted.clear();
    g_kick_hbm_active = 0;
    g_kick_hbm_rows   = 0;
    g_kick_hbm_exp_n  = 0;
    g_kick_host_exp_high_n = 0;
    g_kick_hbm_dirty  = 0;
    g_kick_exp_dl_pending = 0;
    g_kick_exp_dev_dirty_hi = 0;
    g_kick_warn_async_pending = 0;
    g_kick_last_n_act = 0;
    g_kick_export_rows.clear();
    g_kick_interior_rows.clear();
    g_kick_cell_idx.clear();
    g_kick_row_to_exp_slot.clear();
    g_kick_is_exp_scratch.clear();
    hydro_substep_dev_cache_set_defer_out_dl(0);

    const size_t exp_b = (size_t)g_kick_host_exp_cap    * sizeof(struct transport_substep_kick_ghost_export);
    const size_t pin_b = g_kick_host_exp_pinned ? exp_b : 0;
    if(pin_b > GIZMO_KICK_PINNED_RETAIN_CAP_BYTES) {
        if(g_kick_host_exp_buf && g_kick_host_exp_pinned) {
            gizmo_gpu_free_pinned_host(g_kick_host_exp_buf);
            g_kick_host_exp_buf = nullptr; g_kick_host_exp_pinned = 0; g_kick_host_exp_cap = 0;
        }
    }
    const size_t cur_exp_b = (size_t)g_kick_host_exp_cap * sizeof(struct transport_substep_kick_ghost_export);
    const size_t lookup_b  = (g_kick_exp_ht_key.capacity() + g_kick_exp_ht_val.capacity()
                              + g_kick_export_rows.capacity() + g_kick_interior_rows.capacity()
                              + g_kick_cell_idx.capacity()
                              + g_kick_row_to_exp_slot.capacity()) * sizeof(int)
                             + g_kick_is_exp_scratch.capacity() * sizeof(uint8_t)
                             + g_kick_exp_sorted.capacity() * sizeof(std::pair<int, int>)
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                             + (g_kick_exp_long_ids.capacity() + g_kick_int_long_ids.capacity()) * sizeof(int)
#endif
                             ;
    if(cur_exp_b + g_kick_host_chunk_cap_bytes + lookup_b > GIZMO_KICK_HOST_RETAIN_CAP_BYTES) {
        if(g_kick_host_chunk_buf) {free(g_kick_host_chunk_buf); g_kick_host_chunk_buf = nullptr; g_kick_host_chunk_cap_bytes = 0;}
        transport_substep_kick_exp_lookup_release();
        std::vector<int>().swap(g_kick_export_rows);
        std::vector<int>().swap(g_kick_interior_rows);
        std::vector<int>().swap(g_kick_cell_idx);
        std::vector<int>().swap(g_kick_row_to_exp_slot);
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
        std::vector<int>().swap(g_kick_exp_long_ids);
        std::vector<int>().swap(g_kick_int_long_ids);
#endif
        std::vector<uint8_t>().swap(g_kick_is_exp_scratch);
        if(cur_exp_b > GIZMO_KICK_HOST_RETAIN_CAP_BYTES) {
            /* Mid-run host cap trim: release buffers only, keeping the registered halo stream
             * alive until final teardown (transport_substep_kick_hbm_release_all). */
            transport_substep_kick_hbm_release_all();
        }
    }
}

int transport_substep_kick_hbm_is_active(void) {return g_kick_hbm_active;}

static bool transport_substep_kick_materialize_host_maps(bool need_cell_idx, bool need_export_rows)
{
    if(!g_kick_dev_partitioned) {return true;}
    if(need_cell_idx && (int)g_kick_cell_idx.size() < g_kick_hbm_rows && g_kick_hbm_rows > 0) {
        const int *d_src = nullptr;
        if(g_kick_dev_cidx_is_dev_active) {
            int csr_rows = 0, out_rows = 0, cslots = 0, cact = 0, cpack = 0;
            int *dev_act = nullptr;
            void *dout = nullptr, *dcells = nullptr;
            hydro_substep_dev_cache_get_kick_views(&csr_rows, &dev_act, &dout, &out_rows,
                                                   &dcells, &cslots, &cact, &cpack);
            if(dev_act && csr_rows >= g_kick_hbm_rows) {d_src = dev_act;}
        } else {
            d_src = g_kick_dev_cidx;
        }
        if(!d_src) {return false;}
        try {g_kick_cell_idx.resize((size_t)g_kick_hbm_rows);}
        catch(const std::bad_alloc &) {return false;}
        if(!gizmo_gpu_copy_from_device_staged(g_kick_cell_idx.data(), d_src,
                                              (size_t)g_kick_hbm_rows * sizeof(int))) {
            g_kick_cell_idx.clear();
            return false;
        }
    }
    if(need_export_rows && g_kick_hbm_exp_n > 0 && (int)g_kick_export_rows.size() < g_kick_hbm_exp_n) {
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
        const int *d_exp_src = g_kick_hbm_tiled_stiff ? g_kick_dev_tile_to_row : g_kick_dev_exp_rows;
#else
        const int *d_exp_src = g_kick_dev_exp_rows;
#endif
        if(!d_exp_src) {return false;}
        try {g_kick_export_rows.resize((size_t)g_kick_hbm_exp_n);}
        catch(const std::bad_alloc &) {return false;}
        if(!gizmo_gpu_copy_from_device_staged(g_kick_export_rows.data(), d_exp_src,
                                              (size_t)g_kick_hbm_exp_n * sizeof(int))) {
            g_kick_export_rows.clear();
            return false;
        }
    }
    return true;
}

static int transport_substep_kick_hbm_flush_and_release_impl(struct particle_data *P_host,
                                                             struct gas_cell_data *CellP_host,
                                                             bool publish_stiff_hint)
{
    transport_substep_kick_drain_dual_streams("transport_substep_kick_hbm_flush");
    if(!g_kick_hbm_active) {return 1;}
    const int n_rows = g_kick_hbm_rows;
    int did_fence = 0;
    int flush_ok = 1;
    const bool flush_in_place_eligible = (gizmo_particle_storage_is_device_resident() != 0
                                          && P_host == P && CellP_host == CellP
                                          && g_kick_dev_static != nullptr);
    if(g_kick_hbm_dirty && n_rows > 0 && !flush_in_place_eligible && g_kick_dev_partitioned) {
        (void)transport_substep_kick_materialize_host_maps(/*need_cell_idx=*/true, /*need_export_rows=*/false);
    }
    const int have_cell_idx = flush_in_place_eligible || ((int)g_kick_cell_idx.size() >= n_rows);
    if(g_kick_hbm_dirty && n_rows > 0) {
        if(P_host == nullptr || CellP_host == nullptr
           || g_kick_dev_dyn == nullptr || !have_cell_idx) {
            gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: missing host/device pointer with dirty state",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(did_fence);
            return 0;
        }
        bool host_stiff_ready = false;
        auto unpack_kick_dyn_range = [&](const struct transport_substep_kick_dyn_tile *src_dyn, int row_off, int cnt) {
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
            if(publish_stiff_hint && P_host == P && CellP_host == CellP && cnt > 0 && !host_stiff_ready) {
                particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_TIMEBIN), "tsub_kick_flush_stiff_host");
                host_stiff_ready = true;
            }
#endif
            const int *cidx = g_kick_cell_idx.data() + row_off;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
            for(int q = 0; q < cnt; q++) {
                const int i = cidx[q];
                if(i < 0) {continue;}
                const int lane = q & kick_tile_mask;
                const struct transport_substep_kick_dyn_tile &kd = src_dyn[q >> kick_tile_shift];
#if !TSUB_KICK_TRACK_ET
                const bool ran_kick = (get_particle_timestep_in_physical(i, P_host) > 0.0);
#endif
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    CellP_host[i].Rad_E_gamma[kf]      = kd.Rad_E_gamma[kf][lane];
                    CellP_host[i].Rad_E_gamma_Pred[kf] = kd.Rad_E_gamma[kf][lane];
                    CellP_host[i].Rad_Flux[kf]         = kd.Rad_Flux[kf].load(lane);
                    CellP_host[i].Rad_Flux_Pred[kf]    = kd.Rad_Flux[kf].load(lane);
#if TSUB_KICK_TRACK_ET
                    CellP_host[i].ET[kf]               = kd.ET[kf].load(lane);
#else
                    if(ran_kick) {CellP_host[i].ET[kf].set_isotropic(1. / 3.);}
#endif
                    CellP_host[i].Dt_Rad_E_gamma[kf]   = kd.Last_Dt_Rad_E_gamma[kf][lane];
                }
                CellP_host[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = kd.Rad_Kappa_IR[lane];
                CellP_host[i].Radiation_Temperature           = kd.Radiation_Temperature[lane];
                CellP_host[i].Dust_Temperature                = kd.Dust_Temperature[lane];
                CellP_host[i].Dt_Rad_E_gamma_T_weighted_IR    = kd.Last_Dt_Rad_E_gamma_T_weighted_IR[lane];
                P_host[i].Vel = kd.Vel.load(lane);
                P_host[i].dp  = kd.dp.load(lane);
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
                if(P_host == P) {host_walk_shadow_update_particle(i);}
#endif
#ifdef COOLING
                CellP_host[i].InternalEnergy_FromIR_Pending   = kd.InternalEnergy_FromIR_Pending[lane];
#endif
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                if(publish_stiff_hint && kd.kick_sub_count[lane] > 0) {
                    const int cnt_sub = (int)kd.kick_sub_count[lane];
                    const int obs = IMIN(254, ((int)kd.kick_excess_evals[lane] * 4 + cnt_sub / 2) / cnt_sub);
                    CellP_host[i].KickStiffnessHint = transport_subcycle_ema_update(CellP_host[i].KickStiffnessHint, obs);
                }
#endif
            }
        };

        void *pin_slots[2] = {NULL, NULL};
        size_t pin_slot_bytes = 0;
        /* D2H chunks start at tile boundaries. The last transfer includes the
         * padded lanes, which the unpack loop never visits. */
        const size_t dyn_sz = sizeof(struct transport_substep_kick_dyn_tile);
        const bool flush_in_place_gpu = (gizmo_particle_storage_is_device_resident() != 0
                                         && P_host == P && CellP_host == CellP
                                         && g_kick_dev_static != nullptr);
        const int can_stream_flush = !flush_in_place_gpu
            && gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &pin_slot_bytes)
            && pin_slot_bytes >= dyn_sz + 64;

        int warn_h[2] = {0, 0};
        if(g_kick_hbm_tiled_stiff && !flush_in_place_gpu) {
            gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: tiled-stiff layout requires in-place GPU flush",
                                          __FILE__, __LINE__, __FUNCTION__);
            flush_ok = 0;
        } else if(flush_in_place_gpu) {
            /* Single-fence in-HBM GPU scatter: guard scatter on device via volatile kwarn[0]
             * so fatal warnings write 0 bytes to P/CellP/shadow, enqueue warn D2H right after,
             * and execute ONE fence instead of two. */
            Kokkos::DefaultExecutionSpace exec;
            int scatter_err = 0;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
            struct KickStiffPhaseGuard {
                bool active = false;
                particle_arena::DevicePhase phase = {};
                void begin() {
                    phase = particle_arena::device_begin(
                        particle_arena::fields(particle_arena::FG_TIMEBIN),
                        particle_arena::fields(particle_arena::FG_TIMEBIN),
                        "tsub_kick_flush_stiff");
                    active = true;
                }
                void commit() {
                    if(active) {particle_arena::device_end(phase); active = false;}
                }
                ~KickStiffPhaseGuard() {
                    if(active) {particle_arena::device_cancel(phase); active = false;}
                }
            } stiff_phase_guard;
#endif
            const int n_flush_slots = g_kick_hbm_tiled_stiff ? g_kick_hbm_tile_slots : n_rows;
            try {
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                if(publish_stiff_hint) {stiff_phase_guard.begin();}
#endif
                const struct transport_substep_kick_static_tile *kstat = g_kick_dev_static;
                const struct transport_substep_kick_dyn_tile *kdyn = g_kick_dev_dyn;
                const volatile int *kwarn = g_kick_dev_warn_flags;
                struct particle_data *P_d = P_host;
                struct gas_cell_data *CellP_d = CellP_host;
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
                int shadow_n = 0;
                HostWalkShadowParticle *shadow = host_walk_shadow_writable_ptr(&shadow_n);
#endif
                Kokkos::parallel_for(g_tsub_kick_flush_inplace_lbl,
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_flush_slots),
                    KOKKOS_LAMBDA(const int q) {
                        if(kwarn && kwarn[0] > 0) {return;}
                        const int lane = q & kick_tile_mask;
                        const int i = kstat[q >> kick_tile_shift].cell_idx[lane];
                        if(i < 0) {return;}
                        const struct transport_substep_kick_dyn_tile &kd = kdyn[q >> kick_tile_shift];
#if !TSUB_KICK_TRACK_ET
                        const bool ran_kick = (get_particle_timestep_in_physical(i, P_d) > 0.0);
#endif
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            CellP_d[i].Rad_E_gamma[kf]      = kd.Rad_E_gamma[kf][lane];
                            CellP_d[i].Rad_E_gamma_Pred[kf] = kd.Rad_E_gamma[kf][lane];
                            CellP_d[i].Rad_Flux[kf]         = kd.Rad_Flux[kf].load(lane);
                            CellP_d[i].Rad_Flux_Pred[kf]    = kd.Rad_Flux[kf].load(lane);
#if TSUB_KICK_TRACK_ET
                            CellP_d[i].ET[kf]               = kd.ET[kf].load(lane);
#else
                            if(ran_kick) {CellP_d[i].ET[kf].set_isotropic(1. / 3.);}
#endif
                            CellP_d[i].Dt_Rad_E_gamma[kf]   = kd.Last_Dt_Rad_E_gamma[kf][lane];
                        }
                        CellP_d[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = kd.Rad_Kappa_IR[lane];
                        CellP_d[i].Radiation_Temperature           = kd.Radiation_Temperature[lane];
                        CellP_d[i].Dust_Temperature                = kd.Dust_Temperature[lane];
                        CellP_d[i].Dt_Rad_E_gamma_T_weighted_IR    = kd.Last_Dt_Rad_E_gamma_T_weighted_IR[lane];
                        P_d[i].Vel = kd.Vel.load(lane);
#if defined(COMPUTE_JERK_IN_GRAVTREE) || defined(SINK_DYNFRICTION_FROMTREE)
                        if(shadow && i < shadow_n) {
                            for(int k = 0; k < 3; ++k) {shadow[i].Vel[k] = kd.Vel.component[k][lane];}
                        }
#endif
                        P_d[i].dp  = kd.dp.load(lane);
#ifdef COOLING
                        CellP_d[i].InternalEnergy_FromIR_Pending   = kd.InternalEnergy_FromIR_Pending[lane];
#endif
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                        if(publish_stiff_hint && kd.kick_sub_count[lane] > 0) {
                            const int cnt_sub = (int)kd.kick_sub_count[lane];
                            const int obs = IMIN(254, ((int)kd.kick_excess_evals[lane] * 4 + cnt_sub / 2) / cnt_sub);
                            CellP_d[i].KickStiffnessHint = transport_subcycle_ema_update(CellP_d[i].KickStiffnessHint, obs);
                        }
#endif
                    });
                if(g_kick_dev_warn_flags) {
                    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(warn_h, 2);
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dw_v(g_kick_dev_warn_flags, 2);
                    Kokkos::deep_copy(exec, hw_v, dw_v);
                }
                exec.fence(g_tsub_kick_flush_inplace_fence_lbl);
            } catch(const std::exception &) {
                scatter_err = 1;
                try { exec.fence(g_tsub_kick_err_recover_lbl); }
                catch(const std::exception &re) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_flush: in-place scatter recovery fence failed: %s", re.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_flush: in-place scatter recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            } catch(...) {
                scatter_err = 1;
                try { exec.fence(g_tsub_kick_err_recover_lbl); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_flush: in-place scatter recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            }
            did_fence = 1;
            g_kick_host_dyn_h2d_inflight = 0;
            const int hydro_def_err = hydro_substep_dev_cache_note_stream_fenced();
            const int gpu_err = gizmo_gpu_check_last_error("tsub_kick_flush_inplace", n_flush_slots, -1) | hydro_def_err;
            if(scatter_err || gpu_err) {
                if(!gpu_err) {
                    gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: in-place GPU scatter or warn D2H failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                flush_ok = 0;
            } else if(warn_h[0] > 0) {
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "transport_substep_kick_hbm: Task=%d encountered %d non-finite post-kick Rad_E_gamma or invalid kick-row events; stopping before publishing corrupt state",
                         ThisTask, warn_h[0]);
                PRINT_WARNING("%s\n", msg);
                gizmo_request_controlled_stop(7718, msg, __FILE__, __LINE__, __FUNCTION__);
                flush_ok = 0;
            } else {
                if(warn_h[1] > 0) {
                    PRINT_WARNING("transport_substep_kick_hbm: Task=%d encountered %d extreme radiation momentum back-reaction cell-substep events (mom_fac <= 0 or > 2).\n", ThisTask, warn_h[1]);
                }
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                if(publish_stiff_hint) {
                    stiff_phase_guard.commit();
                }
#endif
            }
        } else if(can_stream_flush) {
            Kokkos::DefaultExecutionSpace exec;
            int pre_copy_err = 0;
            try {
                if(g_kick_dev_warn_flags) {
                    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(warn_h, 2);
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dw_v(g_kick_dev_warn_flags, 2);
                    Kokkos::deep_copy(exec, hw_v, dw_v);
                }
            } catch(const std::exception &) {
                pre_copy_err = 1;
            }
            try { exec.fence(g_tsub_kick_flush_lbl); }
            catch(...) {
                pre_copy_err = 1;
                try { exec.fence(g_tsub_kick_err_recover_lbl); }
                catch(const std::exception &re) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_flush: pre-flush recovery fence failed: %s", re.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_flush: pre-flush recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            }
            did_fence = 1;
            g_kick_host_dyn_h2d_inflight = 0;
            const int hydro_def_err = hydro_substep_dev_cache_note_stream_fenced();
            const int pre_err = gizmo_gpu_check_last_error("transport_substep_kick_hbm_flush", n_rows, -1) | hydro_def_err;
            if(pre_copy_err || pre_err) {
                if(!pre_err) {
                    gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: warn-flag D2H failed; withholding state scatter",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                flush_ok = 0;
            } else if(warn_h[0] > 0) {
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "transport_substep_kick_hbm: Task=%d encountered %d non-finite post-kick Rad_E_gamma or invalid kick-row events; stopping before publishing corrupt state",
                         ThisTask, warn_h[0]);
                PRINT_WARNING("%s\n", msg);
                gizmo_request_controlled_stop(7718, msg, __FILE__, __LINE__, __FUNCTION__);
                flush_ok = 0;
            } else {
                if(warn_h[1] > 0) {
                    PRINT_WARNING("transport_substep_kick_hbm: Task=%d encountered %d extreme radiation momentum back-reaction cell-substep events (mom_fac <= 0 or > 2).\n", ThisTask, warn_h[1]);
                }
                const int chunk_max = (int)(pin_slot_bytes / dyn_sz) * kick_tile_rows;
                GizmoGpuEvent ev[2];
                const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
                if(!have_ev) {ev[0].destroy(); ev[1].destroy();}
                int ev_ok[2] = {0, 0};
                int d2h_err = 0;
                int off = 0, slot = 0;
                int cur_off = 0, cur_cnt = (n_rows < chunk_max) ? n_rows : chunk_max;
                auto issue_d2h = [&](int s, int r_off, int cnt) -> int {
                    try {
                        Kokkos::deep_copy(exec,
                            Kokkos::View<struct transport_substep_kick_dyn_tile*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>((struct transport_substep_kick_dyn_tile *) pin_slots[s], kick_tile_count(cnt)),
                            Kokkos::View<const struct transport_substep_kick_dyn_tile*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_kick_dev_dyn + (r_off >> kick_tile_shift), kick_tile_count(cnt)));
                    } catch(const std::exception &) {
                        return 1;
                    }
                    ev_ok[s] = (have_ev && ev[s].record(exec) == 0) ? 1 : 0;
                    return 0;
                };
                if(issue_d2h(0, cur_off, cur_cnt) != 0) {d2h_err = 1;}
                off = cur_cnt;
                while(!d2h_err && cur_cnt > 0) {
                    const int next_slot = slot ^ 1;
                    const int next_off = off;
                    const int next_cnt = (off < n_rows) ? ((n_rows - off < chunk_max) ? (n_rows - off) : chunk_max) : 0;
                    if(next_cnt > 0) {
                        if(issue_d2h(next_slot, next_off, next_cnt) != 0) {d2h_err = 1; break;}
                        off += next_cnt;
                    }
                    if(ev_ok[slot]) {
                        if(ev[slot].synchronize() != 0) {d2h_err = 1; break;}
                    } else {
                        try { exec.fence("tsub_kick_flush_chunk"); }
                        catch(const std::exception &) { d2h_err = 1; break; }
                    }
                    ev_ok[slot] = 0;
                    if(gizmo_gpu_check_last_error("tsub_kick_flush_chunk", cur_cnt, cur_off)) {d2h_err = 1; break;}
                    unpack_kick_dyn_range((const struct transport_substep_kick_dyn_tile *) pin_slots[slot], cur_off, cur_cnt);
                    slot = next_slot;
                    cur_off = next_off;
                    cur_cnt = next_cnt;
                }
                if(d2h_err) {
                    flush_ok = 0;
                    try { exec.fence(g_tsub_kick_err_recover_lbl); }
                    catch(const std::exception &e) {
                        char fmsg[256];
                        snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_flush: streamed D2H recovery fence failed: %s", e.what());
                        gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                    } catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_flush: streamed D2H recovery fence failed",
                                                       __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: streamed D2H failed; stopping after incomplete state scatter",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
                if(have_ev) {ev[0].destroy(); ev[1].destroy();}
            }
        } else {
            /* Non-streamed fallback: drain stream, check warn flags, then read back g_kick_dev_dyn
             * in bounded (<= 8 MiB) chunks using the pageable host chunk buffer pre-allocated in
             * prepare via gizmo_gpu_copy_from_device_staged() (bounded direct D2H with checked
             * recovery fencing when pinned staging is unavailable, avoiding any full-n_rows alloc). */
            Kokkos::DefaultExecutionSpace exec;
            int pre_copy_err = 0;
            try {
                if(g_kick_dev_warn_flags) {
                    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(warn_h, 2);
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dw_v(g_kick_dev_warn_flags, 2);
                    Kokkos::deep_copy(exec, hw_v, dw_v);
                }
            } catch(const std::exception &) {
                pre_copy_err = 1;
            }
            try { exec.fence(g_tsub_kick_flush_lbl); }
            catch(...) {
                pre_copy_err = 1;
                try { exec.fence(g_tsub_kick_err_recover_lbl); }
                catch(const std::exception &re) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_flush: fallback recovery fence failed: %s", re.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_flush: fallback recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            }
            did_fence = 1;
            g_kick_host_dyn_h2d_inflight = 0;
            const int hydro_def_err = hydro_substep_dev_cache_note_stream_fenced();
            const int ferr = gizmo_gpu_check_last_error("transport_substep_kick_hbm_flush", n_rows, -1) | hydro_def_err;
            if(pre_copy_err || ferr) {
                flush_ok = 0;
                if(!ferr) {
                    gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: fallback warn-flag D2H failed; withholding state scatter",
                                                  __FILE__, __LINE__, __FUNCTION__);
                }
            } else if(warn_h[0] > 0) {
                flush_ok = 0;
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "transport_substep_kick_hbm: Task=%d encountered %d non-finite post-kick Rad_E_gamma or invalid kick-row events; stopping before publishing corrupt state",
                         ThisTask, warn_h[0]);
                PRINT_WARNING("%s\n", msg);
                gizmo_request_controlled_stop(7718, msg, __FILE__, __LINE__, __FUNCTION__);
            } else {
                if(warn_h[1] > 0) {
                    PRINT_WARNING("transport_substep_kick_hbm: Task=%d encountered %d extreme radiation momentum back-reaction cell-substep events (mom_fac <= 0 or > 2).\n", ThisTask, warn_h[1]);
                }
                void *tmp_chunk = nullptr;
                void *chunk_mem = g_kick_host_chunk_buf;
                size_t chunk_cap_b = g_kick_host_chunk_cap_bytes;
                if(chunk_mem == nullptr || chunk_cap_b < dyn_sz) {
                    const size_t full_b = kick_tile_count(n_rows) * dyn_sz;
                    const size_t want_b = (full_b < GIZMO_KICK_RAW_CHUNK_CAP_BYTES) ? full_b : GIZMO_KICK_RAW_CHUNK_CAP_BYTES;
                    const size_t alloc_b = (want_b > dyn_sz) ? want_b : dyn_sz;
                    tmp_chunk = malloc(alloc_b);
                    if(tmp_chunk) {chunk_mem = tmp_chunk; chunk_cap_b = alloc_b;}
                }
                if(chunk_mem == nullptr || chunk_cap_b < dyn_sz) {
                    flush_ok = 0;
                    gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: bounded fallback chunk alloc failed; cannot write back device state",
                                                  __FILE__, __LINE__, __FUNCTION__);
                } else {
                    const int fb_chunk_max = (int)(chunk_cap_b / dyn_sz) * kick_tile_rows;
                    int fb_d2h_err = 0;
                    struct transport_substep_kick_dyn_tile *h_dyn = (struct transport_substep_kick_dyn_tile *) chunk_mem;
                    for(int off = 0; off < n_rows; off += fb_chunk_max) {
                        const int cnt = (n_rows - off < fb_chunk_max) ? (n_rows - off) : fb_chunk_max;
                        if(!gizmo_gpu_copy_from_device_staged(h_dyn, g_kick_dev_dyn + (off >> kick_tile_shift), kick_tile_count(cnt) * dyn_sz)) {
                            fb_d2h_err = 1;
                            break;
                        }
                        if(gizmo_gpu_check_last_error("tsub_kick_flush_fb_chunk", cnt, off)) {
                            fb_d2h_err = 1;
                            break;
                        }
                        unpack_kick_dyn_range(h_dyn, off, cnt);
                    }
                    if(fb_d2h_err) {
                        flush_ok = 0;
                        gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_flush: fallback chunked D2H failed; stopping after incomplete state scatter",
                                                      __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                if(tmp_chunk) {free(tmp_chunk);}
            }
        }
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
        if(host_stiff_ready) {
            particle_arena::note_host_write(particle_arena::fields(particle_arena::FG_TIMEBIN));
        }
#endif
        (void)host_stiff_ready;
    }
    transport_substep_kick_hbm_device_release(did_fence);
    return flush_ok;
}

int transport_substep_kick_hbm_flush_and_release(struct particle_data *P_host, struct gas_cell_data *CellP_host)
{
    return transport_substep_kick_hbm_flush_and_release_impl(P_host, CellP_host, /*publish_stiff_hint=*/false);
}

static int transport_substep_kick_build_exp_lookup(const int *cell_idx_map, int n_rows,
                                                   bool skip_budget_gate = false,
                                                   size_t budget_override_bytes = SIZE_MAX)
{
    const int q_exp = (int)g_kick_export_rows.size();
    g_kick_exp_lookup_deferred = 0;
    if(q_exp <= 0) {return 1;}
    if(!cell_idx_map || n_rows <= 0) {return 0;}
    try {
        const size_t base_host_b =
            (size_t)g_kick_host_exp_cap * sizeof(struct transport_substep_kick_ghost_export)
            + (g_kick_export_rows.capacity() + g_kick_interior_rows.capacity()
               + g_kick_cell_idx.capacity() + g_kick_row_to_exp_slot.capacity()) * sizeof(int)
            + g_kick_is_exp_scratch.capacity() * sizeof(uint8_t);
        const size_t lookup_budget_b = (budget_override_bytes != SIZE_MAX)
            ? budget_override_bytes
            : ((base_host_b < GIZMO_KICK_HOST_RETAIN_CAP_BYTES)
                ? (GIZMO_KICK_HOST_RETAIN_CAP_BYTES - base_host_b) : 0);
        const size_t sorted_bytes = (size_t)q_exp * sizeof(std::pair<int, int>);
        size_t ht_sz = 16;
        while(ht_sz < (size_t)q_exp * 2ULL && ht_sz <= (SIZE_MAX >> 1)) {ht_sz <<= 1;}
        const bool ht_sz_ok = (ht_sz >= (size_t)q_exp * 2ULL)
                           && (ht_sz <= (size_t)UINT32_MAX)
                           && (ht_sz <= SIZE_MAX / (2ULL * sizeof(int)));
        const size_t ht_bytes = ht_sz_ok ? (ht_sz * 2ULL * sizeof(int)) : SIZE_MAX;
        int use_sorted_lookup = 0;
        if(ht_bytes <= lookup_budget_b) {
            std::vector<std::pair<int, int>>().swap(g_kick_exp_sorted);
            g_kick_exp_ht_key.assign(ht_sz, -1);
            g_kick_exp_ht_val.assign(ht_sz, -1);
            const uint32_t mask = (uint32_t)(ht_sz - 1);
            g_kick_exp_ht_mask = mask;
            int *ht_key_p = g_kick_exp_ht_key.data();
            int *ht_val_p = g_kick_exp_ht_val.data();
            const int *exp_rows_data = g_kick_export_rows.data();
            const int ht_threaded = gizmo_host_threads_take(HOST_THREAD_BOOKKEEPING, q_exp);
            if(ht_threaded) {
                int ht_overflow = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int q = 0; q < q_exp; q++) {
                    if(__atomic_load_n(&ht_overflow, __ATOMIC_RELAXED)) {continue;}
                    const int row = exp_rows_data[q];
                    const int ci = (row >= 0 && row < n_rows) ? cell_idx_map[row] : -1;
                    if(ci < 0) {continue;}
                    uint32_t h = gizmo_hash_slot_u32(ci) & mask;
                    int probes = 0;
                    for(;;) {
                        int expected = -1;
                        if(__atomic_compare_exchange_n(&ht_key_p[h], &expected, ci, /*weak=*/false,
                                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                            ht_val_p[h] = q;
                            break;
                        }
                        if(++probes >= KICK_HT_MAX_PROBE) {
                            __atomic_store_n(&ht_overflow, 1, __ATOMIC_RELAXED);
                            break;
                        }
                        h = (h + 1u) & mask;
                    }
                }
                if(ht_overflow) {use_sorted_lookup = 1;}
            } else {
                for(int q = 0; q < q_exp; q++) {
                    const int row = exp_rows_data[q];
                    const int ci = (row >= 0 && row < n_rows) ? cell_idx_map[row] : -1;
                    if(ci < 0) {continue;}
                    uint32_t h = gizmo_hash_slot_u32(ci) & mask;
                    int probes = 0;
                    while(ht_key_p[h] != -1) {
                        if(++probes >= KICK_HT_MAX_PROBE) {use_sorted_lookup = 1; break;}
                        h = (h + 1u) & mask;
                    }
                    if(use_sorted_lookup) {break;}
                    ht_key_p[h] = ci;
                    ht_val_p[h] = q;
                }
            }
        } else if(skip_budget_gate || sorted_bytes <= lookup_budget_b) {
            use_sorted_lookup = 1;
        } else {
            transport_substep_kick_exp_lookup_release();
            return 0;
        }
        if(use_sorted_lookup) {
            transport_substep_kick_exp_lookup_release();
            if(!skip_budget_gate && sorted_bytes > lookup_budget_b) {return 0;}
            g_kick_exp_sorted.reserve((size_t)q_exp);
            for(int q = 0; q < q_exp; q++) {
                const int row = g_kick_export_rows[(size_t)q];
                const int ci = (row >= 0 && row < n_rows) ? cell_idx_map[row] : -1;
                if(ci >= 0) {g_kick_exp_sorted.push_back(std::make_pair(ci, q));}
            }
            std::sort(g_kick_exp_sorted.begin(), g_kick_exp_sorted.end(),
                      [](const std::pair<int, int> &a, const std::pair<int, int> &b) { return a.first < b.first; });
            g_kick_exp_use_sorted = 1;
        }
        return 1;
    } catch(const std::bad_alloc &) {
        transport_substep_kick_exp_lookup_release();
        return 0;
    }
}

static bool transport_substep_kick_ensure_host_exp(int need_cap)
{
    if(need_cap <= 0) {return true;}
    if(g_kick_host_exp_buf && g_kick_host_exp_cap >= need_cap) {return true;}
    if(g_kick_host_exp_buf) {
        if(g_kick_host_exp_pinned) {gizmo_gpu_free_pinned_host(g_kick_host_exp_buf);}
        else                       {free(g_kick_host_exp_buf);}
        g_kick_host_exp_buf = nullptr; g_kick_host_exp_pinned = 0; g_kick_host_exp_cap = 0;
    }
    const size_t exp_buf_bytes = (size_t)need_cap * sizeof(struct transport_substep_kick_ghost_export);
    g_kick_host_exp_buf = (struct transport_substep_kick_ghost_export *) gizmo_gpu_alloc_pinned_host(exp_buf_bytes, "tsub_kick_host_exp");
    if(g_kick_host_exp_buf) {g_kick_host_exp_pinned = 1; g_kick_host_exp_cap = need_cap; return true;}
    g_kick_host_exp_buf = (struct transport_substep_kick_ghost_export *) malloc(exp_buf_bytes);
    if(g_kick_host_exp_buf) {g_kick_host_exp_cap = need_cap; return true;}
    return false;
}

int transport_substep_kick_hbm_prepare(struct particle_data *P_host, struct gas_cell_data *CellP_host,
                                       const int *active_indices, int n_rows_all, [[maybe_unused]] unsigned wire_classes,
                                       [[maybe_unused]] const struct transport_level_rows *levels_opt)
{
    transport_substep_kick_hbm_device_release(/*already_fenced=*/0, /*free_dev_pool=*/0);
    // The packed first-compact cache carries the admission decision through to the kick.
    if(n_rows_all <= 0) {return 0;}
    int csr_rows = 0, out_rows = 0, cells_slots = 0, cells_active = 0, cells_packed = 0;
    int *dev_active = nullptr;
    void *dev_out = nullptr, *dev_cells = nullptr;
    hydro_substep_dev_cache_get_kick_views(&csr_rows, &dev_active, &dev_out, &out_rows,
                                           &dev_cells, &cells_slots, &cells_active, &cells_packed);
    if(!cells_active || !cells_packed || !dev_active || !dev_out || !dev_cells || n_rows_all > csr_rows || n_rows_all > out_rows) {
        return 0;
    }

    const bool in_place_gpu = (gizmo_particle_storage_is_device_resident() != 0
                               && P_host == P && CellP_host == CellP);
    const bool can_dev_part = in_place_gpu && !gizmo_gpu_is_host_backend()
        && (NTask == 1
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
            || (ghost_refresh_stride_plan_gpu_direct_ready()
                && hydro_substep_dev_cache_can_pack_ghosts_device_pre_kick())
#endif
           );
    if(!can_dev_part && active_indices == nullptr) {return 0;}

    struct KickAcqGuard {
        int &flag;
        explicit KickAcqGuard(int &f) : flag(f) { flag = 1; }
        ~KickAcqGuard() { flag = 0; }
    } kick_acq_guard(g_kick_pool_acquiring);

    /* Identify the exact subset of active rows that appear in this rank's MPI ghost send list
     * using either the 100%-GPU device-resident bitmap+scan partition (zero host active-row
     * materialization, zero D2H of ghost send slots) or the host fallback membership set.
     * Sorted by row index aa so any substep's prefix [0, n_act) maps to a contiguous prefix. */
    g_kick_export_rows.clear();
    g_kick_interior_rows.clear();
    g_kick_exp_ht_mask = 0;
    g_kick_exp_use_sorted = 0;
    g_kick_exp_ht_key.clear();
    g_kick_exp_ht_val.clear();
    g_kick_exp_sorted.clear();
    g_kick_exp_lookup_deferred = 0;
    g_kick_row_maps_valid = 0;
    g_kick_dev_partitioned = 0;
    g_kick_dev_cidx_is_dev_active = 0;
    g_kick_dev_n_bounds = 0;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    g_kick_dev_long_stride = 0;
    g_kick_wire_map_ready = false;
    g_kick_pipeline = {};
#endif
    int has_exp_map = 0;
    int dev_n_exp = 0;
    int dev_n_int = 0;
    bool row_to_export_uploaded = false;
    int *cidx_ptr = nullptr;

    if(can_dev_part) {
        /* 100%-GPU partition path: pre-scan flags, partition active rows into export/interior
         * via single Kokkos::parallel_scan against the epoch-cached device send bitmap, and
         * partition long rows on GPU. Only 51 ints (204 B) of prefix counts cross D2H. */
        int scan_flags = hydro_substep_dev_cache_first_kick_flags(n_rows_all);
        int scan_err = 0;
        if(scan_flags < 0) {
            scan_flags = 0;
            try {
                Kokkos::DefaultExecutionSpace scan_exec;
                const int *d_act = dev_active;
                const struct particle_data *P_d = P_host;
                const struct gas_cell_data *CellP_d = CellP_host;
                const int num_part_k = NumPart;
                const int n_gas_k = N_gas;
                const int cslots_k = cells_slots;
                Kokkos::parallel_reduce("tsub_kick_prescan_inplace",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(scan_exec, 0, n_rows_all),
                    KOKKOS_LAMBDA(const int aa, int &l_flags) {
                        l_flags |= transport_kick_row_flag(d_act[aa], P_d, CellP_d, num_part_k, n_gas_k, cslots_k);
                    }, Kokkos::BOr<int>(scan_flags));
                if(gizmo_gpu_check_last_error("tsub_kick_prescan_inplace", n_rows_all, 0)) {
                    scan_err = 1;
                }
            } catch(const std::exception &) {
                scan_err = 1;
            }
        }
        if(scan_err) {
            try { Kokkos::fence(g_tsub_kick_err_recover_lbl); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "transport_substep_kick_hbm_prepare: in-place pre-scan recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001,
                "transport_substep_kick_hbm_prepare: in-place pre-scan failed",
                __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(1);
            return 0;
        }
        const int any_bad_idx = (scan_flags & TSUB_KICK_BAD_INDEX) != 0;
        const int any_oob     = (scan_flags & TSUB_KICK_OUTSIDE_CELLS) != 0;
        const int any_split   = (scan_flags & TSUB_KICK_SPLIT_COOLING) != 0;
        if(any_bad_idx) {
            gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_prepare: out-of-range active particle index",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release();
            return 0;
        }
        if(any_split || any_oob) {
            transport_substep_kick_hbm_device_release();
            return 0;
        }

        struct KickPartBounds {
            int n;
            int row[17];
        } kbounds = {};
        if(levels_opt && levels_opt->n_classes > 0) {
            const int nc = (levels_opt->n_classes < 16) ? levels_opt->n_classes : 16;
            for(int c = 0; c < nc; ++c) {
                const int r = levels_opt->row_end[c];
                if(r > 0 && r < n_rows_all && (kbounds.n == 0 || r > kbounds.row[kbounds.n - 1])) {
                    kbounds.row[kbounds.n++] = r;
                }
            }
        }
        if(kbounds.n == 0 || kbounds.row[kbounds.n - 1] < n_rows_all) {
            kbounds.row[kbounds.n++] = n_rows_all;
        }

        const int stamp_span = (N_gas > 0 && N_gas < cells_slots) ? N_gas : cells_slots;
        const unsigned char *d_send_bmp = nullptr;
        int bmp_span = 0;
        bool dev_check_exp = false;
        bool soft_decline = false;
        if(NTask > 1 && stamp_span > 0 && ghost_get_send_home_count() > 0) {
            d_send_bmp = ghost_send_home_device_bitmap(stamp_span, &bmp_span);
            if(!d_send_bmp || bmp_span <= 0) {
                soft_decline = true;
            } else {
                if(bmp_span > stamp_span) {bmp_span = stamp_span;}
                dev_check_exp = true;
            }
        }

        const bool need_cidx_filter = (scan_flags & TSUB_KICK_INELIGIBLE) != 0;
        bool part_fenced = false;
        auto fence_before_part_free = [&]() {
            if(!part_fenced) {
                transport_substep_kick_release_fence_checked("tsub_kick_part_grow");
                part_fenced = true;
            }
        };
        if(!soft_decline) {
            constexpr bool kick_part_pin_ok =
                Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
            const size_t row_arr_b = (size_t)n_rows_all * sizeof(int);
            const size_t meta_b    = (size_t)GIZMO_KICK_PART_META_INTS * sizeof(int);
            const bool need_er   = dev_check_exp && (!g_kick_dev_exp_rows || g_kick_dev_exp_rows_cap < n_rows_all);
            const bool need_ir   = dev_check_exp && (!g_kick_dev_int_rows || g_kick_dev_int_rows_cap < n_rows_all);
            const bool need_r2e  = dev_check_exp && (!g_kick_dev_row_to_exp_slot || g_kick_dev_row_to_exp_cap < n_rows_all);
            const bool need_meta = dev_check_exp && !kick_part_pin_ok && !g_kick_dev_part_meta;
            const bool need_cidx = need_cidx_filter && (!g_kick_dev_cidx || g_kick_dev_cidx_cap < n_rows_all);
            const size_t part_add_b = (need_er ? row_arr_b : 0)
                                    + (need_ir ? row_arr_b : 0)
                                    + (need_r2e ? row_arr_b : 0)
                                    + (need_meta ? meta_b : 0)
                                    + (need_cidx ? row_arr_b : 0);
            if(part_add_b > 0 && !gizmo_device_has_room(part_add_b, 0.5)) {
                soft_decline = true;
            } else {
                if(need_er) {
                    if(g_kick_dev_exp_rows) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_exp_rows); g_kick_dev_exp_rows = nullptr; g_kick_dev_exp_rows_cap = 0;}
                    g_kick_dev_exp_rows = (int *)gizmo_gpu_alloc_device(row_arr_b, "tsub_kick_dev_exp_rows");
                    if(g_kick_dev_exp_rows) {g_kick_dev_exp_rows_cap = n_rows_all;}
                }
                if(need_ir) {
                    if(g_kick_dev_int_rows) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_int_rows); g_kick_dev_int_rows = nullptr; g_kick_dev_int_rows_cap = 0;}
                    g_kick_dev_int_rows = (int *)gizmo_gpu_alloc_device(row_arr_b, "tsub_kick_dev_int_rows");
                    if(g_kick_dev_int_rows) {g_kick_dev_int_rows_cap = n_rows_all;}
                }
                if(need_r2e) {
                    if(g_kick_dev_row_to_exp_slot) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_row_to_exp_slot); g_kick_dev_row_to_exp_slot = nullptr; g_kick_dev_row_to_exp_cap = 0;}
                    g_kick_dev_row_to_exp_slot = (int *)gizmo_gpu_alloc_device(row_arr_b, "tsub_kick_dev_r2e");
                    if(g_kick_dev_row_to_exp_slot) {g_kick_dev_row_to_exp_cap = n_rows_all;}
                }
                if(need_meta) {
                    g_kick_dev_part_meta = (int *)gizmo_gpu_alloc_device(meta_b, "tsub_kick_dev_part_meta");
                }
                if(dev_check_exp && !g_kick_host_part_meta_pin) {
                    g_kick_host_part_meta_pin = (int *)gizmo_gpu_alloc_pinned_host(meta_b, "tsub_kick_host_part_meta");
                }
                if(need_cidx) {
                    if(g_kick_dev_cidx) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_cidx); g_kick_dev_cidx = nullptr; g_kick_dev_cidx_cap = 0;}
                    g_kick_dev_cidx = (int *)gizmo_gpu_alloc_device(row_arr_b, "tsub_kick_dev_cidx");
                    if(g_kick_dev_cidx) {g_kick_dev_cidx_cap = n_rows_all;}
                }
                if((dev_check_exp && (!g_kick_dev_exp_rows || !g_kick_dev_int_rows || !g_kick_dev_row_to_exp_slot
                                      || (!kick_part_pin_ok && !g_kick_dev_part_meta) || !g_kick_host_part_meta_pin))
                   || (need_cidx_filter && !g_kick_dev_cidx)) {
                    soft_decline = true;
                }
            }
        }

        if(!soft_decline) {
            constexpr bool kick_part_pin_ok =
                Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, GIZMO_KOKKOS_PINNED_HOST_SPACE>::accessible;
            Kokkos::DefaultExecutionSpace pexec;
            using DevInt = Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            using PinInt = Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            const int *d_act = dev_active;
            int *d_cidx_out = need_cidx_filter ? g_kick_dev_cidx : nullptr;
            const struct particle_data *P_d = P_host;
            const int num_part_k = NumPart;
            int part_err = 0;
            if(dev_check_exp) {
                int *d_exp_out = g_kick_dev_exp_rows;
                int *d_int_out = g_kick_dev_int_rows;
                int *d_r2e_out = g_kick_dev_row_to_exp_slot;
                int *d_meta    = kick_part_pin_ok ? g_kick_host_part_meta_pin : g_kick_dev_part_meta;
#if GIZMO_TSUB_KICK_DUAL_STREAM
                const int64_t *d_csr_off = nullptr;
                const int64_t *d_csr_ps  = nullptr;
                const int     *d_csr_ngb = nullptr;
                int csr_rows_now = 0;
                hydro_substep_dev_cache_get_csr_views(&d_csr_off, &d_csr_ps, &d_csr_ngb, &csr_rows_now);
                bool run_ring_part = (n_rows_all >= 256 && d_csr_off != nullptr && d_csr_ngb != nullptr
                                      && csr_rows_now >= n_rows_all && stamp_span > 0);
                if(run_ring_part) {
                    const size_t ring_row_b = (size_t)n_rows_all * sizeof(int);
                    const bool need_rb = (!g_kick_dev_ring1_bmp || g_kick_dev_ring1_bmp_cap < stamp_span);
                    const bool need_i1 = (!g_kick_dev_i1_rows || g_kick_dev_i1_rows_cap < n_rows_all);
                    const bool need_i2 = (!g_kick_dev_i2_rows || g_kick_dev_i2_rows_cap < n_rows_all);
                    const size_t ring_add_b = (need_rb ? (size_t)stamp_span : 0)
                                            + (need_i1 ? ring_row_b : 0)
                                            + (need_i2 ? ring_row_b : 0);
                    if(ring_add_b > 0 && !gizmo_device_has_room(ring_add_b, 0.5)) {
                        run_ring_part = false;
                    } else {
                        if(need_rb) {
                            if(g_kick_dev_ring1_bmp) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_ring1_bmp); g_kick_dev_ring1_bmp = nullptr; g_kick_dev_ring1_bmp_cap = 0;}
                            g_kick_dev_ring1_bmp = (unsigned char *)gizmo_gpu_alloc_device((size_t)stamp_span, "tsub_kick_dev_ring1_bmp");
                            if(g_kick_dev_ring1_bmp) {g_kick_dev_ring1_bmp_cap = stamp_span;}
                        }
                        if(need_i1) {
                            if(g_kick_dev_i1_rows) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_i1_rows); g_kick_dev_i1_rows = nullptr; g_kick_dev_i1_rows_cap = 0;}
                            g_kick_dev_i1_rows = (int *)gizmo_gpu_alloc_device(ring_row_b, "tsub_kick_dev_i1_rows");
                            if(g_kick_dev_i1_rows) {g_kick_dev_i1_rows_cap = n_rows_all;}
                        }
                        if(need_i2) {
                            if(g_kick_dev_i2_rows) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_i2_rows); g_kick_dev_i2_rows = nullptr; g_kick_dev_i2_rows_cap = 0;}
                            g_kick_dev_i2_rows = (int *)gizmo_gpu_alloc_device(ring_row_b, "tsub_kick_dev_i2_rows");
                            if(g_kick_dev_i2_rows) {g_kick_dev_i2_rows_cap = n_rows_all;}
                        }
                        run_ring_part = (g_kick_dev_ring1_bmp != nullptr && g_kick_dev_ring1_bmp_cap >= stamp_span
                                         && g_kick_dev_i1_rows != nullptr && g_kick_dev_i1_rows_cap >= n_rows_all
                                         && g_kick_dev_i2_rows != nullptr && g_kick_dev_i2_rows_cap >= n_rows_all);
                    }
                }
#endif
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                const bool have_long_meta = hydro_substep_long_row_ids_valid(n_rows_all);
                int n_long = 0;
                const int *d_sub_long = have_long_meta ? hydro_substep_long_row_ids_device(n_rows_all, &n_long) : nullptr;
                bool run_long_part = false;
                if(have_long_meta && n_long > 0 && d_sub_long != nullptr) {
                    const size_t need_long_cap = (size_t)n_long * 2ULL;
                    if(need_long_cap > g_kick_dev_long_cap && gizmo_device_has_room(need_long_cap * sizeof(int), 0.5)) {
                        if(g_kick_dev_long_ids) {fence_before_part_free(); gizmo_gpu_free_device_unfenced(g_kick_dev_long_ids);}
                        g_kick_dev_long_ids = (int *)gizmo_gpu_alloc_device(need_long_cap * sizeof(int), "tsub_kick_dev_long_ids");
                        g_kick_dev_long_cap = g_kick_dev_long_ids ? need_long_cap : 0;
                    }
                    run_long_part = (g_kick_dev_long_ids != nullptr && g_kick_dev_long_cap >= need_long_cap);
                }
#endif
                try {
                    if constexpr (kick_part_pin_ok) {
                        memset(g_kick_host_part_meta_pin, 0, (size_t)GIZMO_KICK_PART_META_INTS * sizeof(int));
                    } else {
                        Kokkos::deep_copy(pexec, DevInt(d_meta, (size_t)GIZMO_KICK_PART_META_INTS), 0);
                    }
                    Kokkos::parallel_scan("tsub_kick_part_dev",
                        Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(pexec, 0, n_rows_all),
                        KOKKOS_LAMBDA(const int aa, int &running, const bool final) {
                            const int i = d_act[aa];
                            const int is_e = (i >= 0 && i < bmp_span && d_send_bmp[i] != 0) ? 1 : 0;
                            if(final) {
                                const int w = running;
                                const int w_after = w + is_e;
                                if(is_e) {
                                    d_exp_out[w] = aa;
                                    d_r2e_out[aa] = w;
                                } else {
                                    d_int_out[aa - w] = aa;
                                    d_r2e_out[aa] = -1;
                                }
                                if(d_cidx_out) {
                                    d_cidx_out[aa] = (i >= 0 && i < num_part_k && P_d[i].Type == 0 && P_d[i].Mass > 0) ? i : -1;
                                }
                                for(int bk = 0; bk < kbounds.n; ++bk) {
                                    if(aa + 1 == kbounds.row[bk]) {
                                        d_meta[bk] = w_after;
                                    }
                                }
                            }
                            running += is_e;
                        });
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                    if(run_long_part) {
                        int *d_long_out = g_kick_dev_long_ids;
                        const int long_stride = n_long;
                        Kokkos::parallel_scan("tsub_kick_part_long_dev",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(pexec, 0, n_long),
                            KOKKOS_LAMBDA(const int k, int &running, const bool final) {
                                const int row = d_sub_long[k];
                                const int is_e = (d_r2e_out[row] >= 0) ? 1 : 0;
                                if(final) {
                                    const int we = running;
                                    const int we_after = we + is_e;
                                    const int wi = k - we;
                                    const int wi_after = (k + 1) - we_after;
                                    if(is_e) {
                                        d_long_out[we] = row;
                                    } else {
                                        d_long_out[long_stride + wi] = row;
                                    }
                                    const int next_row = (k + 1 < n_long) ? d_sub_long[k + 1] : n_rows_all;
                                    for(int bk = 0; bk < kbounds.n; ++bk) {
                                        const int B = kbounds.row[bk];
                                        if(row < B && B <= next_row) {
                                            d_meta[17 + bk] = we_after;
                                            d_meta[34 + bk] = wi_after;
                                        }
                                    }
                                }
                                running += is_e;
                            });
                    }
#endif
#if GIZMO_TSUB_KICK_DUAL_STREAM
                    if(run_ring_part) {
                        unsigned char *d_ring1 = g_kick_dev_ring1_bmp;
                        int *d_i1_out = g_kick_dev_i1_rows;
                        int *d_i2_out = g_kick_dev_i2_rows;
                        Kokkos::deep_copy(pexec,
                            Kokkos::View<unsigned char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_ring1, (size_t)stamp_span),
                            (unsigned char)0);
                        /* Pass 1: every boundary row marks all of its local CSR neighbors as 1-ring interior. */
                        Kokkos::parallel_for("tsub_kick_mark_ring1_dev",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(pexec, 0, n_rows_all),
                            KOKKOS_LAMBDA(const int aa) {
                                if(d_r2e_out[aa] < 0) {return;}
                                const int64_t begin = d_csr_off[aa];
                                const int64_t end   = d_csr_off[aa + 1];
                                const int64_t pair_shift = d_csr_ps ? (d_csr_ps[aa] - begin) : 0;
                                for(int64_t idx = begin; idx < end; ++idx) {
                                    const int j = d_csr_ngb[idx + pair_shift];
                                    if(j >= 0 && j < stamp_span) {d_ring1[j] = (unsigned char)1u;}
                                }
                            });
                        /* Pass 2: partition interior rows into I_1 (touches B or ghost in either direction)
                         * and I_2 (deep interior, zero edges to B or ghosts across all stride levels). */
                        const int n_int_tot = n_rows_all;
                        Kokkos::parallel_scan("tsub_kick_part_i1_i2_dev",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(pexec, 0, n_int_tot),
                            KOKKOS_LAMBDA(const int q, int &running, const bool final) {
                                const int tot_exp = d_meta[kbounds.n - 1];
                                const int tot_int = n_rows_all - tot_exp;
                                int is_i1 = 0;
                                int aa = -1;
                                if(q < tot_int) {
                                    aa = d_int_out[q];
                                    const int i = d_act[aa];
                                    is_i1 = (i >= 0 && i < stamp_span && d_ring1[i] != 0) ? 1 : 0;
                                    if(!is_i1) {
                                        const int64_t begin = d_csr_off[aa];
                                        const int64_t end   = d_csr_off[aa + 1];
                                        const int64_t pair_shift = d_csr_ps ? (d_csr_ps[aa] - begin) : 0;
                                        for(int64_t idx = begin; idx < end; ++idx) {
                                            const int j = d_csr_ngb[idx + pair_shift];
                                            if(j < 0 || j >= stamp_span || (j < bmp_span && d_send_bmp[j] != 0)) {
                                                is_i1 = 1;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if(final && q < tot_int) {
                                    const int w = running;
                                    const int w_after = w + is_i1;
                                    if(is_i1) {
                                        d_i1_out[w] = aa;
                                    } else {
                                        d_i2_out[q - w] = aa;
                                    }
                                    for(int bk = 0; bk < kbounds.n; ++bk) {
                                        if(q + 1 == kbounds.row[bk] - d_meta[bk]) {
                                            d_meta[51 + bk] = w_after;
                                        }
                                    }
                                }
                                running += is_i1;
                            });
                    }
#endif
                    if constexpr (!kick_part_pin_ok) {
                        Kokkos::deep_copy(pexec,
                            PinInt(g_kick_host_part_meta_pin, (size_t)GIZMO_KICK_PART_META_INTS),
                            DevInt(d_meta, (size_t)GIZMO_KICK_PART_META_INTS));
                    }
                    pexec.fence("tsub_kick_part_dev_fence");
                    if(gizmo_gpu_check_last_error("tsub_kick_part_dev", n_rows_all, 0) != 0) {
                        part_err = 1;
                    }
                } catch(...) {
                    part_err = 1;
                }
                if(part_err) {
                    try { pexec.fence(g_tsub_kick_err_recover_lbl); }
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "transport_substep_kick_hbm_prepare: device partition recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                    gizmo_request_controlled_stop(90009001,
                        "transport_substep_kick_hbm_prepare: device partition failed",
                        __FILE__, __LINE__, __FUNCTION__);
                    transport_substep_kick_hbm_device_release(1);
                    return 0;
                }
                g_kick_dev_n_bounds = kbounds.n;
                for(int bk = 0; bk < kbounds.n; ++bk) {
                    g_kick_dev_bound_rows[bk] = kbounds.row[bk];
                    g_kick_dev_bound_exp[bk]  = g_kick_host_part_meta_pin[bk];
#if GIZMO_TSUB_KICK_DUAL_STREAM
                    g_kick_dev_bound_i1[bk]   = run_ring_part ? g_kick_host_part_meta_pin[51 + bk]
                                                              : (kbounds.row[bk] - g_kick_host_part_meta_pin[bk]);
#else
                    g_kick_dev_bound_i1[bk]   = kbounds.row[bk] - g_kick_host_part_meta_pin[bk];
#endif
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                    g_kick_dev_bound_exp_long[bk] = run_long_part ? g_kick_host_part_meta_pin[17 + bk] : 0;
                    g_kick_dev_bound_int_long[bk] = run_long_part ? g_kick_host_part_meta_pin[34 + bk] : 0;
#endif
                }
#if GIZMO_TSUB_KICK_DUAL_STREAM
                g_kick_dev_ring_split_valid = run_ring_part ? 1 : 0;
#else
                g_kick_dev_ring_split_valid = 0;
#endif
                dev_n_exp = g_kick_dev_bound_exp[kbounds.n - 1];
                dev_n_int = n_rows_all - dev_n_exp;
                has_exp_map = (dev_n_exp > 0) ? 1 : 0;
                row_to_export_uploaded = (dev_n_exp > 0);
                g_kick_exp_lookup_deferred = (dev_n_exp > 0) ? 1 : 0;
                g_kick_row_maps_valid = (dev_n_int > 0) ? 1 : 0;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                if(have_long_meta && n_long == 0) {
                    g_kick_long_ids_valid = true;
                    g_kick_dev_long_stride = 0;
                } else if(run_long_part) {
                    g_kick_long_ids_valid = true;
                    g_kick_dev_long_stride = n_long;
                } else {
                    g_kick_long_ids_valid = false;
                    g_kick_dev_long_stride = 0;
                }
#endif
            } else {
                if(d_cidx_out) {
                    try {
                        Kokkos::parallel_for("tsub_kick_cidx_filter_dev",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(pexec, 0, n_rows_all),
                            KOKKOS_LAMBDA(const int aa) {
                                const int i = d_act[aa];
                                d_cidx_out[aa] = (i >= 0 && i < num_part_k && P_d[i].Type == 0 && P_d[i].Mass > 0) ? i : -1;
                            });
                        if(GizmoGpuEvent::error_pending()) {part_err = 1;}
                    } catch(...) {
                        part_err = 1;
                    }
                    if(part_err) {
                        try { pexec.fence(g_tsub_kick_err_recover_lbl); }
                        catch(...) {
                            gizmo_fatal_hard_exit_reviewed(90009003,
                                "transport_substep_kick_hbm_prepare: device cidx filter recovery fence failed",
                                __FILE__, __LINE__, __FUNCTION__);
                        }
                        gizmo_request_controlled_stop(90009001,
                            "transport_substep_kick_hbm_prepare: device cidx filter failed",
                            __FILE__, __LINE__, __FUNCTION__);
                        transport_substep_kick_hbm_device_release(1);
                        return 0;
                    }
                }
                g_kick_dev_n_bounds = kbounds.n;
                for(int bk = 0; bk < kbounds.n; ++bk) {
                    g_kick_dev_bound_rows[bk] = kbounds.row[bk];
                    g_kick_dev_bound_exp[bk]  = 0;
                    g_kick_dev_bound_i1[bk]   = kbounds.row[bk];
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                    g_kick_dev_bound_exp_long[bk] = 0;
                    g_kick_dev_bound_int_long[bk] = 0;
#endif
                }
                g_kick_dev_ring_split_valid = 0;
                dev_n_exp = 0;
                dev_n_int = 0;
                has_exp_map = 0;
                row_to_export_uploaded = false;
                g_kick_exp_lookup_deferred = 0;
                g_kick_row_maps_valid = 0;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                g_kick_long_ids_valid = false;
                g_kick_dev_long_stride = 0;
#endif
            }
            g_kick_dev_cidx_is_dev_active = need_cidx_filter ? 0 : 1;
            g_kick_dev_partitioned = 1;
        } else if(active_indices == nullptr) {
            transport_substep_kick_hbm_device_release();
            return 0;
        }
    }

    if(!g_kick_dev_partitioned) {
    int send_status = 0;
    int stamp_span = 0;
    if(NTask > 1) {
        const int max_cold_send = (n_rows_all <= INT_MAX / 4) ? (n_rows_all * 4) : INT_MAX;
        send_status = ghost_send_home_lookup_status(max_cold_send);
        if(send_status < 0) {
            return 0; /* cold send-list exceeds active-work cap, or table exceeded cap/OOM'd: decline HBM kick prep cleanly */
        }
        stamp_span = (N_gas > 0 && N_gas < cells_slots) ? N_gas : cells_slots;
    }
    const int check_exp = (NTask > 1 && send_status > 0 && stamp_span > 0) ? 1 : 0;

    /* Fused pre-scan: populate compact g_kick_cell_idx (4 B/row), detect any operator-split
     * cooling cell, and mark exported rows in one pass over active_indices. Evaluate is_exp
     * BEFORE any kick-eligibility continue so the exported row set is identical to the
     * separate scan (preserving invalid-export sentinel writes on rejected kick rows). */
    int any_split = 0;
    int any_oob = 0;
    int any_bad_idx = 0;
    int q_exp_cnt = 0;
    try {
        g_kick_cell_idx.resize((size_t)n_rows_all);
        if(check_exp) {g_kick_is_exp_scratch.resize((size_t)n_rows_all);}
    } catch(const std::bad_alloc &) {
        transport_substep_kick_hbm_device_release();
        return 0;
    }
    cidx_ptr = g_kick_cell_idx.data();
    uint8_t *is_exp_p = check_exp ? g_kick_is_exp_scratch.data() : nullptr;
    if(in_place_gpu) {
        /* In-HBM GPU pre-scan over dev_active (already in HBM): zero host-IF reads of P/CellP. */
        int scan_flags = hydro_substep_dev_cache_first_kick_flags(n_rows_all);
        int scan_err = 0;
        if(scan_flags < 0) {
            scan_flags = 0;
            try {
                Kokkos::DefaultExecutionSpace scan_exec;
                const int *d_act = dev_active;
                const struct particle_data *P_d = P_host;
                const struct gas_cell_data *CellP_d = CellP_host;
                const int num_part_k = NumPart;
                const int n_gas_k = N_gas;
                const int cslots_k = cells_slots;
                Kokkos::parallel_reduce("tsub_kick_prescan_inplace",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(scan_exec, 0, n_rows_all),
                    KOKKOS_LAMBDA(const int aa, int &l_flags) {
                        l_flags |= transport_kick_row_flag(d_act[aa], P_d, CellP_d, num_part_k, n_gas_k, cslots_k);
                    }, Kokkos::BOr<int>(scan_flags));
                if(gizmo_gpu_check_last_error("tsub_kick_prescan_inplace", n_rows_all, 0)) {
                    scan_err = 1;
                }
            } catch(const std::exception &) {
                scan_err = 1;
            }
        }
        if(scan_err) {
            try { Kokkos::fence(g_tsub_kick_err_recover_lbl); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "transport_substep_kick_hbm_prepare: in-place pre-scan recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001,
                "transport_substep_kick_hbm_prepare: in-place pre-scan failed",
                __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(1);
            return 0;
        }
        any_bad_idx = (scan_flags & TSUB_KICK_BAD_INDEX) != 0;
        any_oob     = (scan_flags & TSUB_KICK_OUTSIDE_CELLS) != 0;
        any_split   = (scan_flags & TSUB_KICK_SPLIT_COOLING) != 0;
        if(!any_bad_idx && !any_oob && !any_split) {
            if(!(scan_flags & TSUB_KICK_INELIGIBLE)) {
                /* Common case: every active row is valid live gas -> g_kick_cell_idx == active_indices. */
                memcpy(cidx_ptr, active_indices, (size_t)n_rows_all * sizeof(int));
            } else {
                // Only the filtered row IDs cross to the host for export metadata.
                const size_t cidx_bytes = (size_t)n_rows_all * sizeof(int);
                auto *filtered = static_cast<int *>(gizmo_gpu_alloc_shared(cidx_bytes, "tsub_kick_cidx"));
                if(!filtered) {
                    transport_substep_kick_hbm_device_release();
                    return 0;
                }
                Kokkos::DefaultExecutionSpace exec;
                bool ok = false;
                try {
                    const struct particle_data *p = P_host;
                    const int num_part = NumPart;
                    Kokkos::parallel_for("tsub_kick_cidx_filter", Kokkos::RangePolicy<>(exec, 0, n_rows_all),
                        KOKKOS_LAMBDA(int aa) {
                            const int i = dev_active[aa];
                            filtered[aa] = (i >= 0 && i < num_part && p[i].Type == 0 && p[i].Mass > 0) ? i : -1;
                        });
                    exec.fence("tsub_kick_cidx_filter_fence");
                    ok = gizmo_gpu_check_last_error("tsub_kick_cidx_filter", n_rows_all, 0) == 0;
                } catch(...) {
                    try { exec.fence(g_tsub_kick_err_recover_lbl); }
                    catch(...) {
                        gizmo_fatal_hard_exit_reviewed(90009003,
                            "transport_substep_kick_hbm_prepare: cidx filter recovery fence failed",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                if(ok) {memcpy(cidx_ptr, filtered, cidx_bytes);}
                Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(filtered);
                if(!ok) {
                    gizmo_request_controlled_stop(90009001, "transport kick row filter failed",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    transport_substep_kick_hbm_device_release();
                    return 0;
                }
            }
            if(check_exp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:q_exp_cnt) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows_all))
#endif
                for(int aa = 0; aa < n_rows_all; aa++) {
                    const int i = active_indices[aa];
                    const uint8_t e = (i >= 0 && i < stamp_span && ghost_send_home_contains(i)) ? (uint8_t)1 : (uint8_t)0;
                    is_exp_p[aa] = e;
                    q_exp_cnt += (int)e;
                }
            }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:any_split,any_oob,any_bad_idx) reduction(+:q_exp_cnt) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows_all))
#endif
    for(int aa = 0; aa < n_rows_all; aa++) {
        const int i = active_indices[aa];
        if(check_exp) {
            const uint8_t e = (i >= 0 && i < stamp_span && ghost_send_home_contains(i)) ? (uint8_t)1 : (uint8_t)0;
            is_exp_p[aa] = e;
            q_exp_cnt += (int)e;
        }
        if(i < 0) {
            cidx_ptr[aa] = -1;
            continue;
        }
        if(i >= NumPart) {
            any_bad_idx |= 1;
            cidx_ptr[aa] = -1;
            continue;
        }
        if(P_host[i].Type != 0 || !(P_host[i].Mass > 0)) {
            cidx_ptr[aa] = -1;
            continue;
        }
        if(i >= N_gas) {
            any_bad_idx |= 1;
            cidx_ptr[aa] = -1;
            continue;
        }
        if(i >= cells_slots) {
            any_oob |= 1;
            cidx_ptr[aa] = -1;
            continue;
        }
#ifdef COOLING
        if(CellP_host[i].CoolingIsOperatorSplitThisTimestep != 0) {
            any_split |= 1;
            cidx_ptr[aa] = -1;
            continue;
        }
#endif
        cidx_ptr[aa] = i;
    }
    }
    if(any_bad_idx) {
        gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_prepare: out-of-range active particle index",
                                      __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_device_release();
        return 0;
    }
    if(any_split || any_oob) {
        transport_substep_kick_hbm_device_release();
        return 0;
    }

    g_kick_interior_rows.clear();
    g_kick_exp_lookup_deferred = 0;
    g_kick_row_maps_valid = 0;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    g_kick_wire_map_ready = false;
    g_kick_pipeline = {};
#endif
    if(check_exp && q_exp_cnt > 0) {
        try {
            const int q_int_cnt = n_rows_all - q_exp_cnt;
            g_kick_export_rows.resize((size_t)q_exp_cnt);
            g_kick_interior_rows.resize((size_t)(q_int_cnt > 0 ? q_int_cnt : 0));
            g_kick_row_to_exp_slot.resize((size_t)n_rows_all);
            int *exp_rows_p = g_kick_export_rows.data();
            int *int_rows_p = (q_int_cnt > 0) ? g_kick_interior_rows.data() : nullptr;
            int *r2e_p = g_kick_row_to_exp_slot.data();
            constexpr int kChunk = 4096;
            const int n_chunks = 1 + (n_rows_all - 1) / kChunk;
            if(n_chunks > 1 && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_rows_all)) {
                std::vector<int> chunk_cnt((size_t)n_chunks, 0);
                int *cc_p = chunk_cnt.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int c = 0; c < n_chunks; c++) {
                    const int a0 = c * kChunk;
                    const int rem = n_rows_all - a0;
                    const int a1 = a0 + ((rem < kChunk) ? rem : kChunk);
                    int cnt = 0;
                    for(int aa = a0; aa < a1; aa++) {cnt += (int)is_exp_p[aa];}
                    cc_p[c] = cnt;
                }
                int pref = 0;
                for(int c = 0; c < n_chunks; c++) {
                    const int cnt = cc_p[c];
                    cc_p[c] = pref;
                    pref += cnt;
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for(int c = 0; c < n_chunks; c++) {
                    const int a0 = c * kChunk;
                    const int rem = n_rows_all - a0;
                    const int a1 = a0 + ((rem < kChunk) ? rem : kChunk);
                    int w = cc_p[c];
                    int wi = a0 - w;
                    for(int aa = a0; aa < a1; aa++) {
                        if(is_exp_p[aa]) {
                            exp_rows_p[w] = aa;
                            r2e_p[aa] = w++;
                        } else {
                            if(int_rows_p) {int_rows_p[wi++] = aa;}
                            r2e_p[aa] = -1;
                        }
                    }
                }
            } else {
                int w = 0, wi = 0;
                for(int aa = 0; aa < n_rows_all; aa++) {
                    if(is_exp_p[aa]) {
                        exp_rows_p[w] = aa;
                        r2e_p[aa] = w++;
                    } else {
                        if(int_rows_p) {int_rows_p[wi++] = aa;}
                        r2e_p[aa] = -1;
                    }
                }
            }
            has_exp_map = 1;
            const int q_exp = q_exp_cnt;
            /* Always check host retention budget up front so decline happens cleanly before
             * HBM activation; defer constructing the host-fallback lookup table when GPU-direct
             * device packing is ready (materialized on demand in ensure_host_export). */
            const int proj_exp_cap = (g_kick_host_exp_cap > q_exp) ? g_kick_host_exp_cap : q_exp;
            const size_t base_host_b =
                (size_t)proj_exp_cap * sizeof(struct transport_substep_kick_ghost_export)
                + (g_kick_export_rows.capacity() + g_kick_interior_rows.capacity()
                   + g_kick_cell_idx.capacity() + g_kick_row_to_exp_slot.capacity()) * sizeof(int)
                + g_kick_is_exp_scratch.capacity() * sizeof(uint8_t);
            const size_t lookup_budget_b = (base_host_b < GIZMO_KICK_HOST_RETAIN_CAP_BYTES)
                ? (GIZMO_KICK_HOST_RETAIN_CAP_BYTES - base_host_b) : 0;
            const size_t sorted_bytes = (size_t)q_exp * sizeof(std::pair<int, int>);
            if(sorted_bytes > lookup_budget_b) {
                g_kick_export_rows.clear();
                g_kick_interior_rows.clear();
                transport_substep_kick_exp_lookup_release();
                return 0;
            }
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
            const int defer_lookup = (ghost_refresh_stride_plan_gpu_direct_ready()
                                      && hydro_substep_dev_cache_can_pack_ghosts_device_pre_kick()) ? 1 : 0;
#else
            const int defer_lookup = 0;
#endif
            if(defer_lookup) {
                g_kick_exp_ht_mask = 0;
                g_kick_exp_use_sorted = 0;
                g_kick_exp_lookup_deferred = 1;
            } else if(!transport_substep_kick_build_exp_lookup(cidx_ptr, n_rows_all, /*skip_budget_gate=*/false, lookup_budget_b)) {
                g_kick_export_rows.clear();
                g_kick_interior_rows.clear();
                transport_substep_kick_exp_lookup_release();
                return 0;
            }
        } catch(const std::bad_alloc &) {
            g_kick_export_rows.clear();
            g_kick_interior_rows.clear();
            transport_substep_kick_exp_lookup_release();
            return 0;
        }
    }
    } /* !g_kick_dev_partitioned */
    const int n_exp = g_kick_dev_partitioned ? dev_n_exp : (int)g_kick_export_rows.size();
    const int n_int = g_kick_dev_partitioned ? dev_n_int : (int)g_kick_interior_rows.size();
    bool want_tiled_stiff = false;
    int cand_int_tile_base = 0;
    int cand_i2_tile_base = 0;
    int cand_tile_slots = n_rows_all;
    int cand_n_i1 = n_int;
    int cand_n_i2 = 0;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    if(in_place_gpu && g_kick_dev_partitioned && g_kick_row_maps_valid
       && n_rows_all >= 256 && n_exp > 0 && n_int > 0
       && (levels_opt == nullptr || levels_opt->n_classes <= 16)
       && g_kick_dev_n_bounds > 0 && g_kick_dev_n_bounds <= 17
       && g_kick_dev_bound_rows[g_kick_dev_n_bounds - 1] == n_rows_all
       && g_kick_dev_bound_exp[g_kick_dev_n_bounds - 1] == n_exp
       && g_kick_dev_exp_rows != nullptr && g_kick_dev_int_rows != nullptr
       && g_kick_dev_row_to_exp_slot != nullptr) {
        want_tiled_stiff = true;
        cand_int_tile_base = (n_exp + kick_tile_mask) & ~kick_tile_mask;
        if(g_kick_dev_ring_split_valid && g_kick_dev_i1_rows && g_kick_dev_i2_rows) {
            cand_n_i1 = g_kick_dev_bound_i1[g_kick_dev_n_bounds - 1];
            cand_n_i2 = n_int - cand_n_i1;
        } else {
            cand_n_i1 = n_int;
            cand_n_i2 = 0;
        }
        cand_i2_tile_base = (cand_int_tile_base + cand_n_i1 + kick_tile_mask) & ~kick_tile_mask;
        cand_tile_slots = cand_i2_tile_base + cand_n_i2;
    }
#endif
    const size_t st_bytes  = kick_tile_count(cand_tile_slots) * sizeof(struct transport_substep_kick_static_tile);
    const size_t dyn_bytes = kick_tile_count(cand_tile_slots) * sizeof(struct transport_substep_kick_dyn_tile);
    const size_t ir_bytes  = kick_tile_count(cand_tile_slots) * sizeof(struct transport_substep_kick_ir_cache_tile);
    const size_t exp_buf_bytes  = (size_t)(n_exp > 0 ? n_exp : 1) * sizeof(struct transport_substep_kick_ghost_export);
    void *pin_slots[2] = {NULL, NULL};
    size_t pin_slot_bytes = 0;
    const size_t raw_sz = sizeof(struct transport_substep_kick_raw_in);
    const int can_stream = !in_place_gpu && gizmo_gpu_copy_staging_get_slots(&pin_slots[0], &pin_slots[1], &pin_slot_bytes)
                        && pin_slot_bytes >= raw_sz + 64;
    const size_t chunk_cap = can_stream
        ? ((pin_slot_bytes < GIZMO_KICK_RAW_CHUNK_CAP_BYTES) ? pin_slot_bytes : GIZMO_KICK_RAW_CHUNK_CAP_BYTES)
        : GIZMO_KICK_RAW_CHUNK_CAP_BYTES;
    int chunk_max = (int)(chunk_cap / raw_sz);
    if(chunk_max < 1) {chunk_max = 1;}
    if(chunk_max > n_rows_all) {chunk_max = n_rows_all;}
    const size_t raw_chunk_bytes = (size_t)chunk_max * raw_sz;

    const int need_row_alloc  = (!g_kick_dev_static || !g_kick_dev_dyn || !g_kick_dev_ir_cache || g_kick_dev_rows_cap < cand_tile_slots) ? 1 : 0;
    const int need_exp_alloc  = (n_exp > 0 && (!g_kick_dev_exp_buf || g_kick_dev_exp_cap < n_exp)) ? 1 : 0;
    const int need_warn_alloc = (!g_kick_dev_warn_flags) ? 1 : 0;
    const int need_raw_alloc  = (!in_place_gpu && (!g_kick_dev_raw_buf || g_kick_dev_raw_cap < chunk_max)) ? 1 : 0;
    const int need_r2e_alloc  = (in_place_gpu && has_exp_map && (!g_kick_dev_row_to_exp_slot || g_kick_dev_row_to_exp_cap < n_rows_all)) ? 1 : 0;
    const size_t r2e_bytes    = (in_place_gpu && has_exp_map) ? ((size_t)n_rows_all * sizeof(int)) : 0;
    const size_t base_inc_bytes = (need_row_alloc ? (st_bytes + dyn_bytes + ir_bytes) : 0)
                                + (need_exp_alloc ? exp_buf_bytes : 0)
                                + (need_warn_alloc ? 2 * sizeof(int) : 0)
                                + (need_r2e_alloc ? r2e_bytes : 0);
    if(need_row_alloc && (g_kick_dev_static || g_kick_dev_dyn || g_kick_dev_ir_cache)) {
        if(g_kick_dev_ir_cache) {gizmo_gpu_free_device_unfenced(g_kick_dev_ir_cache); g_kick_dev_ir_cache = nullptr;}
        if(g_kick_dev_dyn)      {gizmo_gpu_free_device_unfenced(g_kick_dev_dyn);      g_kick_dev_dyn = nullptr;}
        if(g_kick_dev_static)   {gizmo_gpu_free_device_unfenced(g_kick_dev_static);   g_kick_dev_static = nullptr;}
        g_kick_dev_rows_cap = 0;
    }
    if(need_exp_alloc && g_kick_dev_exp_buf) {
        gizmo_gpu_free_device_unfenced(g_kick_dev_exp_buf);
        g_kick_dev_exp_buf = nullptr;
        g_kick_dev_exp_cap = 0;
    }
    if(need_raw_alloc && g_kick_dev_raw_buf) {
        gizmo_gpu_free_device_unfenced(g_kick_dev_raw_buf);
        g_kick_dev_raw_buf = nullptr;
        g_kick_dev_raw_cap = 0;
    }
    if(need_r2e_alloc && g_kick_dev_row_to_exp_slot) {
        gizmo_gpu_free_device_unfenced(g_kick_dev_row_to_exp_slot);
        g_kick_dev_row_to_exp_slot = nullptr;
        g_kick_dev_row_to_exp_cap = 0;
    }
    const size_t inc_dev_bytes = base_inc_bytes + (need_raw_alloc ? raw_chunk_bytes : 0);
    if(inc_dev_bytes > 0 && !gizmo_device_has_room(inc_dev_bytes, 0.5)) {
        transport_substep_kick_hbm_device_release();
        return 0;
    }

    const bool defer_host_exp_alloc = in_place_gpu
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
        && (ghost_refresh_stride_plan_gpu_direct_ready() != 0)
#else
        && false
#endif
        ;
    if(n_exp > 0 && !defer_host_exp_alloc && !transport_substep_kick_ensure_host_exp(n_exp)) {
        transport_substep_kick_hbm_device_release();
        return 0;
    }

    if(need_row_alloc) {
        g_kick_dev_static   = (struct transport_substep_kick_static_tile *)   gizmo_gpu_alloc_device(st_bytes,  "tsub_kick_dev_static");
        g_kick_dev_dyn      = (struct transport_substep_kick_dyn_tile *)      gizmo_gpu_alloc_device(dyn_bytes, "tsub_kick_dev_dyn");
        g_kick_dev_ir_cache = (struct transport_substep_kick_ir_cache_tile *) gizmo_gpu_alloc_device(ir_bytes,  "tsub_kick_dev_ir_cache");
        g_kick_dev_rows_cap = (g_kick_dev_static && g_kick_dev_dyn && g_kick_dev_ir_cache) ? cand_tile_slots : 0;
    }
    if(need_warn_alloc) {
        g_kick_dev_warn_flags = (int *) gizmo_gpu_alloc_device(2 * sizeof(int), "tsub_kick_dev_warn");
    }
    if(need_exp_alloc) {
        g_kick_dev_exp_buf = (struct transport_substep_kick_ghost_export *) gizmo_gpu_alloc_device(exp_buf_bytes, "tsub_kick_dev_exp_buf");
        g_kick_dev_exp_cap = g_kick_dev_exp_buf ? n_exp : 0;
    }
    if(need_raw_alloc) {
        g_kick_dev_raw_buf = (struct transport_substep_kick_raw_in *) gizmo_gpu_alloc_device(raw_chunk_bytes, "tsub_kick_dev_raw_buf");
        g_kick_dev_raw_cap = g_kick_dev_raw_buf ? chunk_max : 0;
    }
    if(need_r2e_alloc) {
        g_kick_dev_row_to_exp_slot = (int *) gizmo_gpu_alloc_device(r2e_bytes, "tsub_kick_dev_r2e");
        g_kick_dev_row_to_exp_cap = g_kick_dev_row_to_exp_slot ? n_rows_all : 0;
    }
    if(!g_kick_dev_static || !g_kick_dev_dyn || !g_kick_dev_ir_cache || !g_kick_dev_warn_flags
       || (!in_place_gpu && !g_kick_dev_raw_buf)
       || (in_place_gpu && has_exp_map && !g_kick_dev_row_to_exp_slot)
       || (n_exp > 0 && !g_kick_dev_exp_buf)) {
        transport_substep_kick_hbm_device_release(/*already_fenced=*/0, /*free_dev_pool=*/1);
        return 0;
    }
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    if(want_tiled_stiff) {
        const size_t t2r_b = (size_t)cand_tile_slots * sizeof(int);
        const size_t hist_b = (size_t)GIZMO_KICK_STIFF_HIST_INTS * sizeof(int);
        const bool need_t2r = (!g_kick_dev_tile_to_row || g_kick_dev_tile_to_row_cap < cand_tile_slots);
        const bool need_hist = (!g_kick_dev_bucket_hist);
        const size_t stiff_add_b = (need_t2r ? t2r_b : 0) + (need_hist ? hist_b : 0);
        if(stiff_add_b > 0 && !gizmo_device_has_room(stiff_add_b, 0.5)) {
            want_tiled_stiff = false;
        } else {
            if(need_t2r) {
                if(g_kick_dev_tile_to_row) {gizmo_gpu_free_device_unfenced(g_kick_dev_tile_to_row); g_kick_dev_tile_to_row = nullptr; g_kick_dev_tile_to_row_cap = 0;}
                g_kick_dev_tile_to_row = (int *)gizmo_gpu_alloc_device(t2r_b, "tsub_kick_dev_tile_to_row");
                if(g_kick_dev_tile_to_row) {g_kick_dev_tile_to_row_cap = cand_tile_slots;}
            }
            if(need_hist) {
                g_kick_dev_bucket_hist = (int *)gizmo_gpu_alloc_device(hist_b, "tsub_kick_dev_bucket_hist");
            }
            if(!g_kick_dev_tile_to_row || g_kick_dev_tile_to_row_cap < cand_tile_slots || !g_kick_dev_bucket_hist) {
                want_tiled_stiff = false;
            }
        }
    }
#endif
    /* Optional pooled device row-partition maps for boundary-first MPI overlap (non-fatal if tight). */
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    if(!g_kick_dev_partitioned && NTask > 1 && n_int > 0 && ghost_refresh_stride_plan_gpu_direct_ready()) {
        const size_t er_b = (n_exp > 0) ? ((size_t)n_exp * sizeof(int)) : 0;
        const size_t ir_b = (size_t)n_int * sizeof(int);
        const int need_er = (n_exp > 0 && (!g_kick_dev_exp_rows || g_kick_dev_exp_rows_cap < n_exp)) ? 1 : 0;
        const int need_ir = (!g_kick_dev_int_rows || g_kick_dev_int_rows_cap < n_int) ? 1 : 0;
        const size_t map_add_b = (need_er ? er_b : 0) + (need_ir ? ir_b : 0);
        if(map_add_b == 0 || gizmo_device_has_room(map_add_b, 0.5)) {
            if(need_er) {
                if(g_kick_dev_exp_rows) {gizmo_gpu_free_device_unfenced(g_kick_dev_exp_rows); g_kick_dev_exp_rows = nullptr; g_kick_dev_exp_rows_cap = 0;}
                g_kick_dev_exp_rows = (int *) gizmo_gpu_alloc_device(er_b, "tsub_kick_dev_exp_rows");
                if(g_kick_dev_exp_rows) {g_kick_dev_exp_rows_cap = n_exp;}
            }
            if(need_ir) {
                if(g_kick_dev_int_rows) {gizmo_gpu_free_device_unfenced(g_kick_dev_int_rows); g_kick_dev_int_rows = nullptr; g_kick_dev_int_rows_cap = 0;}
                g_kick_dev_int_rows = (int *) gizmo_gpu_alloc_device(ir_b, "tsub_kick_dev_int_rows");
                if(g_kick_dev_int_rows) {g_kick_dev_int_rows_cap = n_int;}
            }
            struct gizmo_gpu_copy_region map_regs[5];
            int nmap = 0;
            const bool er_ready = (n_exp == 0) || (g_kick_dev_exp_rows != nullptr && g_kick_dev_exp_rows_cap >= n_exp);
            const bool ir_ready = (g_kick_dev_int_rows != nullptr && g_kick_dev_int_rows_cap >= n_int);
            if(er_ready && ir_ready) {
                if(n_exp > 0) {
                    map_regs[nmap++] = {g_kick_dev_exp_rows, g_kick_export_rows.data(), er_b};
                }
                map_regs[nmap++] = {g_kick_dev_int_rows, g_kick_interior_rows.data(), ir_b};
                if(in_place_gpu && has_exp_map) {
                    map_regs[nmap++] = {g_kick_dev_row_to_exp_slot, g_kick_row_to_exp_slot.data(), r2e_bytes};
                }
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                const int n_required = nmap;
                if(const auto *long_ids = hydro_substep_long_row_ids(n_rows_all)) {
                    try {
                        for(int aa : *long_ids) {
                            if(aa >= n_rows_all) {break;}
                            auto &ids = has_exp_map && g_kick_row_to_exp_slot[aa] >= 0
                                        ? g_kick_exp_long_ids : g_kick_int_long_ids;
                            ids.push_back(aa);
                        }
                        const size_t n_exp_long = g_kick_exp_long_ids.size();
                        const size_t n_int_long = g_kick_int_long_ids.size();
                        const size_t n_long = n_exp_long + n_int_long;
                        if(n_long > g_kick_dev_long_cap && gizmo_device_has_room(n_long * sizeof(int), 0.5)) {
                            if(g_kick_dev_long_ids) {gizmo_gpu_free_device_unfenced(g_kick_dev_long_ids);}
                            g_kick_dev_long_ids = (int *)gizmo_gpu_alloc_device(n_long * sizeof(int), "tsub_kick_dev_long_ids");
                            g_kick_dev_long_cap = g_kick_dev_long_ids ? n_long : 0;
                        }
                        g_kick_long_ids_valid = n_long <= g_kick_dev_long_cap;
                        if(g_kick_long_ids_valid && n_exp_long > 0) {
                            map_regs[nmap++] = {g_kick_dev_long_ids, g_kick_exp_long_ids.data(), n_exp_long * sizeof(int)};
                        }
                        if(g_kick_long_ids_valid && n_int_long > 0) {
                            map_regs[nmap++] = {g_kick_dev_long_ids + n_exp_long, g_kick_int_long_ids.data(), n_int_long * sizeof(int)};
                        }
                    } catch(const std::bad_alloc &) {
                        g_kick_long_ids_valid = false;
                    }
                }
                g_kick_row_maps_valid = hydro_substep_upload_long_row_batch(map_regs, n_required, nmap,
                                                                           g_kick_long_ids_valid);
#else
                g_kick_row_maps_valid = gizmo_gpu_copy_to_device_staged_batch(map_regs, nmap);
#endif
                row_to_export_uploaded = g_kick_row_maps_valid && in_place_gpu && has_exp_map;
            }
        }
    }
#endif

    /* Release any legacy giant whole-array host buffers if previously allocated. */

    try {
        // Subcycle setup has finalized All for the lifetime of these kick buffers.
        GIZMO_GPU_ENSURE_ALL_FRESH();
    } catch(...) {
        try {
            Kokkos::fence(g_tsub_kick_err_recover_lbl);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003,
                "transport_substep_kick_hbm_prepare: All-mirror sync recovery fence failed",
                __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001,
            "transport_substep_kick_hbm_prepare: All-mirror synchronization failed",
            __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
        return 0;
    }

    const int *row_exp_ptr = has_exp_map ? g_kick_row_to_exp_slot.data() : nullptr;
    auto pack_kick_raw_range = [&](struct transport_substep_kick_raw_in *dst_raw, int row_off, int cnt) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, cnt))
#endif
        for(int q = 0; q < cnt; q++) {
            const int aa = row_off + q;
            const int i = cidx_ptr[aa];
            struct transport_substep_kick_raw_in &r = dst_raw[q];
            r.exp_slot = (row_exp_ptr != nullptr) ? row_exp_ptr[aa] : -1;
            if(i < 0) {
                r.cell_idx = -1;
                continue;
            }
            r.cell_idx  = i;
            r.Mass      = CellP_host[i].Mass;
            r.Tgas_pred = CellP_host[i].gas_temperature_at_u(CellP_host[i].InternalEnergyPred);
#ifdef COOLING
            r.T_gas = CellP_host[i].temperature();
            r.Ne    = CellP_host[i].Ne;
#ifdef RT_CHEM_PHOTOION
            r.HI  = CellP_host[i].HI;
            r.HII = CellP_host[i].HII;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
            r.HeI  = CellP_host[i].HeI;
            r.HeII = CellP_host[i].HeII;
#endif
#else
            {
                double u_in = CellP_host[i].InternalEnergy, rho_in = CellP_host[i].Density * All.cf_a3inv;
                double mu = 1, ne = 1, nHI = 0, nHII = 0;
                (void) ThermalProperties(u_in, rho_in, i, &mu, &ne, &nHI, &nHII, P_host, CellP_host);
                r.x_H0 = nHI;
                r.x_Hp = nHII;
            }
#endif
#ifdef COOL_MOLECFRAC_NONEQM
            r.fmol_noneqm = CellP_host[i].MolecularMassFraction;
#endif
#else /* !COOLING */
#ifdef RT_CHEM_PHOTOION
            r.HI = CellP_host[i].HI;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
            r.HeI  = CellP_host[i].HeI;
            r.HeII = CellP_host[i].HeII;
#endif
#endif
#endif /* COOLING */
#ifdef METALS
            r.Z_met0 = P_host[i].Metallicity[0];
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                r.Rad_Je[kf] = CellP_host[i].Rad_Je[kf];
#ifdef RT_RAD_PRESSURE_FORCES
                r.Dt_Rad_E_gamma_Work[kf] = CellP_host[i].Dt_Rad_E_gamma_Work[kf];
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
                r.Grad_Rad_E_ET[kf] = CellP_host[i].Gradients.Rad_E_gamma_ET[kf];
#endif
                r.Rad_E_gamma[kf]         = CellP_host[i].Rad_E_gamma[kf];
                r.Rad_Flux[kf]            = CellP_host[i].Rad_Flux[kf];
#if TSUB_KICK_TRACK_ET
                r.ET[kf]                  = CellP_host[i].ET[kf];
#endif
                r.Last_Dt_Rad_E_gamma[kf] = CellP_host[i].Dt_Rad_E_gamma[kf];
            }
#ifdef RT_COMOVING
            r.GradV = CellP_host[i].Gradients.Velocity;
#endif
#ifdef RT_ISRF_BACKGROUND
            r.Pos = P_host[i].Pos;
#endif
            r.Dust_Temperature = CellP_host[i].Dust_Temperature;
            r.Vel              = P_host[i].Vel;
            r.dp               = P_host[i].dp;
#ifdef COOLING
            r.InternalEnergy_FromIR_Pending = CellP_host[i].InternalEnergy_FromIR_Pending;
#endif
            r.Last_Dt_Rad_E_gamma_T_weighted_IR = CellP_host[i].Dt_Rad_E_gamma_T_weighted_IR;
        }
    };

    Kokkos::DefaultExecutionSpace exec;
    g_kick_host_dyn_h2d_inflight = 1; /* mark async device init work in-flight so any later prepare/trim/release fences first */
    try {
        Kokkos::deep_copy(exec, Kokkos::View<int*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_kick_dev_warn_flags, 2), 0);
    } catch(const std::exception &) {
        try { exec.fence(g_tsub_kick_err_recover_lbl); }
        catch(const std::exception &e) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_prepare: warn-init recovery fence failed: %s", e.what());
            gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_prepare: warn-init recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        gizmo_request_controlled_stop(90009001, "transport_substep_kick_hbm_prepare: warn-flag initialization failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_device_release(1);
        return 0;
    }

    const bool has_levels_init = (levels_opt != nullptr && levels_opt->n_classes > 0);
    const struct transport_level_rows levels_init = has_levels_init ? *levels_opt : transport_level_rows{};
    const double sub_frac_init = All.Transport_Subcycle_dt_fraction;

    auto launch_kick_init_chunk = [&](int row_off, int cnt) -> int {
        const struct transport_substep_kick_raw_in *kraw = g_kick_dev_raw_buf;
        const struct transport_substep_cell_compact *kcells = (const struct transport_substep_cell_compact *)dev_cells;
        struct transport_substep_kick_static_tile *kstat = g_kick_dev_static;
        struct transport_substep_kick_dyn_tile *kdyn = g_kick_dev_dyn;
        struct transport_substep_kick_ir_cache_tile *kir = g_kick_dev_ir_cache;
        int *kwarn = g_kick_dev_warn_flags;
        const int kcells_slots = cells_slots;
        try {
            Kokkos::parallel_for(g_tsub_kick_init_gpu_lbl,
                Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, cnt),
                KOKKOS_LAMBDA(int q) {
                    const int row = q + row_off;
                    const int tile = row >> kick_tile_shift;
                    const int lane = row & kick_tile_mask;
                    auto &cache = kir[tile];
                    cache.cached_ir_tdust[lane]  = (MyFloat)(-1.0);
                    cache.cached_ir_trad[lane]   = (MyFloat)(-1.0);
                    cache.cached_ir_ktot[lane]   = 0.0;
                    cache.cached_ir_kd_abs[lane] = 0.0;
                    cache.cached_ir_kg_abs[lane] = 0.0;
                    const struct transport_substep_kick_raw_in &r = kraw[q];
                    struct transport_substep_kick_static_tile &ks = kstat[tile];
                    struct transport_substep_kick_dyn_tile    &kd = kdyn[tile];
                    ks.exp_slot[lane] = r.exp_slot;
                    ks.out_row[lane]  = row;
                    const int i = r.cell_idx;
                    if(i < 0) {
                        ks.cell_idx[lane] = -1;
                        return;
                    }
                    if(i >= kcells_slots || !(kcells[i].Mass > 0.0)) {
                        /* Host admitted row i >= 0 into g_kick_cell_idx, so device must not silently
                         * skip initializing kd: trip kwarn[0] so flush withholds scatter cleanly. */
                        if(kwarn) {Kokkos::atomic_inc(&kwarn[0]);}
                        ks.cell_idx[lane] = -1;
                        return;
                    }
                    const struct transport_substep_cell_compact &c = kcells[i];
                    const double density_code = (double)c.Density;
                    const double rho_phys     = density_code * All.cf_a3inv;
                    ks.cell_idx[lane]     = i;
                    ks.Mass[lane]         = r.Mass;
#if TSUB_KICK_TRACK_ET
                    ks.Density[lane]      = density_code;
#endif
                    ks.dt_phys[lane]      = c.dt_phys;
                    ks.rho_phys[lane]     = rho_phys;
                    ks.vol_inv_phys[lane] = rho_phys / r.Mass;
#ifdef METALS
                    const double Zfac    = r.Z_met0 / All.SolarAbundances[0];
                    const double zmetals = r.Z_met0;
#else
                    const double Zfac    = 1.0;
                    const double zmetals = 0.014;
#endif
                    ks.nonir_Zfac[lane] = Zfac;
#ifdef COOLING
                    ks.T_gas[lane]           = r.T_gas;
                    ks.nonir_kappa_HHe[lane] = 0.02 + 0.35 * r.Ne;
                    ks.dedt_ctx.store(lane, dust_dEdt_make_context_vals(density_code, Zfac, r.T_gas));
                    const double x_elec = r.Ne;
#ifdef RT_CHEM_PHOTOION
                    const double x_H0 = r.HI;
                    const double x_Hp = r.HII;
#else
                    const double x_H0 = r.x_H0;
                    const double x_Hp = r.x_Hp;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
                    const double k_mol_scale = r.fmol_noneqm;
#else
                    const double k_mol_scale = 0.1;
#endif
#else /* !COOLING */
                    ks.T_gas[lane]           = (double)r.Dust_Temperature;
                    ks.nonir_kappa_HHe[lane] = 0.35;
                    const double x_elec      = 1.0;
                    const double k_mol_scale = 0.1;
                    const double x_H0        = 0.0;
                    const double x_Hp        = 0.0;
#endif
                    rt_ir_gas_cell_state ir_gas_st;
                    rt_ir_gas_cell_state_init_vals(Zfac, zmetals, x_elec, r.Tgas_pred, density_code, k_mol_scale, x_H0, x_Hp, &ir_gas_st);
                    ks.ir_gas_st.store(lane, ir_gas_st);

#if TSUB_KICK_FIXED_BANDS > 0
                    double hi_k = 0.0, hei_k = 0.0, heii_k = 0.0;
#ifdef RT_CHEM_PHOTOION
                    hi_k = r.HI;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
                    hei_k  = r.HeI;
                    heii_k = r.HeII;
#endif
#endif
#endif
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        ks.Rad_Je[kf][lane]           = r.Rad_Je[kf];
#if RT_FREQ_BIN_INFRARED > 0
                        if(kf != RT_FREQ_BIN_INFRARED) {ks.Rad_Kappa_static[kf][lane] = (MyFloat)c.Rad_Kappa[kf];}
#endif
#ifdef RT_RAD_PRESSURE_FORCES
                        ks.Dt_Rad_E_gamma_Work[kf][lane] = r.Dt_Rad_E_gamma_Work[kf];
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
                        ks.Grad_Rad_E_ET[kf].store(lane, r.Grad_Rad_E_ET[kf]);
#endif
#if TSUB_KICK_FIXED_BANDS > 0
                        const int fixed_slot = kick_fixed_band_slot(kf);
                        if(fixed_slot >= 0) {
                            ks.a0_abs_fixed[fixed_slot][lane] = -rt_fixed_band_absorption_rate_vals(kf, hi_k, hei_k, heii_k, Zfac, rho_phys);
                        }
#endif

                        kd.Rad_E_gamma[kf][lane]         = r.Rad_E_gamma[kf];
                        kd.Rad_Flux[kf].store(lane, r.Rad_Flux[kf]);
#if TSUB_KICK_TRACK_ET
                        kd.ET[kf].store(lane, r.ET[kf]);
#endif
                        kd.Last_Dt_Rad_E_gamma[kf][lane] = r.Last_Dt_Rad_E_gamma[kf];
                    }
                    tsub_kick_init_static_band_invariants(ks, lane, row, has_levels_init, levels_init, sub_frac_init, rho_phys, r.Mass);
#ifdef RT_COMOVING
#if TSUB_KICK_TRACK_ET
                    for(int d = 0; d < 3; d++) {ks.GradV[d].store(lane, r.GradV[d]);}
#else
                    SymmetricTensor2<MyFloat> ET_iso;
                    ET_iso.set_isotropic(1. / 3.);
                    ks.et_iso_gradv[lane] = ET_iso.double_contract(r.GradV);
#endif
#endif
#ifdef RT_ISRF_BACKGROUND
                    ks.Pos.store(lane, r.Pos);
#endif
                    kd.Rad_Kappa_IR[lane]                     = (MyFloat)c.Rad_Kappa[RT_FREQ_BIN_INFRARED];
                    kd.Radiation_Temperature[lane]            = (MyFloat)c.Radiation_Temperature;
                    kd.Dust_Temperature[lane]                 = r.Dust_Temperature;
                    kd.Vel.store(lane, r.Vel);
                    kd.dp.store(lane, r.dp);
#ifdef COOLING
                    kd.InternalEnergy_FromIR_Pending[lane]    = r.InternalEnergy_FromIR_Pending;
#endif
                    kd.Last_Dt_Rad_E_gamma_T_weighted_IR[lane] = r.Last_Dt_Rad_E_gamma_T_weighted_IR;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                    kd.kick_excess_evals[lane] = 0;
                    kd.kick_sub_count[lane] = 0;
#endif
                });
        } catch(const std::exception &) {
            return 1;
        }
        if(GizmoGpuEvent::error_pending()) {return 1;}
        return 0;
    };

    if(in_place_gpu) {
        /* In-HBM GPU kick init: reads P[]/CellP[] directly in HBM, zero raw_buf, zero pinned
         * H2D, zero host OpenMP HBM reads. Upload only 4 B/row row_to_exp_slot when exporting. */
        int inplace_err = 0;
        if(has_exp_map && !row_to_export_uploaded && !gizmo_gpu_copy_to_device_staged(g_kick_dev_row_to_exp_slot, row_exp_ptr, r2e_bytes)) {
            inplace_err = 1;
        }
        bool use_tiled_stiff = false;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
        if(!inplace_err && want_tiled_stiff) {
            const bool split_ring = (g_kick_dev_ring_split_valid != 0 && g_kick_dev_i1_rows != nullptr && g_kick_dev_i2_rows != nullptr);
            TsubKickStiffBounds sb{};
            sb.n_segs = g_kick_dev_n_bounds;
            for(int s = 0; s < sb.n_segs; ++s) {
                sb.exp_end[s] = g_kick_dev_bound_exp[s];
                const int int_s = g_kick_dev_bound_rows[s] - g_kick_dev_bound_exp[s];
                sb.i1_end[s] = split_ring ? g_kick_dev_bound_i1[s] : int_s;
                sb.i2_end[s] = split_ring ? (int_s - g_kick_dev_bound_i1[s]) : 0;
            }
            const int *d_act = dev_active;
            const int *d_exp_in = g_kick_dev_exp_rows;
            const int *d_i1_in  = split_ring ? g_kick_dev_i1_rows : g_kick_dev_int_rows;
            const int *d_i2_in  = split_ring ? g_kick_dev_i2_rows : nullptr;
            int *d_r2e_out = g_kick_dev_row_to_exp_slot;
            int *d_tile_to_row = g_kick_dev_tile_to_row;
            int *d_hist = g_kick_dev_bucket_hist;
            const struct gas_cell_data *CellP_d = CellP_host;
            const int n_gas_k = N_gas;
            const int n_exp_k = n_exp;
            const int n_i1_k  = cand_n_i1;
            const int int_base_k = cand_int_tile_base;
            const int i2_base_k  = cand_i2_tile_base;
            try {
                Kokkos::deep_copy(exec,
                    Kokkos::View<int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(d_hist, (size_t)GIZMO_KICK_STIFF_HIST_INTS),
                    0);
                Kokkos::parallel_for("tsub_kick_stiff_hist",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_rows_all),
                    KOKKOS_LAMBDA(const int idx) {
                        int side = 0, q = 0, aa = 0;
                        if(idx < n_exp_k) {
                            side = 0; q = idx; aa = d_exp_in[q];
                        } else if(idx < n_exp_k + n_i1_k) {
                            side = 1; q = idx - n_exp_k; aa = d_i1_in[q];
                        } else {
                            side = 2; q = idx - n_exp_k - n_i1_k; aa = d_i2_in[q];
                        }
                        int seg = sb.n_segs - 1;
                        for(int s = 0; s < sb.n_segs; ++s) {
                            const int lim = (side == 0) ? sb.exp_end[s] : ((side == 1) ? sb.i1_end[s] : sb.i2_end[s]);
                            if(q < lim) {seg = s; break;}
                        }
                        const int i = d_act[aa];
                        const uint8_t hint = (i >= 0 && i < n_gas_k) ? CellP_d[i].KickStiffnessHint : (uint8_t)255u;
                        const int b = tsub_kick_stiff_bucket(hint);
                        Kokkos::atomic_inc(&d_hist[(side * 17 + seg) * GIZMO_KICK_STIFF_BUCKETS + b]);
                    });
                Kokkos::parallel_for("tsub_kick_stiff_prefix",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, 1),
                    KOKKOS_LAMBDA(const int) {
                        for(int side = 0; side < 3; ++side) {
                            int cur = (side == 0) ? 0 : ((side == 1) ? int_base_k : i2_base_k);
                            for(int s = 0; s < sb.n_segs; ++s) {
                                for(int b = 0; b < GIZMO_KICK_STIFF_BUCKETS; ++b) {
                                    const int slot = (side * 17 + s) * GIZMO_KICK_STIFF_BUCKETS + b;
                                    const int c = d_hist[slot];
                                    d_hist[slot] = cur;
                                    cur += c;
                                }
                            }
                        }
                    });
                Kokkos::parallel_for("tsub_kick_stiff_scatter",
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, cand_tile_slots),
                    KOKKOS_LAMBDA(const int idx) {
                        if((idx >= n_exp_k && idx < int_base_k)
                           || (idx >= int_base_k + n_i1_k && idx < i2_base_k)) {
                            d_tile_to_row[idx] = -1;
                            return;
                        }
                        int side = 0, q = 0, aa = 0;
                        if(idx < n_exp_k) {
                            side = 0; q = idx; aa = d_exp_in[q];
                        } else if(idx < int_base_k + n_i1_k) {
                            side = 1; q = idx - int_base_k; aa = d_i1_in[q];
                        } else {
                            side = 2; q = idx - i2_base_k; aa = d_i2_in[q];
                        }
                        int seg = sb.n_segs - 1;
                        for(int s = 0; s < sb.n_segs; ++s) {
                            const int lim = (side == 0) ? sb.exp_end[s] : ((side == 1) ? sb.i1_end[s] : sb.i2_end[s]);
                            if(q < lim) {seg = s; break;}
                        }
                        const int i = d_act[aa];
                        const uint8_t hint = (i >= 0 && i < n_gas_k) ? CellP_d[i].KickStiffnessHint : (uint8_t)255u;
                        const int b = tsub_kick_stiff_bucket(hint);
                        const int pos = Kokkos::atomic_fetch_add(&d_hist[(side * 17 + seg) * GIZMO_KICK_STIFF_BUCKETS + b], 1);
                        d_tile_to_row[pos] = aa;
                        if(side == 0) {d_r2e_out[aa] = pos;}
                    });
                if(GizmoGpuEvent::error_pending()) {inplace_err = 1;}
                else {
                    use_tiled_stiff = true;
                    g_kick_hbm_tiled_stiff = 1;
                    g_kick_hbm_tile_slots = cand_tile_slots;
                    g_kick_dev_int_tile_base = cand_int_tile_base;
                    g_kick_dev_i2_tile_base  = cand_i2_tile_base;
                }
            } catch(...) {
                inplace_err = 1;
            }
        }
#endif
        if(!inplace_err) {
            const int *d_act = dev_active;
            const int *d_r2e = has_exp_map ? g_kick_dev_row_to_exp_slot : nullptr;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
            const int *d_tile_to_row = use_tiled_stiff ? g_kick_dev_tile_to_row : nullptr;
#else
            const int *d_tile_to_row = nullptr;
#endif
            const int active_tile_slots = use_tiled_stiff ? cand_tile_slots : n_rows_all;
            struct particle_data *P_d = P_host;
            struct gas_cell_data *CellP_d = CellP_host;
            const struct transport_substep_cell_compact *kcells = (const struct transport_substep_cell_compact *)dev_cells;
            struct transport_substep_kick_static_tile *kstat = g_kick_dev_static;
            struct transport_substep_kick_dyn_tile *kdyn = g_kick_dev_dyn;
            struct transport_substep_kick_ir_cache_tile *kir = g_kick_dev_ir_cache;
            int *kwarn = g_kick_dev_warn_flags;
            const int kcells_slots = cells_slots;
            const int num_part_k = NumPart;
            try {
                Kokkos::parallel_for(g_tsub_kick_init_inplace_lbl,
                    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, active_tile_slots),
                    KOKKOS_LAMBDA(const int q) {
                        const int tile = q >> kick_tile_shift;
                        const int lane = q & kick_tile_mask;
                        auto &cache = kir[tile];
                        cache.cached_ir_tdust[lane]  = (MyFloat)(-1.0);
                        cache.cached_ir_trad[lane]   = (MyFloat)(-1.0);
                        cache.cached_ir_ktot[lane]   = 0.0;
                        cache.cached_ir_kd_abs[lane] = 0.0;
                        cache.cached_ir_kg_abs[lane] = 0.0;
                        struct transport_substep_kick_static_tile &ks = kstat[tile];
                        struct transport_substep_kick_dyn_tile    &kd = kdyn[tile];
                        const int aa = (d_tile_to_row != nullptr) ? d_tile_to_row[q] : q;
                        if(aa < 0) {
                            ks.cell_idx[lane] = -1;
                            ks.out_row[lane]  = -1;
                            ks.exp_slot[lane] = -1;
                            return;
                        }
                        ks.out_row[lane]  = aa;
                        ks.exp_slot[lane] = (d_r2e != nullptr) ? d_r2e[aa] : -1;
                        const int i = d_act[aa];
                        if(i < 0 || i >= num_part_k || P_d[i].Type != 0 || !(P_d[i].Mass > 0)) {
                            ks.cell_idx[lane] = -1;
                            return;
                        }
                        if(i >= kcells_slots || !(kcells[i].Mass > 0.0)) {
                            if(kwarn) {Kokkos::atomic_inc(&kwarn[0]);}
                            ks.cell_idx[lane] = -1;
                            return;
                        }
                        const struct transport_substep_cell_compact &c = kcells[i];
                        const double density_code = (double)c.Density;
                        const double rho_phys     = density_code * All.cf_a3inv;
                        const double cell_mass    = CellP_d[i].Mass;
                        ks.cell_idx[lane]     = i;
                        ks.Mass[lane]         = cell_mass;
#if TSUB_KICK_TRACK_ET
                        ks.Density[lane]      = density_code;
#endif
                        ks.dt_phys[lane]      = c.dt_phys;
                        ks.rho_phys[lane]     = rho_phys;
                        ks.vol_inv_phys[lane] = rho_phys / cell_mass;
                        const double Tgas_pred = CellP_d[i].gas_temperature_at_u(CellP_d[i].InternalEnergyPred);
#ifdef METALS
                        const double zmetals = P_d[i].Metallicity[0];
                        const double Zfac    = zmetals / All.SolarAbundances[0];
#else
                        const double Zfac    = 1.0;
                        const double zmetals = 0.014;
#endif
                        ks.nonir_Zfac[lane] = Zfac;
#ifdef COOLING
                        const double T_gas = CellP_d[i].temperature();
                        const double Ne    = CellP_d[i].Ne;
                        ks.T_gas[lane]           = T_gas;
                        ks.nonir_kappa_HHe[lane] = 0.02 + 0.35 * Ne;
                        ks.dedt_ctx.store(lane, dust_dEdt_make_context_vals(density_code, Zfac, T_gas));
                        const double x_elec = Ne;
#ifdef RT_CHEM_PHOTOION
                        const double x_H0 = CellP_d[i].HI;
                        const double x_Hp = CellP_d[i].HII;
#else
                        double x_H0 = 0.0, x_Hp = 0.0;
                        {
                            double u_in = CellP_d[i].InternalEnergy, rho_in = CellP_d[i].Density * All.cf_a3inv;
                            double mu = 1, ne = 1, nHI = 0, nHII = 0;
                            (void) ThermalProperties(u_in, rho_in, i, &mu, &ne, &nHI, &nHII, P_d, CellP_d);
                            x_H0 = nHI;
                            x_Hp = nHII;
                        }
#endif
#ifdef COOL_MOLECFRAC_NONEQM
                        const double k_mol_scale = CellP_d[i].MolecularMassFraction;
#else
                        const double k_mol_scale = 0.1;
#endif
#else /* !COOLING */
                        ks.T_gas[lane]           = (double)CellP_d[i].Dust_Temperature;
                        ks.nonir_kappa_HHe[lane] = 0.35;
                        const double x_elec      = 1.0;
                        const double k_mol_scale = 0.1;
                        const double x_H0        = 0.0;
                        const double x_Hp        = 0.0;
#endif
                        rt_ir_gas_cell_state ir_gas_st;
                        rt_ir_gas_cell_state_init_vals(Zfac, zmetals, x_elec, Tgas_pred, density_code, k_mol_scale, x_H0, x_Hp, &ir_gas_st);
                        ks.ir_gas_st.store(lane, ir_gas_st);

#if TSUB_KICK_FIXED_BANDS > 0
                        double hi_k = 0.0, hei_k = 0.0, heii_k = 0.0;
#ifdef RT_CHEM_PHOTOION
                        hi_k = CellP_d[i].HI;
#if defined(RT_CHEM_PHOTOION_HE) && defined(RT_PHOTOION_MULTIFREQUENCY)
                        hei_k  = CellP_d[i].HeI;
                        heii_k = CellP_d[i].HeII;
#endif
#endif
#endif
                        for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                            ks.Rad_Je[kf][lane]           = CellP_d[i].Rad_Je[kf];
#if RT_FREQ_BIN_INFRARED > 0
                            if(kf != RT_FREQ_BIN_INFRARED) {ks.Rad_Kappa_static[kf][lane] = (MyFloat)c.Rad_Kappa[kf];}
#endif
#ifdef RT_RAD_PRESSURE_FORCES
                            ks.Dt_Rad_E_gamma_Work[kf][lane] = CellP_d[i].Dt_Rad_E_gamma_Work[kf];
#endif
#ifdef RT_COMPGRAD_EDDINGTON_TENSOR
                            ks.Grad_Rad_E_ET[kf].store(lane, CellP_d[i].Gradients.Rad_E_gamma_ET[kf]);
#endif
#if TSUB_KICK_FIXED_BANDS > 0
                            const int fixed_slot = kick_fixed_band_slot(kf);
                            if(fixed_slot >= 0) {
                                ks.a0_abs_fixed[fixed_slot][lane] = -rt_fixed_band_absorption_rate_vals(kf, hi_k, hei_k, heii_k, Zfac, rho_phys);
                            }
#endif

                            kd.Rad_E_gamma[kf][lane]         = CellP_d[i].Rad_E_gamma[kf];
                            kd.Rad_Flux[kf].store(lane, CellP_d[i].Rad_Flux[kf]);
#if TSUB_KICK_TRACK_ET
                            kd.ET[kf].store(lane, CellP_d[i].ET[kf]);
#endif
                            kd.Last_Dt_Rad_E_gamma[kf][lane] = CellP_d[i].Dt_Rad_E_gamma[kf];
                        }
                        tsub_kick_init_static_band_invariants(ks, lane, aa, has_levels_init, levels_init, sub_frac_init, rho_phys, cell_mass);
#ifdef RT_COMOVING
#if TSUB_KICK_TRACK_ET
                        for(int d = 0; d < 3; d++) {ks.GradV[d].store(lane, CellP_d[i].Gradients.Velocity[d]);}
#else
                        SymmetricTensor2<MyFloat> ET_iso;
                        ET_iso.set_isotropic(1. / 3.);
                        ks.et_iso_gradv[lane] = ET_iso.double_contract(CellP_d[i].Gradients.Velocity);
#endif
#endif
#ifdef RT_ISRF_BACKGROUND
                        ks.Pos.store(lane, P_d[i].Pos);
#endif
                        kd.Rad_Kappa_IR[lane]                     = (MyFloat)c.Rad_Kappa[RT_FREQ_BIN_INFRARED];
                        kd.Radiation_Temperature[lane]            = (MyFloat)c.Radiation_Temperature;
                        kd.Dust_Temperature[lane]                 = CellP_d[i].Dust_Temperature;
                        kd.Vel.store(lane, P_d[i].Vel);
                        kd.dp.store(lane, P_d[i].dp);
#ifdef COOLING
                        kd.InternalEnergy_FromIR_Pending[lane]    = CellP_d[i].InternalEnergy_FromIR_Pending;
#endif
                        kd.Last_Dt_Rad_E_gamma_T_weighted_IR[lane] = CellP_d[i].Dt_Rad_E_gamma_T_weighted_IR;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                        kd.kick_excess_evals[lane] = 0;
                        kd.kick_sub_count[lane] = 0;
#endif
                    });
                if(GizmoGpuEvent::error_pending()) {inplace_err = 1;}
            } catch(const std::exception &) {
                inplace_err = 1;
            }
        }
        if(inplace_err) {
            try { exec.fence(g_tsub_kick_err_recover_lbl); }
            catch(const std::exception &e) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_prepare: in-place init recovery fence failed: %s", e.what());
                gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_prepare: in-place init recovery fence failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, "transport_substep_kick_hbm_prepare: in-place init failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(1);
            return 0;
        }
        g_kick_host_dyn_h2d_inflight = 1;
    } else if(can_stream) {
        GizmoGpuEvent ev[2];
        const int have_ev = (ev[0].create() == 0 && ev[1].create() == 0) ? 1 : 0;
        if(!have_ev) {ev[0].destroy(); ev[1].destroy();}
        int slot = 0, in_flight[2] = {0, 0}, ev_ok[2] = {0, 0}, sync_err = 0;
        for(int off = 0; off < n_rows_all; off += chunk_max) {
            const int cnt = (n_rows_all - off < chunk_max) ? (n_rows_all - off) : chunk_max;
            if(in_flight[slot]) {
                if(ev_ok[slot]) {
                    if(ev[slot].synchronize() != 0) {sync_err = 1; break;}
                } else {
                    try { exec.fence("tsub_kick_prep_chunk"); }
                    catch(const std::exception &) { sync_err = 1; break; }
                }
                in_flight[slot] = 0; ev_ok[slot] = 0;
            }
            struct transport_substep_kick_raw_in *h_raw = (struct transport_substep_kick_raw_in *) pin_slots[slot];
            pack_kick_raw_range(h_raw, off, cnt);
            try {
                Kokkos::deep_copy(exec,
                    Kokkos::View<struct transport_substep_kick_raw_in*, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(g_kick_dev_raw_buf, (size_t)cnt),
                    Kokkos::View<const struct transport_substep_kick_raw_in*, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(h_raw, (size_t)cnt));
            } catch(const std::exception &) {
                sync_err = 1;
                break;
            }
            /* Record pinned-slot completion right after H2D (before GPU init kernel) so CPU
             * packing of the next chunk overlaps device init without waiting on the kernel.
             * Same-stream ordering protects g_kick_dev_raw_buf across consecutive chunks. */
            ev_ok[slot] = (have_ev && ev[slot].record(exec) == 0) ? 1 : 0;
            if(launch_kick_init_chunk(off, cnt) != 0) {
                sync_err = 1;
                break;
            }
            if(!ev_ok[slot]) {
                try { exec.fence("tsub_kick_prep_rec_fb"); }
                catch(const std::exception &) { sync_err = 1; break; }
            }
            in_flight[slot] = ev_ok[slot];
            slot ^= 1;
        }
        if(have_ev) {
            for(int s = 0; s < 2; s++) {
                if(!sync_err && in_flight[s] && ev_ok[s] && ev[s].synchronize() != 0) {sync_err = 1;}
            }
            ev[0].destroy(); ev[1].destroy();
        } else if(!sync_err && (in_flight[0] || in_flight[1])) {
            try { exec.fence("tsub_kick_prep_done"); }
            catch(const std::exception &) { sync_err = 1; }
        }
        if(sync_err) {
            try { exec.fence(g_tsub_kick_err_recover_lbl); }
            catch(const std::exception &e) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_prepare: streamed H2D/init recovery fence failed: %s", e.what());
                gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_prepare: streamed H2D/init recovery fence failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, "transport_substep_kick_hbm_prepare: streamed H2D/init failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(1);
            return 0;
        }
        /* Keep g_kick_host_dyn_h2d_inflight = 1 because the final chunk's GPU init kernel may
         * still be executing asynchronously on exec (cleared once exec is fenced). */
        g_kick_host_dyn_h2d_inflight = 1;
    } else {
        const size_t dyn_sz_fb = sizeof(struct transport_substep_kick_dyn_tile);
        const size_t min_host_chunk_b = (raw_chunk_bytes > dyn_sz_fb) ? raw_chunk_bytes : dyn_sz_fb;
        if(!g_kick_host_chunk_buf || g_kick_host_chunk_cap_bytes < min_host_chunk_b) {
            if(g_kick_host_chunk_buf) {free(g_kick_host_chunk_buf); g_kick_host_chunk_buf = nullptr; g_kick_host_chunk_cap_bytes = 0;}
            g_kick_host_chunk_buf = malloc(min_host_chunk_b);
            g_kick_host_chunk_cap_bytes = g_kick_host_chunk_buf ? min_host_chunk_b : 0;
        }
        if(!g_kick_host_chunk_buf) {
            transport_substep_kick_hbm_device_release(0);
            return 0;
        }
        struct transport_substep_kick_raw_in *h_raw = (struct transport_substep_kick_raw_in *) g_kick_host_chunk_buf;
        int fb_err = 0;
        for(int off = 0; off < n_rows_all; off += chunk_max) {
            const int cnt = (n_rows_all - off < chunk_max) ? (n_rows_all - off) : chunk_max;
            pack_kick_raw_range(h_raw, off, cnt);
            if(!gizmo_gpu_copy_to_device_staged(g_kick_dev_raw_buf, h_raw, (size_t)cnt * raw_sz)) {
                fb_err = 1;
                break;
            }
            if(launch_kick_init_chunk(off, cnt) != 0) {
                fb_err = 1;
                break;
            }
            try { exec.fence("tsub_kick_prep_fb_chunk"); }
            catch(const std::exception &) { fb_err = 1; break; }
        }
        if(fb_err) {
            try { exec.fence(g_tsub_kick_err_recover_lbl); }
            catch(const std::exception &e) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_prepare: fallback H2D/init recovery fence failed: %s", e.what());
                gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_prepare: fallback H2D/init recovery fence failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(90009001, "transport_substep_kick_hbm_prepare: fallback H2D/init failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(1);
            return 0;
        }
        g_kick_host_dyn_h2d_inflight = 0;
    }

#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    if(wire_classes && g_kick_row_maps_valid && n_exp > 0 && n_int > 0 && ghost_refresh_stride_plan_gpu_direct_ready()) {
        if(g_kick_dev_partitioned) {
            const int *d_cidx_wire = g_kick_dev_cidx_is_dev_active ? dev_active : g_kick_dev_cidx;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
            const int *d_exp_wire = g_kick_hbm_tiled_stiff ? g_kick_dev_tile_to_row : g_kick_dev_exp_rows;
#else
            const int *d_exp_wire = g_kick_dev_exp_rows;
#endif
            g_kick_wire_map_ready = (d_cidx_wire != nullptr && d_exp_wire != nullptr) && ghost_refresh_stride_plan_build_kick_send_device(
                d_cidx_wire, d_exp_wire, n_exp, N_gas, wire_classes,
                g_kick_dev_bound_exp, g_kick_dev_n_bounds);
        } else {
            g_kick_wire_map_ready = ghost_refresh_stride_plan_build_kick_send(
                g_kick_cell_idx.data(), g_kick_export_rows.data(), n_exp, wire_classes);
        }
    }
#else
    if(g_kick_row_maps_valid && n_exp > 0 && n_int > 0 && N_gas > 0 && ghost_refresh_stride_plan_gpu_direct_ready()) {
        /* Direct O(1) generation-tagged cell_idx -> exp_slot LUT built on GPU (zero host sort,
         * zero H2D upload, zero per-step memset, and O(1) lookup in tsub_pack_kicked_boundary). */
        const int lut_need = N_gas;
        bool need_zero = false;
        // Small steps can initialize an active-work-sized LUT or reuse the current generation.
        const bool can_clear_lut = n_rows_all >= 2048 || lut_need <= 4 * n_rows_all;
        if(g_kick_wire_lookup_cap < lut_need && can_clear_lut) {
            const size_t bytes = (size_t)lut_need * sizeof(uint64_t);
            if(gizmo_device_has_room(bytes, 0.5)) {
                if(g_kick_wire_lookup) {
                    if(g_kick_wire_lut_pending) {
                        transport_substep_kick_release_fence_checked("tsub_kick_wire_lut_grow");
                        g_kick_wire_lut_pending = false;
                    }
                    gizmo_gpu_free_device_unfenced(g_kick_wire_lookup);
                }
                g_kick_wire_lookup = (uint64_t *)gizmo_gpu_alloc_device(bytes, "tsub_kick_wire_lookup");
                g_kick_wire_lookup_cap = g_kick_wire_lookup ? lut_need : 0;
                g_kick_wire_lookup_gen = 0;
                need_zero = (g_kick_wire_lookup != nullptr);
            }
        }
        if(g_kick_wire_lookup && g_kick_wire_lookup_cap >= lut_need
           && (g_kick_wire_lookup_gen != UINT32_MAX
               || n_rows_all >= 2048 || g_kick_wire_lookup_cap <= 4 * n_rows_all)) {
            if(++g_kick_wire_lookup_gen == 0u) {g_kick_wire_lookup_gen = 1u; need_zero = true;}
            try {
                Kokkos::DefaultExecutionSpace exec;
                uint64_t *lut = g_kick_wire_lookup;
                if(need_zero) {
                    using LutView = Kokkos::View<uint64_t *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                    Kokkos::deep_copy(exec, LutView(lut, (size_t)g_kick_wire_lookup_cap), (uint64_t)0ULL);
                }
                const bool lut_tiled = (g_kick_hbm_tiled_stiff != 0);
                const int *exp_rows = g_kick_dev_exp_rows;
                const struct transport_substep_kick_static_tile *kstat_d = g_kick_dev_static;
                const uint64_t tag_hi = ((uint64_t)g_kick_wire_lookup_gen) << 32;
                const int lut_len = g_kick_wire_lookup_cap;
                Kokkos::parallel_for("tsub_kick_build_exp_lut", Kokkos::RangePolicy<>(exec, 0, n_exp),
                    KOKKOS_LAMBDA(int q) {
                        const int tile_idx = lut_tiled ? q : exp_rows[q];
                        const int ci = kstat_d[tile_idx >> kick_tile_shift].cell_idx[tile_idx & kick_tile_mask];
                        if(ci >= 0 && ci < lut_len) {
                            lut[ci] = tag_hi | (uint64_t)(uint32_t)q;
                        }
                    });
                if(transport_substep_check_launch_error_unfenced("tsub_kick_build_exp_lut", n_exp) == 0) {
                    g_kick_wire_lut_pending = true;
                    g_kick_wire_map_ready = true;
                    transport_substep_async_note_pending();
                } else {
                    g_kick_wire_map_ready = false;
                }
            } catch(...) {
                transport_substep_kick_release_fence_checked("tsub_kick_build_exp_lut_err");
                g_kick_wire_map_ready = false;
            }
        }
    }
#endif
#endif
#if GIZMO_TSUB_KICK_DUAL_STREAM
    g_kick_dual.hi_needs_default_join = true;
#endif
    g_kick_hbm_active = 1;
    g_kick_hbm_rows   = n_rows_all;
    g_kick_hbm_exp_n  = n_exp;
    g_kick_hbm_dirty  = 0;
    g_kick_exp_dl_pending = 0;
    g_kick_exp_dev_dirty_hi = 0;
    g_kick_warn_async_pending = 0;
    g_kick_last_n_act = 0;
    hydro_substep_dev_cache_set_defer_out_dl(1);
    return 1;
}

/* Single-source device kick launcher shared by unified kick, halo kick, and interior kick
 * (top-level function so nvcc extended-lambda rules are satisfied on CUDA as well as HIP/OpenMP). */
/* File-scope launch descriptor & scratch record so NVCC extended-lambda rules
 * and 8-byte Kokkos team-scratch alignment hold across HIP, CUDA, and OpenMP. */
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
KOKKOS_INLINE_FUNCTION
static void transport_substep_encode_compact_wire(const transport_substep_cell_compact &src,
                                                   transport_substep_direct_ghost_wire_rec &dst)
{
    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
        dst.Rad_E_gamma_Pred[kf] = (MyFloat)src.Rad_E_gamma_Pred[kf];
        dst.Rad_Flux_Pred[kf] = Vec3<MyFloat>{(MyFloat)src.Rad_Flux_Pred[kf][0],
                                             (MyFloat)src.Rad_Flux_Pred[kf][1],
                                             (MyFloat)src.Rad_Flux_Pred[kf][2]};
    }
    dst.Rad_Kappa_IR = (MyFloat)src.Rad_Kappa[RT_FREQ_BIN_INFRARED];
    dst.Radiation_Temperature = (MyFloat)src.Radiation_Temperature;
}
#endif

#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
struct TsubKickWire {
    transport_substep_direct_ghost_wire_rec *records = nullptr;
    const int *row_end = nullptr;
    const int *offsets = nullptr;
    const int *unchanged_slots = nullptr;
    int first_unchanged = 0;
    int tot_send = 0;
};

#endif

struct TsubKickLaunchDesc {
    const int *row_map;
    const struct transport_substep_kick_static_tile *stat;
    struct transport_substep_kick_dyn_tile *dyn;
    struct transport_substep_kick_ir_cache_tile *ir_cache;
    const struct transport_substep_out *out;
    struct transport_substep_cell_compact *cells;
    struct transport_substep_kick_ghost_export *exports;
    int *warn;
    int export_limit, cell_slots;
    int tile_offset, compact_split_exp;
    bool update_cells, tiled_stiff;
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    TsubKickWire wire;
#endif
};

struct TsubKickIRState {
    double dust_temp, radiation_temp, a0_abs;
    double donated, net_emission;
#ifdef COOLING
    /* 9 doubles (72 B/lane, identical LDS footprint to baseline): holds either the
     * pre-solve Trad gas-opacity linear coefficients (gas_abs_base >= 0) or a < 0
     * sentinel when prepare_ir hit kir.cached_ir_* with unchanged Trad. */
    double gas_abs_base, gas_abs_metal, gas_elec;
    double opacity_dust_temp;
#else
    double opacity, dust_opacity, gas_opacity;
    double gas_temp;
#endif
};

static void transport_substep_kick_launch_slice(
    const Kokkos::DefaultExecutionSpace &space, const std::string &lbl,
    int count, const int *d_row_map,
    const struct transport_substep_kick_static_tile *kstat,
    struct transport_substep_kick_dyn_tile *kdyn,
    struct transport_substep_kick_ir_cache_tile *kir_arr,
    struct transport_substep_out *kout,
    struct transport_substep_cell_compact *kcells,
    struct transport_substep_kick_ghost_export *kexp_buf,
    int k_exp_limit, int *kwarn,
    int kcells_slots, struct transport_level_rows klevels,
    double ksub_frac, int kuse_levels, int k_update_cells, bool k_record_stiff = false,
    int k_tile_offset = 0, int k_compact_split_exp = -1, bool k_tiled_stiff = false
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    , TsubKickWire wire = {}
#endif
    )
{
    if(count <= 0) {return;}
    const TsubKickLaunchDesc kick{d_row_map, kstat, kdyn, kir_arr, kout, kcells, kexp_buf, kwarn,
                                  k_exp_limit, kcells_slots, k_tile_offset, k_compact_split_exp,
                                  k_update_cells != 0, k_tiled_stiff
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
                                  , wire
#endif
    };
    using Policy = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace, Kokkos::LaunchBounds<64, 2>>;
    using ScratchView = Kokkos::View<TsubKickIRState *,
        typename Kokkos::DefaultExecutionSpace::scratch_memory_space,
        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
    constexpr int team_size = 64;
#else
    constexpr int team_size = 1;
#endif
    const int exp_teams = (count - 1) / team_size + 1;
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    const int n_unchanged = (wire.records && wire.unchanged_slots && wire.first_unchanged < wire.tot_send)
        ? (wire.tot_send - wire.first_unchanged) : 0;
    const int unch_teams = (n_unchanged > 0) ? ((n_unchanged - 1) / team_size + 1) : 0;
#else
    const int unch_teams = 0;
#endif
    const int teams = exp_teams + unch_teams;
    Policy policy(space, teams, team_size);
    policy.set_scratch_size(0, Kokkos::PerTeam(ScratchView::shmem_size(team_size)));
    Kokkos::parallel_for(lbl, policy, KOKKOS_LAMBDA(const Policy::member_type &team) {
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
            if(team.league_rank() >= exp_teams) {
                const int pos = kick.wire.first_unchanged
                              + (team.league_rank() - exp_teams) * team_size + team.team_rank();
                if(pos < kick.wire.tot_send) {
                    const int k = kick.wire.offsets ? kick.wire.offsets[pos] : pos;
                    const int slot = kick.wire.unchanged_slots[k];
                    auto &dst = kick.wire.records[k];
                    if(slot >= 0 && slot < kick.cell_slots) {
                        transport_substep_encode_compact_wire(kick.cells[slot], dst);
                    } else {
                        dst = {};
                    }
                }
                return;
            }
#endif
            ScratchView ir_state(team.team_scratch(0), team_size);
            auto &state = ir_state(team.team_rank());
            const int q_idx = team.league_rank() * team_size + team.team_rank();
            const bool valid = q_idx < count;
            int tile_q = 0;
            if(valid) {
                if(kick.tiled_stiff) {
                    if(kick.compact_split_exp >= 0) {
                        tile_q = (q_idx < kick.compact_split_exp)
                            ? q_idx
                            : (kick.tile_offset + (q_idx - kick.compact_split_exp));
                    } else {
                        tile_q = kick.tile_offset + q_idx;
                    }
                } else {
                    tile_q = (kick.row_map != nullptr) ? kick.row_map[q_idx] : q_idx;
                }
            }
            const int tile = tile_q >> kick_tile_shift;
            const int lane = tile_q & kick_tile_mask;
            const struct transport_substep_kick_static_tile &ks = kick.stat[tile];
            const int i = valid ? ks.cell_idx[lane] : -1;
            const int aa_raw = kick.tiled_stiff ? ks.out_row[lane] : tile_q;
            const int aa = (valid && aa_raw >= 0) ? aa_raw : 0;
            auto export_slot = [&]() {
                if(kick.exports == nullptr) {return -1;}
                const int slot = ks.exp_slot[lane];
                return (slot >= 0 && slot < kick.export_limit) ? slot : -1;
            };
            auto &kd = kick.dyn[tile];
            auto &kir = kick.ir_cache[tile];
            const auto &tout = kick.out[aa];
            const auto publish = [&]() {
                if(kick.update_cells && i < kick.cell_slots) {
                    auto &dst = kick.cells[i];
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        dst.Rad_E_gamma_Pred[kf] = kd.Rad_E_gamma[kf][lane];
                        dst.Rad_Flux_Pred[kf] = kd.Rad_Flux[kf].load(lane);
                    }
                    dst.Rad_Kappa[RT_FREQ_BIN_INFRARED] = kd.Rad_Kappa_IR[lane];
                    dst.Radiation_Temperature = kd.Radiation_Temperature[lane];
                }
                const int exp_q = export_slot();
                if(exp_q >= 0) {
                    auto &dst = kick.exports[exp_q];
                    dst.cell_idx = i;
                    for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                        dst.Rad_E_gamma_Pred[kf] = kd.Rad_E_gamma[kf][lane];
                        dst.Rad_Flux_Pred[kf] = kd.Rad_Flux[kf].load(lane);
                    }
                    dst.Rad_Kappa_IR = kd.Rad_Kappa_IR[lane];
                    dst.Radiation_Temperature = kd.Radiation_Temperature[lane];
                    dst.Dust_Temperature = kd.Dust_Temperature[lane];
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
                    if(kick.wire.records) {
                        const int begin = exp_q ? kick.wire.row_end[exp_q - 1] : 0;
                        const int end = kick.wire.row_end[exp_q];
                        for(int w = begin; w < end; ++w) {
                            auto &rec = kick.wire.records[kick.wire.offsets[w]];
                            for(int kf = 0; kf < N_RT_FREQ_BINS; ++kf) {
                                rec.Rad_E_gamma_Pred[kf] = kd.Rad_E_gamma[kf][lane];
                                rec.Rad_Flux_Pred[kf] = kd.Rad_Flux[kf].load(lane);
                            }
                            rec.Rad_Kappa_IR = kd.Rad_Kappa_IR[lane];
                            rec.Radiation_Temperature = kd.Radiation_Temperature[lane];
                        }
                    }
#endif
                }
            };
            const auto dt_for_row = [&]() {
                const int span = kuse_levels ? transport_level_span_of_row(klevels, aa) : 1;
                return ks.dt_phys[lane] * ksub_frac * (double)span;
            };
            const double dt_entr = valid && i >= 0 ? dt_for_row() : 0.;
            auto band_transport_rate = [&](int kf, double e0) {
#ifdef RT_RAD_PRESSURE_FORCES
                double dt_e_gamma_band = (double)tout.Dt_Rad_E_gamma[kf] + (double)ks.Dt_Rad_E_gamma_Work[kf][lane];
#else
                double dt_e_gamma_band = (double)tout.Dt_Rad_E_gamma[kf];
#endif
#ifdef RT_COMOVING
                {
#if TSUB_KICK_TRACK_ET
                    const Mat3<MyDouble> GradV{{ks.GradV[0].load(lane), ks.GradV[1].load(lane), ks.GradV[2].load(lane)}};
                    const double ET_dotdot_GradVcom = kd.ET[kf].load(lane).double_contract(GradV);
#else
                    const double ET_dotdot_GradVcom = ks.et_iso_gradv[lane];
#endif
                    const double VolP_dotdot_GradV = e0 * ET_dotdot_GradVcom * All.cf_a2inv;
                    dt_e_gamma_band += (C_LIGHT_CODE_REDUCED / C_LIGHT_CODE) * (-VolP_dotdot_GradV);
                }
#endif
                return dt_e_gamma_band;
            };

            auto band_energy = [&](double a0_abs, double e0, double total_de_dt, double dt_e_gamma_band,
                                   double &ef, double &de_abs, double &de_emission_minus_absorption,
                                   double precomp_exp = -1.0, double precomp_slab = -1.0) {
                double slabfac, e_abs_0;
                if(precomp_exp >= 0.0 && precomp_slab >= 0.0) {
                    e_abs_0 = precomp_exp;
                    slabfac = precomp_slab;
                } else {
                    if(fabs(a0_abs) * dt_entr > 50.) {a0_abs *= 50. / (fabs(a0_abs) * dt_entr);}
                    double abs_0 = DMAX(0., fabs(a0_abs) * dt_entr);
                    if((dt_entr <= 0.) || (a0_abs >= 0.) || (abs_0 <= 0.)) {abs_0 = 0.; slabfac = e_abs_0 = 1.;}
                    else if(abs_0 < 1.e-5) {slabfac = 1. - 0.5 * abs_0; e_abs_0 = 1. - abs_0;}
                    else if(abs_0 > 100.)  {slabfac = 1. / abs_0; e_abs_0 = 0.;}
                    else {
                        slabfac = slab_averaging_function(abs_0);
                        e_abs_0 = (precomp_exp >= 0.0) ? precomp_exp : rt_dust_exp(-abs_0);
                    }
                }
                const double e0_postabs = e0 * e_abs_0, de_postabs = total_de_dt * dt_entr * slabfac, f_min = 0.01;
                if(e0_postabs + de_postabs < f_min * e0_postabs) {slabfac *= fabs((1. - f_min) * e0_postabs) / (fabs(de_postabs) + MIN_REAL_NUMBER);}

                ef = e0 * e_abs_0 + total_de_dt * dt_entr * slabfac;
                if(!isfinite(ef) || !isfinite(total_de_dt)) {
                    if(kick.warn) {Kokkos::atomic_inc(&kick.warn[0]);}
                    return false;
                }
                if(ef < 0.) {ef = 0.;}
                de_abs = e0 + total_de_dt * dt_entr - ef;
                de_emission_minus_absorption = ef - DMAX(0., (e0 + dt_e_gamma_band * dt_entr * slabfac));
                if(!isfinite(de_abs) || !isfinite(de_emission_minus_absorption)) {
                    if(kick.warn) {Kokkos::atomic_inc(&kick.warn[0]);}
                    return false;
                }
                if(de_abs <= 0.) {de_abs = 0.;}
                return true;
            };

#if !TSUB_KICK_TRACK_ET
            SymmetricTensor2<MyFloat> ET_iso;
            ET_iso.set_isotropic(1. / 3.);
#endif
            auto band_flux = [&](int kf, double kappa_band, double e0, double ef, double de_emission_minus_absorption,
                                 bool prescaled_grad = false, bool have_nom_f = false,
                                 double f00_nom = 0.0, double f11_nom = -1.0) {
                /* Compact HBM requires explicit flux evolution. */
                double f00 = 0.0, f11 = 0.0;
                double gfac = 1.0;
                if(have_nom_f) {
                    if(f11_nom < 0.0) {return;}
                    f00 = f00_nom;
                    f11 = f11_nom;
                } else {
                    const double teqm_inv = kappa_band * ks.rho_phys[lane] * C_LIGHT_CODE_REDUCED + MIN_REAL_NUMBER;
                    const double tau = dt_entr * teqm_inv;
                    if(!(tau > 0. && isfinite(tau))) {return;}
                    if(tau <= 0.04) {
                        f11 = tau - 0.5 * tau * tau + tau * tau * tau / 6.;
                        f00 = 1. - f11;
                    } else {
                        f00 = rt_dust_exp(-tau);
                        f11 = 1. - f00;
                    }
                    if(!isfinite(f00) || !isfinite(f11)) {f00 = 1.; f11 = 0.;}
                    if(tau >= 20.) {f00 = DMAX(0., DMIN(1.e-11, f00)); f11 = 1. - f00;}
                    if(!prescaled_grad) {
                        gfac = (ks.Mass[lane] / ks.rho_phys[lane]) * (C_LIGHT_CODE_REDUCED * C_LIGHT_CODE_REDUCED / teqm_inv) * All.cf_a3inv / All.cf_atime;
                    }
                }
                const double E_rad_forflux = 0.5 * (e0 + ef);
                Vec3<double> v_i = kd.Vel.load(lane) * (RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS / All.cf_atime);
#if TSUB_KICK_TRACK_ET
                Vec3<double> vdh = E_rad_forflux * (v_i + kd.ET[kf].load(lane).matvec(v_i));
#else
                Vec3<double> vdh = E_rad_forflux * (v_i + ET_iso.matvec(v_i));
#endif
                double f_mag = 0.0;
                auto advance_component = [&](int k_dir) {
                    double delta_flux_eff = 0.;
                    delta_flux_eff -= prescaled_grad
                        ? (double)ks.Grad_Rad_E_ET[kf].component[k_dir][lane]
                        : (gfac * ks.Grad_Rad_E_ET[kf].component[k_dir][lane]);
                    delta_flux_eff += vdh[k_dir];
                    double flux_0 = (double)kd.Rad_Flux[kf].component[k_dir][lane] + v_i[k_dir] * de_emission_minus_absorption;
                    double flux_f = flux_0 * f00 + delta_flux_eff * f11;
                    kd.Rad_Flux[kf].component[k_dir][lane] = (MyFloat)flux_f;
                    f_mag += flux_f * flux_f;
                };
                advance_component(0);
                advance_component(1);
                advance_component(2);
                if(f_mag > 0.) {
                    f_mag = sqrt(f_mag);
                    const double fmag_max = C_LIGHT_CODE_REDUCED * ef;
                    if(f_mag > fmag_max) {
                        const double sc = fmag_max / f_mag;
                        kd.Rad_Flux[kf].component[0][lane] *= (MyFloat)sc;
                        kd.Rad_Flux[kf].component[1][lane] *= (MyFloat)sc;
                        kd.Rad_Flux[kf].component[2][lane] *= (MyFloat)sc;
                    }
                }
            };

            const auto prepare_ir = [&]() -> bool {
                if(!valid || (kick.warn && Kokkos::atomic_load(&kick.warn[0]) > 0)) {return false;}
                if(i < 0) {
                    const int exp_q = export_slot();
                    if(exp_q >= 0) {kick.exports[exp_q].cell_idx = -1;}
                    return false;
                }
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
#ifdef RT_RAD_PRESSURE_FORCES
                    const double dte = (double)tout.Dt_Rad_E_gamma[kf] + (double)ks.Dt_Rad_E_gamma_Work[kf][lane];
#else
                    const double dte = (double)tout.Dt_Rad_E_gamma[kf];
#endif
                    kd.Last_Dt_Rad_E_gamma[kf][lane] = (MyFloat)dte;
                }
                const double dt_ir_tw = (double)tout.Dt_Rad_E_gamma_T_weighted_IR;
                kd.Last_Dt_Rad_E_gamma_T_weighted_IR[lane] = (MyFloat)dt_ir_tw;

                if(!(dt_entr > 0.0)) {publish(); return false;}
                const double T_min = get_min_allowed_dustIRrad_temperature();
                double total_erad_emission_minus_absorption = 0.0;
                double E_abs_tot_toIR = 0.0;
                double Tdust_cur = (double)kd.Dust_Temperature[lane];
#if !defined(COOLING)
                {
                    double Rad_E_gamma_tot = 0.0;
                    for(int j = 0; j < N_RT_FREQ_BINS; j++) {Rad_E_gamma_tot += (double)kd.Rad_E_gamma[j][lane];}
                    const double a_rad_inverse = C_LIGHT_CGS / (4. * 5.67e-5);
                    const double u_gamma = Rad_E_gamma_tot * ks.vol_inv_phys[lane] * UNIT_PRESSURE_IN_CGS;
                    Tdust_cur = sqrt(sqrt(u_gamma * a_rad_inverse));
                }
#endif
                if(Tdust_cur <= T_min) {Tdust_cur = T_min;}
#ifndef COOLING
                const double T_gas = Tdust_cur;
#endif
                double ir_fdust_T = -1.0, ir_fdust_val = 0.0;
                auto eval_fdust_cached = [&](double td) -> double {
                    if(td != ir_fdust_T) {ir_fdust_val = rt_ir_fdust_vs_solar_pure(td); ir_fdust_T = td;}
                    return ir_fdust_val;
                };
#if RT_FREQ_BIN_INFRARED > 0
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
#pragma unroll 1
#endif
                for(int kf = 0; kf < RT_FREQ_BIN_INFRARED; kf++) {
                    double a0_abs = 0.0;
                    bool handled_dust_band = false;
#ifdef RT_PHOTOELECTRIC
                    if(kf == RT_FREQ_BIN_PHOTOELECTRIC) {
                        const double z_d = ks.nonir_Zfac[lane] * eval_fdust_cached(Tdust_cur);
                        a0_abs = -((C_LIGHT_CODE_REDUCED) * 0.5 * ((DMAX(ks.nonir_kappa_HHe[lane], 720. * DMAX(1.e-4, z_d)) * UNIT_SURFDEN_IN_CGS) * ks.rho_phys[lane]));
                        handled_dust_band = true;
                    }
#endif
#ifdef RT_LYMAN_WERNER
                    if(!handled_dust_band && kf == RT_FREQ_BIN_LYMAN_WERNER) {
                        const double fd = eval_fdust_cached(Tdust_cur);
                        a0_abs = -((C_LIGHT_CODE_REDUCED) * 0.5 * ((DMAX(ks.nonir_kappa_HHe[lane], 900. * ks.nonir_Zfac[lane] * fd) * UNIT_SURFDEN_IN_CGS) * ks.rho_phys[lane]));
                        handled_dust_band = true;
                    }
#endif
#ifdef RT_NUV
                    if(!handled_dust_band && kf == RT_FREQ_BIN_NUV) {
                        const double fd = eval_fdust_cached(Tdust_cur);
                        a0_abs = -((C_LIGHT_CODE_REDUCED) * 0.5 * ((DMAX(ks.nonir_kappa_HHe[lane], 480. * ks.nonir_Zfac[lane] * fd) * UNIT_SURFDEN_IN_CGS) * ks.rho_phys[lane]));
                        handled_dust_band = true;
                    }
#endif
#ifdef RT_OPTICAL_NIR
                    if(!handled_dust_band && kf == RT_FREQ_BIN_OPTICAL_NIR) {
                        const double fd = eval_fdust_cached(Tdust_cur);
                        a0_abs = -((C_LIGHT_CODE_REDUCED) * 0.5 * ((DMAX(ks.nonir_kappa_HHe[lane], 180. * ks.nonir_Zfac[lane] * fd) * UNIT_SURFDEN_IN_CGS) * ks.rho_phys[lane]));
                        handled_dust_band = true;
                    }
#endif
#if TSUB_KICK_FIXED_BANDS > 0
                    double precomp_eabs = -1.0, precomp_slab = -1.0;
                    if(!handled_dust_band) {
                        const int fixed_slot = kick_fixed_band_slot(kf);
                        a0_abs = ks.a0_abs_fixed[fixed_slot][lane];
                        if(dt_entr == ks.dt_nom[lane] && ks.dt_nom[lane] > 0.0) {
                            precomp_eabs = ks.fixed_eabs_nom[fixed_slot][lane];
                            precomp_slab = ks.fixed_slab_nom[fixed_slot][lane];
                        }
                    }
#else
                    const double precomp_eabs = -1.0, precomp_slab = -1.0;
#endif

                    const double e0 = (double)kd.Rad_E_gamma[kf][lane];
                    const double dt_e_gamma_band = band_transport_rate(kf, e0);
                    const double total_de_dt = (double)ks.Rad_Je[kf][lane] + dt_e_gamma_band;
                    double ef, de_abs, de_emission_minus_absorption;
                    if(!band_energy(a0_abs, e0, total_de_dt, dt_e_gamma_band, ef, de_abs, de_emission_minus_absorption, precomp_eabs, precomp_slab)) {return false;}

                    const int donation_target_bin = rt_get_donation_target_bin(kf);
                    if(donation_target_bin == RT_FREQ_BIN_INFRARED) {
                        E_abs_tot_toIR += de_abs / (MIN_REAL_NUMBER + dt_entr);
                    } else if(donation_target_bin >= 0) {
                        kd.Rad_E_gamma[donation_target_bin][lane] += (MyFloat)de_abs;
                    }
                    if(ef < 0.) {ef = 0.;}
                    kd.Rad_E_gamma[kf][lane] = (MyFloat)DMAX(ef, 0.);
                    const bool dt_matches_nom = (dt_entr == ks.dt_nom[lane] && ks.dt_nom[lane] > 0.0);
                    band_flux(kf, (double)ks.Rad_Kappa_static[kf][lane], e0, ef, de_emission_minus_absorption,
                              /*prescaled_grad=*/true, /*have_nom_f=*/dt_matches_nom,
                              ks.nonir_f00_nom[kf][lane], ks.nonir_f11_nom[kf][lane]);
                    total_erad_emission_minus_absorption += de_emission_minus_absorption;
                }
#endif

                /* IR consumes the ordered non-IR donations in this same kick. */
                double Trad_cur = (double)kd.Radiation_Temperature[lane];
                struct rt_ir_trad_gas_cache ir_trad_tc;
                ir_trad_tc.Trad_eval = -1.0;
                ir_trad_tc.have_k_electron = 0;
                ir_trad_tc.k_electron = 0.0;
                constexpr int kf = RT_FREQ_BIN_INFRARED;
                double ir_ktot, ir_kd_abs, ir_kgas_abs, ir_tdust_eval, ir_trad_eval;
                double a0_abs;
                bool ir_used_warm_cache = false;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                uint32_t ir_kappa_misses = 0u;
#endif
                if(isnan(Tdust_cur)) {Tdust_cur = 1.e4;}
                if(Tdust_cur <= T_min) {Tdust_cur = T_min;}
                if(Trad_cur  <= T_min) {Trad_cur  = T_min;}
                ir_tdust_eval = Tdust_cur;
                ir_trad_eval  = Trad_cur;
                if(kir.cached_ir_tdust[lane] > (MyFloat)0.0
                   && ir_tdust_eval == (double)kir.cached_ir_tdust[lane]
                   && ir_trad_eval  == (double)kir.cached_ir_trad[lane]) {
                    ir_ktot     = kir.cached_ir_ktot[lane];
                    ir_kd_abs   = kir.cached_ir_kd_abs[lane];
                    ir_kgas_abs = kir.cached_ir_kg_abs[lane];
                    ir_used_warm_cache = true;
                } else {
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                    if(k_record_stiff) {++ir_kappa_misses;}
#endif
                    const double fd0 = eval_fdust_cached(ir_tdust_eval);
                    double kd_tot = 0, kd_abs = 0, kg_tot = 0, kg_abs = 0;
                    rt_kappa_adaptive_IR_from_cache(ir_tdust_eval, ir_trad_eval, fd0, 1, 1,
                                                    ks.ir_gas_st.load(lane), &ir_trad_tc, &kd_tot, &kd_abs, &kg_tot, &kg_abs);
                    ir_ktot     = kd_tot + kg_tot;
                    ir_kd_abs   = kd_abs;
                    ir_kgas_abs = kg_abs;
                }
                const double k_abs = ir_kd_abs + ir_kgas_abs;
                a0_abs = -((C_LIGHT_CODE_REDUCED) * (k_abs / (MIN_REAL_NUMBER + ir_ktot)) * (ir_ktot * ks.rho_phys[lane]));
                const double e0 = (double)kd.Rad_E_gamma[kf][lane];
                const double dt_e_gamma_band = band_transport_rate(kf, e0);
                if(dt_e_gamma_band != 0.0) {
                    double dE_fac  = dt_e_gamma_band * dt_entr;
                    double dTE_fac = dt_ir_tw * dt_entr;
                    const double dE_abs = -e0 * (1. - rt_dust_exp(a0_abs * dt_entr));
                    const double T_max = (dTE_fac != 0.0) ? DMAX(Trad_cur, dE_fac / dTE_fac)
                                                          : ((dE_fac > 0.0) ? MAX_REAL_NUMBER : Trad_cur);
                    double rfac = 1.0;
                    if(dE_fac < -0.5 * (e0 + dE_abs)) {rfac = fabs(0.5 * (e0 + dE_abs)) / fabs(dE_fac);}
                    else if(dE_fac > 0.5 * e0)        {rfac = 0.5 * e0 / dE_fac;}
                    dE_fac *= rfac; dTE_fac *= rfac;
                    Trad_cur = (e0 + dE_fac) / (MIN_REAL_NUMBER + DMAX(0., e0 / Trad_cur + dTE_fac));
                    Trad_cur = DMIN(Trad_cur, T_max);
                    Trad_cur = DMAX(Trad_cur, DMAX(T_min, MIN_REAL_NUMBER));
                    if(Trad_cur != ir_trad_eval || Tdust_cur != ir_tdust_eval) {
                        ir_used_warm_cache = false;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                        if(k_record_stiff) {++ir_kappa_misses;}
#endif
                        if(isnan(Tdust_cur)) {Tdust_cur = 1.e4;}
                        if(Tdust_cur <= T_min) {Tdust_cur = T_min;}
                        if(Trad_cur  <= T_min) {Trad_cur  = T_min;}
                        ir_tdust_eval = Tdust_cur;
                        ir_trad_eval  = Trad_cur;
                        const double fd1 = eval_fdust_cached(ir_tdust_eval);
                        double kd_tot = 0, kd_abs = 0, kg_tot = 0, kg_abs = 0;
                        rt_kappa_adaptive_IR_from_cache(ir_tdust_eval, ir_trad_eval, fd1, 1, 1,
                                                        ks.ir_gas_st.load(lane), &ir_trad_tc, &kd_tot, &kd_abs, &kg_tot, &kg_abs);
                        ir_ktot     = kd_tot + kg_tot;
                        ir_kd_abs   = kd_abs;
                        ir_kgas_abs = kg_abs;
                        const double k_abs = kd_abs + kg_abs;
                        a0_abs = -((C_LIGHT_CODE_REDUCED) * (k_abs / (MIN_REAL_NUMBER + ir_ktot)) * (ir_ktot * ks.rho_phys[lane]));
                    }
                }
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                if(k_record_stiff && ir_kappa_misses > 0u) {
                    const uint32_t next_ex = (uint32_t)kd.kick_excess_evals[lane] + 2u * ir_kappa_misses;
                    kd.kick_excess_evals[lane] = (uint16_t)((next_ex < 65535u) ? next_ex : 65535u);
                }
#endif
                state.dust_temp = Tdust_cur;
                state.radiation_temp = Trad_cur;
                state.a0_abs = a0_abs;
                state.donated = E_abs_tot_toIR;
                state.net_emission = total_erad_emission_minus_absorption;
#ifdef COOLING
                {
                    const double Trad_clamped = DMAX(Trad_cur, MIN_REAL_NUMBER);
                    if(ir_trad_tc.Trad_eval == Trad_clamped && ir_trad_tc.have_k_electron) {
                        double g_base = -1.0, g_metal = 0.0, g_elec = 0.0;
                        rt_ir_gas_linear_coeffs(ks.ir_gas_st.load(lane), Trad_clamped, &ir_trad_tc,
                                                &g_base, &g_metal, &g_elec);
                        state.gas_abs_base  = g_base;
                        state.gas_abs_metal = g_metal;
                        state.gas_elec      = g_elec;
                    } else if(ir_used_warm_cache) {
                        /* Explicit sentinel: prepare_ir hit kir.cached_ir_* with no recompute. */
                        state.gas_abs_base  = -2.0;
                        state.gas_abs_metal = 0.0;
                        state.gas_elec      = 0.0;
                    } else {
                        state.gas_abs_base  = -1.0;
                        state.gas_abs_metal = 0.0;
                        state.gas_elec      = 0.0;
                    }
                    state.opacity_dust_temp = Tdust_cur;
                }
#else
                state.opacity = ir_ktot;
                state.dust_opacity = ir_kd_abs;
                state.gas_opacity = ir_kgas_abs;
                state.gas_temp = T_gas;
#endif
                return true;
            };
            const bool advance = prepare_ir();
#ifdef COOLING
            // Separate the producer and consumer scopes even for partially active teams.
            team.team_barrier();
            if(advance) {
                const double old_dust_temp = state.dust_temp;
                const double e0_ir = (double)kd.Rad_E_gamma[RT_FREQ_BIN_INFRARED][lane];
                const double total_absorption_rate = state.donated + fabs(state.a0_abs) * e0_ir;
                const double dust_absorption_rate = total_absorption_rate * ks.vol_inv_phys[lane] * C_LIGHT_CODE / C_LIGHT_CODE_REDUCED;
#if defined(TRANSPORT_SUBCYCLE_CELL_LEVELS) && defined(RT_INFRARED)
                int dust_evals = 0;
                const double dust_temp = rt_eqm_dust_temp_from_context_pure(ks.cell_idx[lane], ks.T_gas[lane],
                    dust_absorption_rate, old_dust_temp, ks.dedt_ctx.load(lane), &dust_evals);
                if(k_record_stiff) {
                    const uint32_t excess = (dust_evals > 1) ? (uint32_t)(dust_evals - 1) : 0u;
                    if(excess > 0u) {
                        const uint32_t next_ex = (uint32_t)kd.kick_excess_evals[lane] + excess;
                        kd.kick_excess_evals[lane] = (uint16_t)((next_ex < 65535u) ? next_ex : 65535u);
                    }
                    if(kd.kick_sub_count[lane] < 255u) {kd.kick_sub_count[lane] = (uint8_t)(kd.kick_sub_count[lane] + 1u);}
                }
#else
                const double dust_temp = rt_eqm_dust_temp_from_context_pure(ks.cell_idx[lane], ks.T_gas[lane],
                    dust_absorption_rate, old_dust_temp, ks.dedt_ctx.load(lane));
#endif
                state.opacity_dust_temp = old_dust_temp;
                state.dust_temp = dust_temp;
            }
            team.team_barrier();
#endif
            if(!advance) {return;}
            // Reload band state after the root solve. The ordinary rate expression
            // retains its original precision, even when the stored rate is MyFloat.
            const double a0_abs = state.a0_abs;
            const double E_abs_tot_toIR = state.donated;
            double total_erad_emission_minus_absorption = state.net_emission;
            double Tdust_cur = state.dust_temp;
#ifdef COOLING
            const double opacity_dust_temp = state.opacity_dust_temp;
#else
            const double opacity_dust_temp = Tdust_cur;
#endif
            double Trad_cur = state.radiation_temp;
#ifdef COOLING
            const double T_gas = ks.T_gas[lane];
#else
            const double T_gas = state.gas_temp;
#endif
            const double T_min = get_min_allowed_dustIRrad_temperature();
            double ir_fdust_T = -1.0, ir_fdust_val = 0.0;
            auto eval_fdust_cached = [&](double td) -> double {
                if(td != ir_fdust_T) {ir_fdust_val = rt_ir_fdust_vs_solar_pure(td); ir_fdust_T = td;}
                return ir_fdust_val;
            };
            // Rebuild the gas-opacity cache on demand after the solve.
            rt_ir_trad_gas_cache ir_trad_tc;
            ir_trad_tc.Trad_eval = -1.0;
            ir_trad_tc.have_k_electron = 0;
            ir_trad_tc.k_electron = 0.0;
            double ir_last_ktot, ir_last_kd_abs, ir_last_kg_abs, ir_last_tdust, ir_last_trad;
            {
                constexpr int kf = RT_FREQ_BIN_INFRARED;
                const double e0 = (double)kd.Rad_E_gamma[kf][lane];
                const double dt_e_gamma_band = band_transport_rate(kf, e0);
                if(Tdust_cur < T_min) {Tdust_cur = T_min;}
                const double Tdust_eff = Tdust_cur, Trad_eff = Trad_cur;
#ifdef COOLING
                double kappa_gas = 0.0, kappa_dust_abs = 0.0, kappa_total = 0.0;
                if(Tdust_eff == opacity_dust_temp && state.gas_abs_base == -2.0) {
                    kappa_total    = kir.cached_ir_ktot[lane];
                    kappa_dust_abs = kir.cached_ir_kd_abs[lane];
                    kappa_gas      = kir.cached_ir_kg_abs[lane];
                } else if(state.gas_abs_base != -2.0 && state.gas_abs_base != -1.0) {
                    const double fd2 = eval_fdust_cached(Tdust_eff);
                    const struct rt_ir_gas_cell_state gas_st = ks.ir_gas_st.load(lane);
                    double kd_tot = 0., kd_abs = 0., kg_tot = 0., kg_abs = 0.;
                    rt_kappa_adaptive_IR_from_cache(Tdust_eff, Trad_eff, fd2, 1, 0,
                                                    gas_st, &ir_trad_tc, &kd_tot, &kd_abs, nullptr, nullptr);
                    rt_ir_gas_eval_from_linear(gas_st, fd2, state.gas_abs_base, state.gas_abs_metal, state.gas_elec,
                                               &kg_tot, &kg_abs);
                    kappa_gas = kg_abs;
                    kappa_dust_abs = kd_abs;
                    kappa_total = kd_tot + kg_tot;
                } else {
                    const double fd2 = eval_fdust_cached(Tdust_eff);
                    double kd_tot = 0., kd_abs = 0., kg_tot = 0., kg_abs = 0.;
                    rt_kappa_adaptive_IR_from_cache(Tdust_eff, Trad_eff, fd2, 1, 1,
                                                    ks.ir_gas_st.load(lane), &ir_trad_tc, &kd_tot, &kd_abs, &kg_tot, &kg_abs);
                    kappa_gas = kg_abs;
                    kappa_dust_abs = kd_abs;
                    kappa_total = kd_tot + kg_tot;
                }
#else
                double kappa_gas = state.gas_opacity, kappa_dust_abs = state.dust_opacity, kappa_total = state.opacity;
                if(Tdust_eff != opacity_dust_temp) {
                    const double fd2 = eval_fdust_cached(Tdust_eff);
                    double kd_tot = 0, kd_abs = 0, kg_tot = 0, kg_abs = 0;
                    rt_kappa_adaptive_IR_from_cache(Tdust_eff, Trad_eff, fd2, 1, 1,
                                                    ks.ir_gas_st.load(lane), &ir_trad_tc, &kd_tot, &kd_abs, &kg_tot, &kg_abs);
                    kappa_gas = kg_abs;
                    kappa_dust_abs = kd_abs;
                    kappa_total = kd_tot + kg_tot;
                }
#endif
                ir_last_ktot   = kappa_total;
                ir_last_kd_abs = kappa_dust_abs;
                ir_last_kg_abs = kappa_gas;
                ir_last_tdust  = Tdust_eff;
                ir_last_trad   = Trad_eff;
                const double IRBand_opacity_fraction_from_gas_absorption = kappa_gas / (kappa_total + MIN_REAL_NUMBER);
                const double total_de_dt = (E_abs_tot_toIR + (double)ks.Rad_Je[kf][lane]) + dt_e_gamma_band;
                double ir_precomp_exp = -1.0;
                if(Tdust_eff <= MAX_DUST_TEMP) {
                    const double T_max = DMAX(DMAX(Trad_eff, Tdust_eff), T_gas);
                    const double ir_tau_abs = fabs(a0_abs * dt_entr);
                    const double frac_unabsorbed = rt_dust_exp(-ir_tau_abs);
                    if(a0_abs < 0. && dt_entr > 0. && ir_tau_abs >= 1.e-5 && ir_tau_abs <= 50.) {
                        ir_precomp_exp = frac_unabsorbed;
                    }
                    const double e_absorbed = E_abs_tot_toIR * dt_entr + e0 * (1. - frac_unabsorbed);
                    const double e_unabsorbed = e0 * frac_unabsorbed + DMAX(dt_e_gamma_band * dt_entr, 0.);
                    const double etot_em_gas = e_absorbed * IRBand_opacity_fraction_from_gas_absorption + (double)ks.Rad_Je[kf][lane] * dt_entr;
                    const double etot_em_dust = e_absorbed * (1. - IRBand_opacity_fraction_from_gas_absorption);
                    const double Trad_new = (e_unabsorbed + etot_em_gas + etot_em_dust + MIN_REAL_NUMBER)
                        / (MIN_REAL_NUMBER + e_unabsorbed / Trad_eff + etot_em_gas / DMAX(Trad_eff, T_gas) + etot_em_dust / Tdust_eff);
                    Trad_cur = DMIN(Trad_new, T_max);
                }
                if(Trad_cur < T_min) {Trad_cur = T_min;}
                double ef, de_abs, de_emission_minus_absorption;
                if(!band_energy(a0_abs, e0, total_de_dt, dt_e_gamma_band, ef, de_abs, de_emission_minus_absorption, ir_precomp_exp)) {return;}
#ifdef COOLING
                const double de_reemit = de_abs * (1. - IRBand_opacity_fraction_from_gas_absorption);
                const double de_heat = (de_abs * IRBand_opacity_fraction_from_gas_absorption) / ks.Mass[lane];
                ef += de_reemit;
                const double next_u_ir_pending = kd.InternalEnergy_FromIR_Pending[lane] + de_heat;
                if(!isfinite(ef) || !isfinite(next_u_ir_pending)) {
                    if(kick.warn) {Kokkos::atomic_inc(&kick.warn[0]);}
                    return;
                }
                kd.InternalEnergy_FromIR_Pending[lane] = next_u_ir_pending;
#else
                const double de_reemit = e0 + total_de_dt * dt_entr - ef;
                ef += de_reemit;
                if(!isfinite(ef)) {
                    if(kick.warn) {Kokkos::atomic_inc(&kick.warn[0]);}
                    return;
                }
#endif
                if(ef < 0.) {ef = 0.;}
                kd.Rad_E_gamma[kf][lane] = (MyFloat)DMAX(ef, 0.);
                band_flux(kf, (double)kd.Rad_Kappa_IR[lane], e0, ef, de_emission_minus_absorption);
                total_erad_emission_minus_absorption += de_emission_minus_absorption;
            }

            const double mom_fac = 1. - RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS * total_erad_emission_minus_absorption
                                   / (ks.Mass[lane] * C_LIGHT_CODE_REDUCED * C_LIGHT_CODE_REDUCED);
            if(!(mom_fac > 0. && mom_fac <= 2.)) {
                if(kick.warn) {Kokkos::atomic_inc(&kick.warn[1]);}
            }
            for(int k_dir = 0; k_dir < 3; k_dir++) {
                kd.dp.component[k_dir][lane]  += kd.Vel.component[k_dir][lane] * (mom_fac - 1.) * ks.Mass[lane];
                kd.Vel.component[k_dir][lane] *= mom_fac;
            }

#ifdef RT_ISRF_BACKGROUND
            {
                if(DMAX(DMAX(ks.Pos.component[0][lane], ks.Pos.component[1][lane]), ks.Pos.component[2][lane]) > 0.9 * All.BoxSize ||
                   DMIN(DMIN(ks.Pos.component[0][lane], ks.Pos.component[1][lane]), ks.Pos.component[2][lane]) < 0.1 * All.BoxSize) {
                    const double vol_phys = ks.Mass[lane] / ks.rho_phys[lane];
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {
                        kd.Rad_E_gamma[k][lane] = (MyFloat)(get_background_isrf_urad_band(k) * vol_phys);
                        kd.Rad_Flux[k].store(lane, {});
                    }
                    Trad_cur  = background_isrf_cmb_Teff();
                    Tdust_cur = DMIN(All.InitRadiationTemp, 100.);
                } else {
                    for(int k = 0; k < N_RT_FREQ_BINS; k++) {kd.Rad_E_gamma[k][lane] = (MyFloat)DMAX((double)kd.Rad_E_gamma[k][lane], MIN_REAL_NUMBER);}
                }
            }
#endif

            /* Final IR kappa refresh (reuses cached ir_last_ktot when temps match) and persist across substeps. */
            {
                if(isnan(Tdust_cur)) {Tdust_cur = 1.e4;}
                if(Tdust_cur <= T_min) {Tdust_cur = T_min;}
                if(Trad_cur  <= T_min) {Trad_cur  = T_min;}
                double fin_ktot = 0.0, fin_kd_abs = 0.0, fin_kg_abs = 0.0;
                if(Tdust_cur == ir_last_tdust && Trad_cur == ir_last_trad) {
                    fin_ktot   = ir_last_ktot;
                    fin_kd_abs = ir_last_kd_abs;
                    fin_kg_abs = ir_last_kg_abs;
                } else {
                    const double fd_f = eval_fdust_cached(Tdust_cur);
                    double kd_tot = 0, kd_abs = 0, kg_tot = 0, kg_abs = 0;
                    rt_kappa_adaptive_IR_from_cache(Tdust_cur, Trad_cur, fd_f, 1, 1,
                                                    ks.ir_gas_st.load(lane), &ir_trad_tc, &kd_tot, &kd_abs, &kg_tot, &kg_abs);
                    fin_ktot   = kd_tot + kg_tot;
                    fin_kd_abs = kd_abs;
                    fin_kg_abs = kg_abs;
                }
                kd.Rad_Kappa_IR[lane] = (MyFloat)fin_ktot;
                const MyFloat td_stored = (MyFloat)Tdust_cur;
                const MyFloat tr_stored = (MyFloat)Trad_cur;
                if((double)td_stored == Tdust_cur && (double)tr_stored == Trad_cur) {
                    kir.cached_ir_tdust[lane]  = td_stored;
                    kir.cached_ir_trad[lane]   = tr_stored;
                    kir.cached_ir_ktot[lane]   = fin_ktot;
                    kir.cached_ir_kd_abs[lane] = fin_kd_abs;
                    kir.cached_ir_kg_abs[lane] = fin_kg_abs;
                } else {
                    kir.cached_ir_tdust[lane] = (MyFloat)(-1.0);
                }
            }
            kd.Dust_Temperature[lane]      = (MyFloat)Tdust_cur;
            kd.Radiation_Temperature[lane] = (MyFloat)Trad_cur;

            /* Eddington tensor update (matches rt_eddington_update_calculation). */
#if defined(RT_M1) && !defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM) && !defined(RT_OTVET)
            {
                const double V_j_inv = ks.Density[lane] / ks.Mass[lane];
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
#pragma unroll 1
#endif
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    Vec3<double> n_flux_j = {};
                    Vec3<double> flux_vol = Vec3<double>{(double)kd.Rad_Flux[kf].component[0][lane], (double)kd.Rad_Flux[kf].component[1][lane], (double)kd.Rad_Flux[kf].component[2][lane]} * V_j_inv;
                    double fmag_j = flux_vol.norm_sq();
                    if(fmag_j <= 0.) {fmag_j = 0.;} else {fmag_j = sqrt(fmag_j); n_flux_j = flux_vol / fmag_j;}
                    double f_chifac = fmag_j / (MIN_REAL_NUMBER + C_LIGHT_CODE_REDUCED * (double)kd.Rad_E_gamma[kf][lane] * V_j_inv);
                    if(f_chifac < 0. || fmag_j <= 0.) {f_chifac = 0.;}
                    if(f_chifac < 0.01)   {f_chifac = 0.01;}
                    if(f_chifac > 0.9999) {f_chifac = 0.9999;}
                    const double chi_j = (3. + 4. * f_chifac * f_chifac) / (5. + 2. * sqrt(4. - 3. * f_chifac * f_chifac));
                    const double chifac_iso_j = 0.5 * (1. - chi_j);
                    const double chifac_n_j   = 0.5 * (3. * chi_j - 1.);
                    for(int k = 0; k < 3; k++) for(int k2 = k; k2 < 3; k2++) {kd.ET[kf].component[SymmetricTensor2<MyFloat>::flat_index(k, k2)][lane] = (MyFloat)(chifac_n_j * n_flux_j[k] * n_flux_j[k2]);}
                    kd.ET[kf].component[SymmetricTensor2<MyFloat>::flat_index(0, 0)][lane] += (MyFloat)chifac_iso_j;
                    kd.ET[kf].component[SymmetricTensor2<MyFloat>::flat_index(1, 1)][lane] += (MyFloat)chifac_iso_j;
                    kd.ET[kf].component[SymmetricTensor2<MyFloat>::flat_index(2, 2)][lane] += (MyFloat)chifac_iso_j;
                }
            }
#elif !defined(RT_OTVET) && TSUB_KICK_TRACK_ET
            SymmetricTensor2<MyFloat> iso;
            iso.set_isotropic(1. / 3.);
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
#pragma unroll 1
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {kd.ET[kf].store(lane, iso);}
#endif

            /* Validate final radiation energies after re-emission, bin donations, and optional ISRF
             * background before publishing to compact device cells or allowing host export/flush. */
#if defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA)
#pragma unroll 1
#endif
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                if(!isfinite((double)kd.Rad_E_gamma[kf][lane])) {
                    if(kick.warn) {Kokkos::atomic_inc(&kick.warn[0]);}
                    return;
                }
            }

            publish();
    });
}

/* Boundary publish is deferred into next round's ghost unpack kernel via
 * hydro_substep_dev_cache_set_pending_boundary_publish() (or flushed on demand). */

void transport_substep_kick_hbm_copy_warn_async(const Kokkos::DefaultExecutionSpace *stream = nullptr);
int  transport_substep_kick_hbm_check_warn_fenced(void);

static int transport_substep_kick_export_count(int n_act, int is_last_round)
{
    if(is_last_round || n_act <= 0 || NTask <= 1 || g_kick_hbm_exp_n <= 0) {return 0;}
    if(g_kick_dev_partitioned) {
        const int bi = transport_substep_kick_find_bound_idx(n_act);
        if(bi >= 0) {return g_kick_dev_bound_exp[bi];}
        if(g_kick_hbm_tiled_stiff) {
            gizmo_request_controlled_stop(7718,
                "transport_substep_kick_export_count: missing stride bound for tiled-stiff layout",
                __FILE__, __LINE__, __FUNCTION__);
            return 0;
        }
        if(g_kick_export_rows.empty()
           && !transport_substep_kick_materialize_host_maps(/*need_cell_idx=*/false, /*need_export_rows=*/true)) {
            gizmo_request_controlled_stop(7718,
                "transport_substep_kick_export_count: failed to materialize host export rows",
                __FILE__, __LINE__, __FUNCTION__);
            return 0;
        }
    }
    return (int)(std::lower_bound(g_kick_export_rows.begin(), g_kick_export_rows.end(), n_act)
                 - g_kick_export_rows.begin());
}

#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
static int transport_substep_kick_overlap_interior_count(int n_act, int n_exp, int c_max,
                                                         int is_last_round, bool split_flux, TsubWireStage stage)
{
    if(is_last_round || c_max < 0 || NTask <= 1) {return -1;}
    if(n_act <= 0) {
        transport_substep_note_wire_probe(stage, TsubWireProbe::NoRows);
        return -1;
    }
    if(!g_kick_hbm_active || n_act > g_kick_hbm_rows || !hydro_substep_dev_cache_can_pack_ghosts_device()) {
        transport_substep_note_wire_probe(stage, TsubWireProbe::Cache);
        return -1;
    }
    /* Every updating row is an export. Use the contiguous prefix and send
     * immediately, even though this rank has no interior work to overlap. */
    if(n_exp == n_act) {return 0;}
    // With no exporting rows in this prefix, the interior uses the original row order.
    if(n_exp == 0) {return n_act;}
    if(!g_kick_row_maps_valid || !g_kick_dev_int_rows
       || (n_exp > 0 && (!g_kick_dev_exp_rows || n_exp > g_kick_dev_exp_rows_cap))) {
        transport_substep_note_wire_probe(stage, TsubWireProbe::RowMap);
        return -1;
    }
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    if(split_flux && n_exp > 0 && !g_kick_wire_map_ready) {
        transport_substep_note_wire_probe(stage, TsubWireProbe::Fanout);
        return -1;
    }
#else
    (void)split_flux;
#endif
    int n_int = -1;
    if(g_kick_dev_partitioned && g_kick_interior_rows.empty()) {
        n_int = n_act - n_exp;
    } else {
        n_int = (int)(std::lower_bound(g_kick_interior_rows.begin(), g_kick_interior_rows.end(), n_act)
                      - g_kick_interior_rows.begin());
    }
    if(n_int < 0 || n_int + n_exp != n_act || n_int > g_kick_dev_int_rows_cap) {
        transport_substep_note_wire_probe(stage, TsubWireProbe::RowMap);
        return -1;
    }
    return n_int;
}
#endif

#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
int transport_substep_kick_prepare_round(int n_act, int c_max, int is_last_round,
                                        const struct transport_substep_pair_geom *geom, int64_t geom_pairs)
{
    const auto stage = TsubWireStage::SplitOffer;
    const int n_exp = transport_substep_kick_export_count(n_act, is_last_round);
    if(!geom) {
        if(c_max >= 0) {transport_substep_note_wire_probe(stage, TsubWireProbe::Geometry);}
        return 0;
    }
    if(transport_substep_kick_overlap_interior_count(n_act, n_exp, c_max, is_last_round, true, stage) < 0) {return 0;}
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
    if(n_exp < n_act && n_exp > 0 && !ghost_refresh_stride_plan_kick_send(c_max, n_exp, g_kick_pipeline.fanout)) {
        transport_substep_note_wire_probe(stage, TsubWireProbe::Fanout);
        return 0;
    }
#endif
    if(!ghost_refresh_stride_plan_async_prepare_send(c_max, TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES,
                                                     &g_kick_pipeline.send_slots, &g_kick_pipeline.send_buf,
                                                     &g_kick_pipeline.send_count)) {
        transport_substep_note_wire_probe(stage, gizmo_controlled_stop_local_reason() ? TsubWireProbe::Stop : TsubWireProbe::Plan);
        return 0;
    }
    transport_substep_note_wire_probe(stage, TsubWireProbe::Fused);
    g_kick_pipeline.geom = geom;
    g_kick_pipeline.geom_pairs = geom_pairs;
    g_kick_pipeline.c_max = c_max;
    return 1;
}

#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
static void transport_substep_pack_unchanged_boundary(const Kokkos::DefaultExecutionSpace &exec,
    const int *slots, char *buf, int count, const GhostStrideKickSend &fanout,
    const transport_substep_cell_compact *cells, int cell_count)
{
    const int *offsets = fanout.wire_offsets;
    auto *wire = reinterpret_cast<transport_substep_direct_ghost_wire_rec *>(buf);
    Kokkos::parallel_for("tsub_pack_unchanged_boundary", Kokkos::RangePolicy<>(exec, fanout.first_unchanged, count),
        KOKKOS_LAMBDA(int pos) {
            const int k = offsets ? offsets[pos] : pos;
            const int slot = slots[k];
            auto &dst = wire[k];
            if(slot >= 0 && slot < cell_count) {
                transport_substep_encode_compact_wire(cells[slot], dst);
            } else {
                dst = {};
            }
        });
}
#else
static void transport_substep_pack_kicked_boundary(const Kokkos::DefaultExecutionSpace &exec,
    const int *slots, char *buf, int count, const struct transport_substep_kick_ghost_export *exports,
    int n_exp_now, const struct transport_substep_cell_compact *cells, int cell_count)
{
    if(count <= 0) {return;}
    const int lut_len = g_kick_wire_lookup_cap;
    const uint64_t *lut = n_exp_now > 0 ? g_kick_wire_lookup : nullptr;
    const uint64_t gen = (uint64_t)g_kick_wire_lookup_gen;
    auto *wire = reinterpret_cast<struct transport_substep_direct_ghost_wire_rec *>(buf);
    Kokkos::parallel_for("tsub_pack_kicked_boundary", Kokkos::RangePolicy<>(exec, 0, count),
        KOKKOS_LAMBDA(int k) {
            const int slot = slots[k];
            int q = -1;
            if(lut && slot >= 0 && slot < lut_len) {
                const uint64_t tag = lut[slot];
                if((tag >> 32) == gen) {q = (int)(uint32_t)tag;}
            }
            auto &dst = wire[k];
            if(q >= 0 && q < n_exp_now && exports[q].cell_idx == slot) {
                const auto &src = exports[q];
                for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                    dst.Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
                    dst.Rad_Flux_Pred[kf] = src.Rad_Flux_Pred[kf];
                }
                dst.Rad_Kappa_IR = src.Rad_Kappa_IR;
                dst.Radiation_Temperature = src.Radiation_Temperature;
            } else if(slot >= 0 && slot < cell_count) {
                transport_substep_encode_compact_wire(cells[slot], dst);
            } else {
                dst = {};
            }
        });
}
#endif
#endif

int transport_substep_kick_hbm_run(struct particle_data *P_host, struct gas_cell_data *CellP_host,
                                   int n_act, double sub_frac, struct transport_level_rows levels_now,
                                   int use_levels, int is_last_round, int overlap_c_max)
{
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    const auto pipeline = g_kick_pipeline;
    g_kick_pipeline = {};
    const bool split_flux = (pipeline.geom != nullptr);
    const auto abort_pipeline = [&]() {
        if(split_flux) {
            (void)ghost_refresh_stride_plan_begin_async(pipeline.c_max, TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES, 1);
        }
    };
#else
    constexpr bool split_flux = false;
#endif
    if(!g_kick_hbm_active) {
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
        if(split_flux) {
            abort_pipeline();
            gizmo_request_controlled_stop(7717, "transport kick cache lost after deferring flux",
                                          __FILE__, __LINE__, __FUNCTION__);
            return 1;
        }
#endif
        return 0;
    }
    if(n_act > g_kick_hbm_rows) {
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
        abort_pipeline();
#endif
        gizmo_request_controlled_stop(7717,
            "transport_substep_kick_hbm_run: n_act exceeds prepared HBM kick row count after deferred output",
            __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_flush_and_release(P_host, CellP_host);
        return 1;
    }
    int csr_rows = 0, out_rows = 0, cells_slots = 0, cells_active = 0, cells_packed = 0;
    int *dev_active = nullptr;
    void *dev_out_v = nullptr, *dev_cells_v = nullptr;
    hydro_substep_dev_cache_get_kick_views(&csr_rows, &dev_active, &dev_out_v, &out_rows,
                                           &dev_cells_v, &cells_slots, &cells_active, &cells_packed);
    if(!cells_active || !cells_packed || !dev_out_v || !dev_cells_v || n_act > out_rows) {
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
        abort_pipeline();
#endif
        gizmo_request_controlled_stop(7717,
            "transport_substep_kick_hbm_run: HBM cache views unavailable after deferred output",
            __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_flush_and_release(P_host, CellP_host);
        return 1;
    }

    const int n_exp_now = transport_substep_kick_export_count(n_act, is_last_round);
    const bool use_tiled_stiff = (g_kick_hbm_tiled_stiff != 0);
    const struct transport_substep_kick_static_tile *kstat = g_kick_dev_static;
    struct transport_substep_kick_dyn_tile *kdyn = g_kick_dev_dyn;
    struct transport_substep_kick_ir_cache_tile *kir_arr = g_kick_dev_ir_cache;
    auto *kout = static_cast<transport_substep_out *>(dev_out_v);
    struct transport_substep_cell_compact *kcells = (struct transport_substep_cell_compact *)dev_cells_v;
    struct transport_substep_kick_ghost_export *kexp_buf = (n_exp_now > 0) ? g_kick_dev_exp_buf : nullptr;
    const int k_update_cells = (!is_last_round) ? 1 : 0;
    const bool k_record_stiff = true;

    /* The first round has already evaluated all fluxes and finished wakeup
     * writeback. Later cached rounds can keep compact inputs immutable until
     * both flux slices finish, exporting the boundary kick's separate output. */
#if defined(TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE) && !defined(TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS) && (defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_CUDA))
    const auto stage = TsubWireStage::Kick;
    const int n_int_now = transport_substep_kick_overlap_interior_count(n_act, n_exp_now, overlap_c_max,
                                                                       is_last_round, split_flux, stage);
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    if(n_int_now >= 0 && split_flux && pipeline.c_max != overlap_c_max) {
        transport_substep_note_wire_probe(stage, TsubWireProbe::ClassMismatch);
    }
#endif
    if(n_int_now >= 0
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
       && (!split_flux || pipeline.c_max == overlap_c_max)
#endif
       ) {
        const int *d_send_slots = nullptr;
        char *d_send_buf = nullptr;
        int tot_send = 0;
        const size_t wire_rb = TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES;
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
        if(split_flux) {
            d_send_slots = pipeline.send_slots;
            d_send_buf = pipeline.send_buf;
            tot_send = pipeline.send_count;
        }
#endif
        const bool wire_prepared = split_flux || ghost_refresh_stride_plan_async_prepare_send(
            overlap_c_max, wire_rb, &d_send_slots, &d_send_buf, &tot_send);
        if(wire_prepared) {
            transport_substep_note_wire_probe(stage, split_flux ? TsubWireProbe::Fused : TsubWireProbe::Ordinary);
        } else {
            transport_substep_note_wire_probe(stage, gizmo_controlled_stop_local_reason()
                ? TsubWireProbe::Stop : TsubWireProbe::Plan);
        }
        if(wire_prepared) {
#if GIZMO_TSUB_KICK_DUAL_STREAM
            bool use_dual_stream = (split_flux && use_tiled_stiff && g_kick_dev_ring_split_valid != 0
                                    && g_kick_dual.ensure_ready());
            if(use_dual_stream && !g_kick_dual.join_default_to_hi()) {
                g_kick_dual.drain("tsub_kick_ov_join_fb");
                use_dual_stream = false;
            }
            Kokkos::DefaultExecutionSpace exec = use_dual_stream
                ? *g_kick_dual.exec_hi : Kokkos::DefaultExecutionSpace();
            if(!use_dual_stream) {transport_substep_kick_join_to_default_exec(exec);}
#else
            constexpr bool use_dual_stream = false;
            Kokkos::DefaultExecutionSpace exec;
#endif
            const int *halo_rows = n_int_now == 0 ? nullptr : g_kick_dev_exp_rows;
            const int *interior_rows = n_exp_now == 0 ? nullptr : g_kick_dev_int_rows;
            const bool defer_boundary_publish = split_flux && n_int_now > 0;
            int ov_err = 0;
            double halo_fence_s = 0.;
            const bool causal_on = tsub_causal_trace_enabled();
            const bool rank_zero = ThisTask == 0;
            const bool r0_sample = rank_zero && (g_tsub_kick_ov_calls & 31ULL) == 0;
            const bool causal_sample = causal_on && (g_tsub_causal_round_seq & 15ULL) == 0;
            const bool sample = r0_sample || causal_sample;
            const double halo_enq_t0 = causal_sample ? my_second() : 0.;
            double total_wait_s = 0.;
            double enq_s = 0.;
            bool events_ok = false;
            try {
                if(sample) {events_ok = g_tsub_kick_split.begin(exec);}
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                if(split_flux && n_exp_now > 0) {
                    hydro_substep_cached_launch_slice(exec, n_exp_now, halo_rows, levels_now,
                                                      pipeline.geom, pipeline.geom_pairs,
                                                      halo_rows ? transport_substep_kick_long_slice(true, n_act)
                                                                : TransportLongRowSlice{});
                }
#endif
                if(events_ok) {events_ok = g_tsub_kick_split.events[1].record(exec) == 0;}
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
                TsubKickWire kick_wire{};
                if(defer_boundary_publish && tot_send > 0) {
                    kick_wire = {reinterpret_cast<transport_substep_direct_ghost_wire_rec *>(d_send_buf),
                                 pipeline.fanout.row_end, pipeline.fanout.wire_offsets,
                                 d_send_slots, pipeline.fanout.first_unchanged, tot_send};
                }
#endif
                if(n_exp_now > 0) {
                    transport_substep_kick_launch_slice(
                        exec, g_tsub_kick_halo_kernel_lbl, n_exp_now, use_tiled_stiff ? nullptr : halo_rows,
                        kstat, kdyn, kir_arr, kout, kcells, kexp_buf, n_exp_now,
                        g_kick_dev_warn_flags,
                        cells_slots, levels_now, sub_frac, use_levels, k_update_cells && !defer_boundary_publish,
                        k_record_stiff, 0, -1, use_tiled_stiff
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
                        , kick_wire
#endif
                    );
                }
                if(events_ok) {events_ok = g_tsub_kick_split.events[2].record(exec) == 0;}
                if(tot_send > 0) {
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                    if(defer_boundary_publish) {
#ifdef TRANSPORT_SUBSTEP_FUSED_BOUNDARY_WIRE
                        if(n_exp_now == 0 && pipeline.fanout.first_unchanged < tot_send) {
                            transport_substep_pack_unchanged_boundary(exec, d_send_slots, d_send_buf, tot_send,
                                                                      pipeline.fanout, kcells, cells_slots);
                        }
#else
                        transport_substep_pack_kicked_boundary(exec, d_send_slots, d_send_buf, tot_send,
                                                               kexp_buf, n_exp_now, kcells, cells_slots);
#endif
                    } else
#endif
                    if(hydro_substep_dev_cache_pack_ghosts_device_enqueue(exec, d_send_slots, d_send_buf, tot_send, wire_rb) != 1) {
                        ov_err = 1;
                    }
                }
                if(events_ok) {events_ok = g_tsub_kick_split.events[3].record(exec) == 0;}
                if(!ov_err) {
                    g_kick_hbm_dirty = 1;
                    g_kick_last_n_act = n_act;
                    if(n_exp_now > 0) {
                        g_kick_exp_dl_pending = 1;
                        if(n_exp_now > g_kick_exp_dev_dirty_hi) {g_kick_exp_dev_dirty_hi = n_exp_now;}
                    }
                    if(tot_send > 0) {
                        (void)ghost_refresh_stride_plan_async_stage_send_enqueue_on_exec(exec, overlap_c_max, wire_rb);
                    }
                    transport_substep_kick_hbm_copy_warn_async(&exec);
                    const double halo_fence_t0 = my_second();
                    exec.fence(g_tsub_kick_halo_fence_lbl);
                    const double halo_fence_t1 = my_second();
#if GIZMO_TSUB_KICK_DUAL_STREAM
                    if(use_dual_stream) {g_kick_dual.hi_inflight = false;}
#endif
                    halo_fence_s = timediff(halo_fence_t0, halo_fence_t1);
                    if(causal_sample) {
                        enq_s = timediff(halo_enq_t0, halo_fence_t0);
                        total_wait_s = timediff(halo_enq_t0, halo_fence_t1);
                    }
                    g_tsub_kick_ov_halo_fence_s += halo_fence_s;
                    g_tsub_kick_ov_calls++;
                }
            } catch(...) {
                ov_err = 1;
            }
            g_kick_hbm_dirty = 1;
            g_kick_last_n_act = n_act;
            if(ov_err) {
                try { exec.fence(g_tsub_kick_err_recover_lbl); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "transport_substep_kick_hbm_run: overlap halo recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
#if GIZMO_TSUB_KICK_DUAL_STREAM
                if(use_dual_stream) {g_kick_dual.hi_inflight = false;}
#endif
            }
#if GIZMO_TSUB_KICK_DUAL_STREAM
            const bool i2_still_active = use_dual_stream && g_kick_dual.i2_inflight;
#else
            constexpr bool i2_still_active = false;
#endif
            if(!i2_still_active) {g_kick_host_dyn_h2d_inflight = 0;}
            const int flux_err = i2_still_active ? hydro_substep_dev_cache_check_deferred_error()
                                                 : hydro_substep_dev_cache_note_stream_fenced();
            const int dev_err = (!ov_err && flux_err == 0)
                ? gizmo_gpu_check_last_error("transport_substep_kick_halo_kernel", n_exp_now, -1) : flux_err;
            const int warn_ok = (!ov_err && dev_err == 0)
                ? transport_substep_kick_hbm_check_warn_fenced() : 0;
            if(ov_err || dev_err != 0 || !warn_ok) {
                g_tsub_kick_split.int_pending = false;
                if(ov_err && dev_err == 0 && gizmo_controlled_stop_local_reason() == NULL) {
                    gizmo_request_controlled_stop(7717,
                        "transport_substep_kick_hbm_run: overlapped halo kick/pack failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                (void)ghost_refresh_stride_plan_begin_async(overlap_c_max, wire_rb, /*local_aborted=*/1);
                transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
                return 1;
            }
            /* Receives are already posted and the wire buffer is now ready. */
            const double begin_async_t0 = my_second();
            extern int64_t transport_subcycle_prefix_pairs(int n_rows);
            const int64_t p_act_i64 = transport_subcycle_prefix_pairs(n_act);
            const unsigned long long pairs_act = (p_act_i64 > 0) ? (unsigned long long)p_act_i64 : 0ULL;
            transport_substep_kick_note_window_stats((unsigned long long)n_act,
                                                     (unsigned long long)n_exp_now,
                                                     (unsigned long long)(defer_boundary_publish ? n_int_now : 0),
                                                     0ULL, halo_fence_s, pairs_act);
            (void)ghost_refresh_stride_plan_begin_async(overlap_c_max, wire_rb, /*local_aborted=*/0);
            g_tsub_kick_ov_begin_async_s += timediff(begin_async_t0, my_second());
            if(causal_on) {g_tsub_kick_split.collect_interior_if_pending();}
            const double int_launch_t0 = my_second();
            bool int_ev_started = false;
            try {
                int n_i1_now = n_int_now;
                int n_i2_now = 0;
                if(use_tiled_stiff && g_kick_dev_ring_split_valid) {
                    const int bi = transport_substep_kick_find_bound_idx(n_act);
                    if(bi < 0 || g_kick_dev_bound_i1[bi] < 0 || g_kick_dev_bound_i1[bi] > n_int_now) {
                        throw std::runtime_error("missing stride bound for tiled-stiff ring split");
                    }
                    n_i1_now = g_kick_dev_bound_i1[bi];
                    n_i2_now = n_int_now - n_i1_now;
                }
#if GIZMO_TSUB_KICK_DUAL_STREAM
                if(use_dual_stream && g_kick_dual.i2_inflight) {
                    if(!TsubKickDualStreams::wait_ev(g_kick_dual.s_hi, g_kick_dual.ev_i2_kick_done)) {
                        g_kick_dual.drain("tsub_kick_wait_prev_i2_fb");
                    }
                }
#endif
                if(causal_sample && n_int_now > 0) {
                    int_ev_started = g_tsub_kick_split.begin_interior(exec);
                }
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
                if(defer_boundary_publish) {
                    hydro_substep_cached_launch_slice(exec, n_int_now, interior_rows, levels_now,
                                                      pipeline.geom, pipeline.geom_pairs,
                                                      transport_substep_kick_long_slice(false, n_act));
                    ghost_refresh_stride_plan_progress_async();
                }
#endif
                if(use_tiled_stiff) {
#if GIZMO_TSUB_KICK_DUAL_STREAM
                    bool i2_on_low = false;
                    if(use_dual_stream && n_i2_now > 0) {
                        if(TsubKickDualStreams::record_ev(g_kick_dual.ev_int_flux_done, g_kick_dual.s_hi)
                           && TsubKickDualStreams::wait_ev(g_kick_dual.s_int, g_kick_dual.ev_int_flux_done)) {
                            i2_on_low = true;
                        }
                    }
#else
                    constexpr bool i2_on_low = false;
#endif
                    if(n_i1_now > 0) {
                        transport_substep_kick_launch_slice(
                            exec, g_tsub_kick_int_kernel_lbl, n_i1_now, nullptr,
                            kstat, kdyn, kir_arr, kout, kcells, nullptr, 0,
                            g_kick_dev_warn_flags,
                            cells_slots, levels_now, sub_frac, use_levels, k_update_cells, k_record_stiff,
                            g_kick_dev_int_tile_base, -1, true);
                    }
                    if(n_i2_now > 0) {
#if GIZMO_TSUB_KICK_DUAL_STREAM
                        if(i2_on_low) {
                            transport_substep_kick_launch_slice(
                                *g_kick_dual.exec_int, g_tsub_kick_int_kernel_lbl, n_i2_now, nullptr,
                                kstat, kdyn, kir_arr, kout, kcells, nullptr, 0,
                                g_kick_dev_warn_flags,
                                cells_slots, levels_now, sub_frac, use_levels, k_update_cells, k_record_stiff,
                                g_kick_dev_i2_tile_base, -1, true);
                            if(!TsubKickDualStreams::record_ev(g_kick_dual.ev_i2_kick_done, g_kick_dual.s_int)) {
                                g_kick_dual.exec_int->fence("tsub_kick_i2_ev_fb");
                                g_kick_dual.i2_inflight = false;
                            } else {
                                g_kick_dual.i2_inflight = true;
                            }
                        } else
#endif
                        {
                            transport_substep_kick_launch_slice(
                                exec, g_tsub_kick_int_kernel_lbl, n_i2_now, nullptr,
                                kstat, kdyn, kir_arr, kout, kcells, nullptr, 0,
                                g_kick_dev_warn_flags,
                                cells_slots, levels_now, sub_frac, use_levels, k_update_cells, k_record_stiff,
                                g_kick_dev_i2_tile_base, -1, true);
#if GIZMO_TSUB_KICK_DUAL_STREAM
                            if(use_dual_stream) {g_kick_dual.i2_inflight = false;}
#endif
                        }
                    } else {
#if GIZMO_TSUB_KICK_DUAL_STREAM
                        if(use_dual_stream) {g_kick_dual.i2_inflight = false;}
#endif
                    }
                } else {
                    transport_substep_kick_launch_slice(
                        exec, g_tsub_kick_int_kernel_lbl, n_int_now, interior_rows,
                        kstat, kdyn, kir_arr, kout, kcells, nullptr, 0,
                        g_kick_dev_warn_flags,
                        cells_slots, levels_now, sub_frac, use_levels, k_update_cells, k_record_stiff,
                        0, -1, false);
                }
#if GIZMO_TSUB_KICK_DUAL_STREAM
                if(use_dual_stream) {g_kick_dual.hi_inflight = true;}
#endif
                if(defer_boundary_publish) {
                    hydro_substep_dev_cache_set_pending_boundary_publish(kexp_buf, n_exp_now, cells_slots);
                }
                if(int_ev_started && g_tsub_kick_split.int_events[1].record(exec) == 0) {
                    g_tsub_kick_split.int_pending = true;
                }
                ghost_refresh_stride_plan_progress_async();
            } catch(...) {
                g_tsub_kick_split.int_pending = false;
                try { exec.fence(g_tsub_kick_err_recover_lbl); }
                catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003,
                        "transport_substep_kick_hbm_run: overlap interior kick recovery fence failed",
                        __FILE__, __LINE__, __FUNCTION__);
                }
                transport_substep_kick_drain_dual_streams("tsub_kick_ov_int_recover");
                events_ok = false;
                gizmo_request_controlled_stop(7717,
                    "transport_substep_kick_hbm_run: overlapped interior kick launch failed",
                    __FILE__, __LINE__, __FUNCTION__);
                transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
            }
            g_tsub_kick_ov_int_launch_s += timediff(int_launch_t0, my_second());
            /* The halo fence has already completed all four events. Read them
             * after posting the sends and launching interior work. */
            if(events_ok) {g_tsub_kick_split.collect(split_flux, n_act, n_exp_now, n_int_now, tot_send, total_wait_s, enq_s, r0_sample, causal_sample);}
            if(rank_zero && g_tsub_kick_ov_calls % 500 == 0) {
                const auto &s = g_tsub_kick_split;
                printf("..tsub_kick_split (rank0, sampled=%llu) calls=%llu split_flux_samples=%llu "
                       "boundary_csr_flux_s=%.6f rt_kick_s=%.6f wire_pack_s=%.6f "
                       "degree_samples=%llu max_boundary_csr_pairs_per_row=%lld\n",
                       s.samples, g_tsub_kick_ov_calls, s.flux_samples,
                       s.boundary_flux_s, s.rt_kick_s, s.wire_pack_s,
                       s.degree_samples, (long long)s.max_boundary_pairs_per_row);
            }
            return 1;
        }
    }
#else
    (void)overlap_c_max; (void)split_flux;
#endif

#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
    if(split_flux && n_act <= 0) {
        abort_pipeline();
        gizmo_request_controlled_stop(7717, "transport kick row count changed after deferring flux",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }
#endif
    if(n_act > 0) {
        try {
            Kokkos::DefaultExecutionSpace exec;
            transport_substep_kick_join_to_default_exec(exec);
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
            if(split_flux) {
                /* Flux was deferred by the caller. Restore the unsplit
                 * evaluation before the fallback kick consumes its output. */
                hydro_substep_cached_launch_slice(exec, n_act, nullptr, levels_now,
                                                  pipeline.geom, pipeline.geom_pairs);
                abort_pipeline();
                gizmo_request_controlled_stop(7717, "transport overlap eligibility changed after deferring flux",
                                              __FILE__, __LINE__, __FUNCTION__);
            }
#endif
            if(use_tiled_stiff) {
                const int bi = transport_substep_kick_find_bound_idx(n_act);
                if(bi < 0 || g_kick_dev_bound_exp[bi] < 0 || g_kick_dev_bound_exp[bi] > n_act) {
                    gizmo_request_controlled_stop(7718,
                        "transport_substep_kick_hbm_run: missing stride bound for tiled-stiff compact kick",
                        __FILE__, __LINE__, __FUNCTION__);
                    transport_substep_kick_hbm_flush_and_release(P_host, CellP_host);
                    return 1;
                }
                const int n_exp_b = g_kick_dev_bound_exp[bi];
                const int n_int_b = n_act - n_exp_b;
                const int n_i1_b  = g_kick_dev_ring_split_valid ? g_kick_dev_bound_i1[bi] : n_int_b;
                const int n_i2_b  = n_int_b - n_i1_b;
                if(n_i1_b < 0 || n_i2_b < 0 || (n_exp_b + n_i1_b + n_i2_b != n_act)) {
                    gizmo_request_controlled_stop(7718,
                        "transport_substep_kick_hbm_run: inconsistent 3-region counts for tiled-stiff compact kick",
                        __FILE__, __LINE__, __FUNCTION__);
                    transport_substep_kick_hbm_flush_and_release(P_host, CellP_host);
                    return 1;
                }
                struct KickReg { int base; int count; bool has_exp; };
                const KickReg regs[3] = {
                    {0, n_exp_b, true},
                    {g_kick_dev_int_tile_base, n_i1_b, false},
                    {g_kick_dev_i2_tile_base,  n_i2_b, false}
                };
                for(int r = 0; r < 3; ++r) {
                    if(regs[r].count <= 0) {continue;}
                    transport_substep_kick_launch_slice(
                        exec, g_tsub_kick_compact_kernel_lbl, regs[r].count, nullptr,
                        kstat, kdyn, kir_arr, kout, kcells,
                        regs[r].has_exp ? kexp_buf : nullptr, regs[r].has_exp ? n_exp_now : 0,
                        g_kick_dev_warn_flags,
                        cells_slots, levels_now, sub_frac, use_levels, k_update_cells, k_record_stiff,
                        regs[r].base, -1, true);
                }
            } else {
                transport_substep_kick_launch_slice(
                    exec, g_tsub_kick_compact_kernel_lbl, n_act, nullptr,
                    kstat, kdyn, kir_arr, kout, kcells, kexp_buf, n_exp_now,
                    g_kick_dev_warn_flags,
                    cells_slots, levels_now, sub_frac, use_levels, k_update_cells, k_record_stiff,
                    0, -1, false);
            }
        } catch(...) {
#ifdef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
            abort_pipeline();
#endif
            try {
                Kokkos::fence(g_tsub_kick_err_recover_lbl);
            } catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003,
                    "transport_substep_kick_hbm_run: compact kick launch recovery fence failed",
                    __FILE__, __LINE__, __FUNCTION__);
            }
            gizmo_request_controlled_stop(7717,
                "transport_substep_kick_hbm_run: compact kick kernel launch failed",
                __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(1);
            return 1;
        }
        g_kick_hbm_dirty = 1;
    }

    if(is_last_round) {
        transport_substep_kick_hbm_flush_and_release_impl(P_host, CellP_host, /*publish_stiff_hint=*/true);
        return 1;
    }

    /* Between sub-steps: when this rank has boundary exports (n_exp_now > 0), download them and
     * the 8-byte fatal warning counter on the same stream/fence so any non-finite cell triggers an
     * immediate controlled stop before publishing partial state to peers. When n_exp_now == 0,
     * avoid adding a blocking GPU fence per sub-step: the kick kernel short-circuits on
     * kwarn[0] > 0 (preventing any subsequent sub-step from mutating kdyn or kcells after a fatal
     * cell), nothing is published to host or peers, and either the next export round or the final
     * transport_substep_kick_hbm_flush_and_release() reads warn_h[0] and triggers controlled stop
     * 7718 before copying anything back to CellP_host/P_host. */
    if(n_act > 0 && n_exp_now > 0) {
        g_kick_last_n_act = n_act;
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
        if(ghost_refresh_stride_plan_gpu_direct_ready() && hydro_substep_dev_cache_can_pack_ghosts_device()) {
            /* GPU-direct ghost exchange will read updated kcells[i] directly in HBM and check
             * warn_flags behind its single pre-MPI fence. Keep kexp_buf high-water mark so any
             * unexpected host-pack fallback materializes every deferred export slot safely. */
            g_kick_exp_dl_pending = 1;
            if(n_exp_now > g_kick_exp_dev_dirty_hi) {g_kick_exp_dev_dirty_hi = n_exp_now;}
            return 1;
        }
#endif
        int dl_count = n_exp_now;
        if(g_kick_exp_dev_dirty_hi > dl_count) {dl_count = g_kick_exp_dev_dirty_hi;}
        g_kick_exp_dl_pending = 0;
        g_kick_exp_dev_dirty_hi = 0;
        if(!transport_substep_kick_ensure_host_exp(dl_count)) {
            gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_run: host export staging allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(/*already_fenced=*/0);
            return 1;
        }
        int warn_h[2] = {0, 0};
        int dl_err = 0;
        if(g_kick_host_exp_pinned) {
            if(!g_kick_host_warn_pin) {
                g_kick_host_warn_pin = (int *) gizmo_gpu_alloc_pinned_host(2 * sizeof(int), "tsub_kick_warn_pin");
            }
            Kokkos::DefaultExecutionSpace exec;
            try {
                Kokkos::View<struct transport_substep_kick_ghost_export *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(g_kick_host_exp_buf, (size_t)dl_count);
                Kokkos::View<const struct transport_substep_kick_ghost_export *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(g_kick_dev_exp_buf, (size_t)dl_count);
                Kokkos::deep_copy(exec, h_v, d_v);
                if(g_kick_dev_warn_flags) {
                    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dw_v(g_kick_dev_warn_flags, 2);
                    if(g_kick_host_warn_pin) {
                        Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(g_kick_host_warn_pin, 2);
                        Kokkos::deep_copy(exec, hw_v, dw_v);
                    } else {
                        Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(warn_h, 2);
                        Kokkos::deep_copy(exec, hw_v, dw_v);
                    }
                }
                exec.fence("transport_substep_kick_exp_dl");
                if(g_kick_dev_warn_flags && g_kick_host_warn_pin) {
                    warn_h[0] = g_kick_host_warn_pin[0];
                    warn_h[1] = g_kick_host_warn_pin[1];
                }
            } catch(const std::exception &) {
                dl_err = 1;
                try { exec.fence(g_tsub_kick_err_recover_lbl); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_run: export D2H recovery fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_run: export D2H recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            }
        } else {
            try {
                gizmo_gpu_copy_to_host(g_kick_host_exp_buf, g_kick_dev_exp_buf,
                                       (size_t)dl_count * sizeof(struct transport_substep_kick_ghost_export));
                if(g_kick_dev_warn_flags) {
                    gizmo_gpu_copy_to_host(warn_h, g_kick_dev_warn_flags, 2 * sizeof(int));
                }
            } catch(const std::exception &) {
                dl_err = 1;
                try { Kokkos::fence(g_tsub_kick_err_recover_lbl); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "transport_substep_kick_hbm_run: fallback D2H recovery fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                } catch(...) {
                    gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_run: fallback D2H recovery fence failed",
                                                   __FILE__, __LINE__, __FUNCTION__);
                }
            }
        }
        g_kick_host_dyn_h2d_inflight = 0;
        const int hydro_def_err = hydro_substep_dev_cache_note_stream_fenced();
        if(dl_err) {
            gizmo_request_controlled_stop(90009001, "transport_substep_kick_hbm_run: boundary export D2H failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
            return 1;
        }
        if(hydro_def_err != 0 || gizmo_gpu_check_last_error("transport_substep_kick_compact_kernel", n_act, -1) != 0) {
            transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
            return 1;
        }
        if(warn_h[0] > 0) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "transport_substep_kick_hbm: Task=%d encountered %d non-finite post-kick Rad_E_gamma cell-substep events; stopping before boundary export",
                     ThisTask, warn_h[0]);
            PRINT_WARNING("%s\n", msg);
            gizmo_request_controlled_stop(7718, msg, __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
            return 1;
        }
        if(dl_count > g_kick_host_exp_high_n) {g_kick_host_exp_high_n = dl_count;}
#ifndef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, n_exp_now))
#endif
        for(int q = 0; q < n_exp_now; q++) {
            const struct transport_substep_kick_ghost_export &src = g_kick_host_exp_buf[q];
            const int i = src.cell_idx;
            if(i < 0) {continue;}
            for(int kf = 0; kf < N_RT_FREQ_BINS; kf++) {
                CellP_host[i].Rad_E_gamma_Pred[kf] = src.Rad_E_gamma_Pred[kf];
                CellP_host[i].Rad_Flux_Pred[kf]    = src.Rad_Flux_Pred[kf];
            }
            CellP_host[i].Rad_Kappa[RT_FREQ_BIN_INFRARED] = src.Rad_Kappa_IR;
            CellP_host[i].Radiation_Temperature           = src.Radiation_Temperature;
            CellP_host[i].Dust_Temperature                = src.Dust_Temperature;
        }
#endif
    }
    return 1;
}

int transport_substep_kick_hbm_try_pack_ghost(int index, char *dst, size_t rb)
{
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    if(!g_kick_hbm_active) {return 0;}
    if(rb != TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE_BYTES) {
        gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_try_pack_ghost: wire record size mismatch",
                                      __FILE__, __LINE__, __FUNCTION__);
        memset(dst, 0, rb);
        return 1;
    }
    if(!g_kick_host_exp_buf || index < 0) {
        return 0;
    }
    int q = -1;
    if(g_kick_exp_use_sorted) {
        auto it = std::lower_bound(g_kick_exp_sorted.begin(), g_kick_exp_sorted.end(), index,
                                   [](const std::pair<int, int> &kv, int key) { return kv.first < key; });
        if(it != g_kick_exp_sorted.end() && it->first == index) {q = it->second;}
    } else if(g_kick_exp_ht_mask != 0 && !g_kick_exp_ht_key.empty()) {
        const uint32_t mask = g_kick_exp_ht_mask;
        uint32_t h = gizmo_hash_slot_u32(index) & mask;
        for(int p = 0; p < KICK_HT_MAX_PROBE && g_kick_exp_ht_key[h] != -1; p++) {
            if(g_kick_exp_ht_key[h] == index) {q = g_kick_exp_ht_val[h]; break;}
            h = (h + 1u) & mask;
        }
    }
    if(q < 0 || q >= g_kick_host_exp_high_n || g_kick_host_exp_buf[q].cell_idx != index) {
        return 0;
    }
    const struct transport_substep_kick_ghost_export &src = g_kick_host_exp_buf[q];
    transport_substep_direct_ghost_pack_wire(dst, src.Rad_E_gamma_Pred, src.Rad_Kappa_IR,
                                             src.Radiation_Temperature, src.Rad_Flux_Pred);
    return 1;
#else
    (void)index; (void)dst; (void)rb;
    return 0;
#endif
}

void transport_substep_kick_hbm_copy_warn_async(const Kokkos::DefaultExecutionSpace *stream)
{
    g_kick_warn_async_pending = 0;
    if(!g_kick_hbm_active || (!g_kick_exp_dl_pending && !g_kick_hbm_dirty) || !g_kick_dev_warn_flags) {return;}
    if(!g_kick_host_warn_pin) {
        g_kick_host_warn_pin = (int *) gizmo_gpu_alloc_pinned_host(2 * sizeof(int), "tsub_kick_warn_pin");
    }
    if(!g_kick_host_warn_pin) {
        g_kick_warn_async_pending = 2; /* check_warn_fenced will read via gizmo_gpu_copy_to_host */
        return;
    }
    Kokkos::DefaultExecutionSpace exec = stream ? *stream : Kokkos::DefaultExecutionSpace();
    if(!stream) {transport_substep_kick_join_to_default_exec(exec);}
    Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dw_v(g_kick_dev_warn_flags, 2);
    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(g_kick_host_warn_pin, 2);
    Kokkos::deep_copy(exec, hw_v, dw_v);
    g_kick_warn_async_pending = 1;
}

/* Check kick kernel status and accumulated warn flags after a stream fence.
 * Returns 1 on clean kick / no error, 0 on device or D2H error (controlled
 * stop already requested). Note: device warn flags accumulate across sub-steps
 * (cleared only at prepare) and are always checked at flush, so a rank with
 * tot_send == 0 on one ghost class still reports warnings deterministically. */
int transport_substep_kick_hbm_check_warn_fenced(void)
{
    if(!g_kick_hbm_active) {g_kick_warn_async_pending = 0; return 1;}
    const int mode = g_kick_warn_async_pending;
    g_kick_warn_async_pending = 0;
    g_kick_host_dyn_h2d_inflight = 0;
    if(mode == 0) {return 1;}
    int warn_h[2] = {0, 0};
    if(mode == 1 && g_kick_host_warn_pin) {
        warn_h[0] = g_kick_host_warn_pin[0];
        warn_h[1] = g_kick_host_warn_pin[1];
    } else if(mode == 2 && g_kick_dev_warn_flags) {
        try {
            gizmo_gpu_copy_to_host(warn_h, g_kick_dev_warn_flags, 2 * sizeof(int));
        } catch(...) {
            gizmo_request_controlled_stop(90009001, "transport_substep_kick_hbm_check_warn_fenced: warn-flag D2H failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
            return 0;
        }
    }
    if(gizmo_gpu_check_last_error("transport_substep_kick_compact_kernel", g_kick_last_n_act, -1) != 0) {
        transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
        return 0;
    }
    if(warn_h[0] > 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "transport_substep_kick_hbm: Task=%d encountered %d non-finite post-kick Rad_E_gamma cell-substep events; stopping before boundary export",
                 ThisTask, warn_h[0]);
        PRINT_WARNING("%s\n", msg);
        gizmo_request_controlled_stop(7718, msg, __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
        return 0;
    }
    return 1;
}

void transport_substep_kick_hbm_ensure_host_export(void)
{
    transport_substep_async_drain("tsub_hbm_ensure_host_export");
#ifdef TRANSPORT_SUBSTEP_DIRECT_GHOST_WIRE
    if(!g_kick_hbm_active) {return;}
    /* Materialize deferred host export lookup table BEFORE any host-pack path runs;
     * if OOM prevents building it, request controlled stop so stale host CellP is never packed. */
    if(g_kick_exp_lookup_deferred && g_kick_hbm_exp_n > 0) {
        if(g_kick_dev_partitioned
           && !transport_substep_kick_materialize_host_maps(/*need_cell_idx=*/true, /*need_export_rows=*/true)) {
            gizmo_request_controlled_stop(7718,
                "transport_substep_kick_hbm_ensure_host_export: failed to materialize host maps",
                __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(/*already_fenced=*/0);
            return;
        }
        if(!transport_substep_kick_build_exp_lookup(g_kick_cell_idx.data(), (int)g_kick_cell_idx.size(), /*skip_budget_gate=*/true)) {
            gizmo_request_controlled_stop(7718,
                "transport_substep_kick_hbm_ensure_host_export: deferred host export lookup build failed",
                __FILE__, __LINE__, __FUNCTION__);
            transport_substep_kick_hbm_device_release(/*already_fenced=*/0);
            return;
        }
    }
    if(!g_kick_exp_dl_pending || g_kick_exp_dev_dirty_hi <= 0) {return;}
    const int dl_count = g_kick_exp_dev_dirty_hi;
    g_kick_exp_dl_pending = 0;
    g_kick_exp_dev_dirty_hi = 0;
    g_kick_warn_async_pending = 0;
    if(!g_kick_dev_exp_buf || dl_count > g_kick_dev_exp_cap
       || !transport_substep_kick_ensure_host_exp(dl_count)) {
        gizmo_request_controlled_stop(7718, "transport_substep_kick_hbm_ensure_host_export: export staging buffer unavailable",
                                      __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_device_release(/*already_fenced=*/0);
        return;
    }
    int warn_h[2] = {0, 0};
    int dl_err = 0;
    if(g_kick_host_exp_pinned) {
        if(!g_kick_host_warn_pin) {
            g_kick_host_warn_pin = (int *) gizmo_gpu_alloc_pinned_host(2 * sizeof(int), "tsub_kick_warn_pin");
        }
        Kokkos::DefaultExecutionSpace exec;
        try {
            Kokkos::View<struct transport_substep_kick_ghost_export *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v(g_kick_host_exp_buf, (size_t)dl_count);
            Kokkos::View<const struct transport_substep_kick_ghost_export *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v(g_kick_dev_exp_buf, (size_t)dl_count);
            Kokkos::deep_copy(exec, h_v, d_v);
            if(g_kick_dev_warn_flags) {
                Kokkos::View<const int *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> dw_v(g_kick_dev_warn_flags, 2);
                if(g_kick_host_warn_pin) {
                    Kokkos::View<int *, GIZMO_KOKKOS_PINNED_HOST_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(g_kick_host_warn_pin, 2);
                    Kokkos::deep_copy(exec, hw_v, dw_v);
                } else {
                    Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hw_v(warn_h, 2);
                    Kokkos::deep_copy(exec, hw_v, dw_v);
                }
            }
            exec.fence("transport_substep_kick_exp_ensure_dl");
            if(g_kick_dev_warn_flags && g_kick_host_warn_pin) {
                warn_h[0] = g_kick_host_warn_pin[0];
                warn_h[1] = g_kick_host_warn_pin[1];
            }
        } catch(const std::exception &) {
            dl_err = 1;
            try { exec.fence(g_tsub_kick_err_recover_lbl); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_ensure_host_export: recovery fence failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
        }
    } else {
        try {
            gizmo_gpu_copy_to_host(g_kick_host_exp_buf, g_kick_dev_exp_buf,
                                   (size_t)dl_count * sizeof(struct transport_substep_kick_ghost_export));
            if(g_kick_dev_warn_flags) {
                gizmo_gpu_copy_to_host(warn_h, g_kick_dev_warn_flags, 2 * sizeof(int));
            }
        } catch(const std::exception &) {
            dl_err = 1;
            try { Kokkos::fence(g_tsub_kick_err_recover_lbl); }
            catch(...) {
                gizmo_fatal_hard_exit_reviewed(90009003, "transport_substep_kick_hbm_ensure_host_export: fallback recovery fence failed",
                                               __FILE__, __LINE__, __FUNCTION__);
            }
        }
    }
    g_kick_host_dyn_h2d_inflight = 0;
    const int hydro_def_err = hydro_substep_dev_cache_note_stream_fenced();
    if(dl_err) {
        gizmo_request_controlled_stop(90009001, "transport_substep_kick_hbm_ensure_host_export: boundary export D2H failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
        return;
    }
    if(hydro_def_err != 0 || gizmo_gpu_check_last_error("transport_substep_kick_compact_kernel", g_kick_last_n_act, -1) != 0) {
        transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
        return;
    }
    if(warn_h[0] > 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "transport_substep_kick_hbm: Task=%d encountered %d non-finite post-kick Rad_E_gamma cell-substep events; stopping before boundary export",
                 ThisTask, warn_h[0]);
        PRINT_WARNING("%s\n", msg);
        gizmo_request_controlled_stop(7718, msg, __FILE__, __LINE__, __FUNCTION__);
        transport_substep_kick_hbm_device_release(/*already_fenced=*/1);
        return;
    }
    if(dl_count > g_kick_host_exp_high_n) {g_kick_host_exp_high_n = dl_count;}
#endif
}
#else
extern "C" int transport_substep_kick_pool_trim_if_idle(void) {return 0;}
void transport_substep_kick_hbm_release_all(void) {}
int  transport_substep_kick_hbm_is_active(void) {return 0;}
int  transport_substep_kick_hbm_flush_and_release(struct particle_data *P_host, struct gas_cell_data *CellP_host) {(void)P_host; (void)CellP_host; return 1;}
int  transport_substep_kick_hbm_prepare(struct particle_data *P_host, struct gas_cell_data *CellP_host, const int *active_indices, int n_rows_all, unsigned, const struct transport_level_rows *) {(void)P_host; (void)CellP_host; (void)active_indices; (void)n_rows_all; return 0;}
int  transport_substep_kick_hbm_run(struct particle_data *P_host, struct gas_cell_data *CellP_host, int n_act, double sub_frac, struct transport_level_rows levels_now, int use_levels, int is_last_round, int overlap_c_max) {(void)P_host; (void)CellP_host; (void)n_act; (void)sub_frac; (void)levels_now; (void)use_levels; (void)is_last_round; (void)overlap_c_max; return 0;}
int  transport_substep_kick_hbm_try_pack_ghost(int index, char *dst, size_t rb) {(void)index; (void)dst; (void)rb; return 0;}
void transport_substep_kick_hbm_copy_warn_async(const Kokkos::DefaultExecutionSpace *) {}
int  transport_substep_kick_hbm_check_warn_fenced(void) {return 1;}
void transport_substep_kick_hbm_ensure_host_export(void)
{
    transport_substep_async_drain("tsub_hbm_ensure_host_export");
}
void transport_substep_kick_init_causal_trace(void) {}
void transport_substep_kick_note_causal_round(void) {}
void transport_substep_kick_report_causal_window(unsigned long long topo_calls) {(void)topo_calls;}
void transport_substep_kick_join_to_default_exec(const Kokkos::DefaultExecutionSpace &def_exec) {(void)def_exec;}
void transport_substep_kick_drain_dual_streams(const char *who) {(void)who;}
int  transport_substep_kick_dual_stream_finish_async(const struct ghost_compact_record *rec) {(void)rec; return 0;}
#endif /* TRANSPORT_SUBSTEP_KICK_COMPACT_HBM */
#ifndef TRANSPORT_SUBSTEP_BOUNDARY_PIPELINE
int transport_substep_kick_prepare_round(int, int, int, const struct transport_substep_pair_geom *, int64_t)
{
    return 0;
}
#endif
#else
extern "C" int transport_substep_kick_pool_trim_if_idle(void) {return 0;}
void transport_substep_kick_join_to_default_exec(const Kokkos::DefaultExecutionSpace &def_exec) {(void)def_exec;}
void transport_substep_kick_drain_dual_streams(const char *who) {(void)who;}
int  transport_substep_kick_dual_stream_finish_async(const struct ghost_compact_record *rec) {(void)rec; return 0;}
#endif /* TRANSPORT_SUBCYCLE */
