/*! \file sink.h
 *  \brief routine declarations for gas accretion onto sink particles, and sink particle mergers
 */
/*
* This file is largely written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
* see notes in sink.c for details on code history.
*/

#ifdef SINK_PARTICLES // top-level flag [needs to be here to prevent compiler breaking when this is not active] //


#define SINK_MINPOTVALUE_INIT 1.0e30
extern int N_active_loc_Sink;    /*!< number of active sink particles on the LOCAL processor */

extern struct sink_temp_particle_data       // sinkdata_topass
{
    MyIDType index;
    MyFloat Sink_SurroudingGasInternalEnergy;
    MyFloat Mgas_in_Kernel;
#if defined(SINK_WIND_SPAWN) && !defined(SINGLE_STAR_SINK_DYNAMICS)
    MyDouble Mgas_available_for_inflow;
    MyDouble Density_available_for_inflow;
#endif
    MyFloat Mstar_in_Kernel;
    MyFloat Malt_in_Kernel;
    Vec3<MyFloat> Jgas_in_Kernel;
    Vec3<MyFloat> Jstar_in_Kernel;
    Vec3<MyFloat> Jalt_in_Kernel; // mass/angular momentum for GAS/STAR/TOTAL components computed always now
    MyDouble accreted_Mass;
    MyDouble accreted_Sink_Mass;
    MyDouble accreted_Sink_Mass_reservoir;
#if defined(SINK_WIND_SPAWN) && !defined(SINGLE_STAR_SINK_DYNAMICS)
    MyDouble accreted_unfunded_wind_mass;
#endif
#if defined(SINK_SWALLOWGAS) && !defined(SINK_GRAVCAPTURE_GAS)
    MyDouble Sink_AccretionDeficit;
#endif
#ifdef GRAIN_FLUID
    MyFloat accreted_dust_Mass;
#endif    
#ifdef RT_REINJECT_ACCRETED_PHOTONS
    MyFloat accreted_photon_energy;
#endif
#ifdef SINK_ALPHADISK_ACCRETION
    MyFloat mdot_reservoir;             /*!< gives mdot of mass going into alpha disk */
#endif
#if defined(SINK_OUTPUT_MOREINFO)
    MyFloat Sfr_in_Kernel;
#endif
#if defined(SINK_GRAVACCRETION) && (SINK_GRAVACCRETION == 0)
    MyFloat MgasBulge_in_Kernel;
    MyFloat MstarBulge_in_Kernel;
#endif
#ifdef SINK_CALC_LOCAL_ANGLEWEIGHTS
    MyFloat Sink_angle_weighted_kernel_sum;
#endif
#ifdef SINK_REPOSITION_ON_POTMIN
    MyFloat DF_rms_vel; Vec3<MyFloat> DF_mean_vel; MyFloat DF_mmax_particles;
#endif
#if (SINK_GRAVACCRETION >= 5) || defined(SINGLE_STAR_SINK_DYNAMICS) || defined(SINGLE_STAR_TIMESTEPPING)
    Vec3<MyFloat> Sink_SurroundingGasVel;
#endif
#ifdef JET_DIRECTION_FROM_KERNEL_AND_SINK
    Vec3<MyFloat> Sink_SurroundingGasCOM;
#endif
#if (SINK_GRAVACCRETION == 8)
    MyFloat hubber_mdot_vr_estimator, hubber_mdot_disk_estimator, hubber_mdot_bondi_limiter;
#endif
#if defined(SINK_FOLLOW_ACCRETED_MOMENTUM)
    Vec3<MyDouble> accreted_momentum;        /*!< accreted linear momentum */
#endif
#if defined(SINK_RETURN_BFLUX)
    Vec3<MyDouble> accreted_B;
#endif    
#if defined(SINK_FOLLOW_ACCRETED_COM)
    Vec3<MyDouble> accreted_centerofmass;    /*!< accreted center-of-mass */
#endif    
#if defined(SINK_FOLLOW_ACCRETED_ANGMOM)
    Vec3<MyDouble> accreted_J;               /*!< accreted angular momentum */
#endif
#if defined(SINK_GRAVCAPTURE_GAS)
    MyFloat mass_to_swallow_edd;        /*!< gives the mass we want to swallow that contributes to eddington */
#endif
#if defined(SINK_RETURN_ANGMOM_TO_GAS)
    Vec3<MyFloat> angmom_prepass_sum_for_passback; /*!< Normalization term for angular momentum feedback kicks, see denominator of Eq 22 of Hubber 2013 */
    MyFloat angmom_norm_topass_in_swallowloop;  /*!< corresponding scalar normalization calculated from the vector above */
#endif
#if defined(SINK_RETURN_BFLUX)
    MyFloat kernel_norm_topass_in_swallowloop;
#endif    
}
*SinkTempInfo;


/* sink_utils.c */
void sink_start(void);
int sink_tempinfo_index(int i, const char *caller);   /* checked against the current sink cohort */
void sink_invalidate_summary_cache(void);
void sink_write_summary_log(bool quiet_no_active_sinks = false);
void sink_end(bool quiet_no_active_sinks = false);
void sink_properties_loop(void);
double sink_eddington_mdot(double sink_mass);
double sink_lum_bol(double mdot, double mass, long pindex);
double evaluate_sink_radiative_efficiency(double mdot, double mass, long pindex);
double evaluate_sink_cosmicray_efficiency(double mdot, double mass, long pindex);
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
double evaluate_sink_jet_efficiency(double mdot, double mass);
#endif

/* sinks.c */
void sink_final_operations(void);
int sink_isactive(int i);
enum class SinkStage { Environment, EnvironmentSecond, Feed, Swallow };
inline
bool sink_stage_source_active(SinkStage stage, const particle_data &p)
{
    if(p.Type != 5 || p.KernelRadius <= 0 || p.Mass <= 0) {return false;}
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(!p.do_gas_search_this_timestep) {return false;}
#endif
    if(stage == SinkStage::Feed) {return p.TimeBin >= 0;}
    if(stage == SinkStage::Swallow) {return p.SwallowID == 0;}
    return true;
}

bool sink_build_active_list(SinkStage stage, int **list_out,
                            int *num_local_active_out, const char *malloc_label);

/* sink_environment.c */
void sink_environment_loop(void);
#ifdef SINK_GRAVACCRETION
void sink_environment_second_loop(void);
#endif

/* sink_swallow_and_kick.c */
void sink_swallow_and_kick_loop(void);
double target_mass_for_wind_spawning(int i);
#ifdef SINK_WIND_SPAWN
double* active_unspawned_mass_ptr(int i);
double sink_spawnable_wind_mass(int i);
double sink_wind_spawn_threshold(int i, double spendable_mass);
void sink_spawn_ready_reset(void);
void sink_spawn_ready_record(int pindex);
bool sink_spawn_ready_take(const int **ids_out, int *count_out);
#ifndef SINGLE_STAR_SINK_DYNAMICS
GIZMO_GPU_FUNCTION static inline int sink_bh_wind_packet_size_core()
{
    const int configured = DMAX(2, (int)SINK_WIND_SPAWN);
    return configured + configured % 2;
}
GIZMO_GPU_FUNCTION static inline double sink_bh_wind_mdot_core(const struct particle_data& sink, double sink_accreted_fraction)
{
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
    (void)sink_accreted_fraction;
    return DMAX(sink.Sink_Mdot_ROI - sink.Sink_Mdot, 0.);
#else
    return (1. - sink_accreted_fraction) / sink_accreted_fraction * sink.Sink_Mdot;
#endif
}
GIZMO_GPU_FUNCTION static inline double target_mass_for_wind_spawning_bh_core(const struct particle_data& sink,
                                                                               double sink_outflow_particlemass)
{
#ifdef SINK_SCALE_SPAWNINGMASS_WITH_INITIALMASS
    return sink_outflow_particlemass * sink.Sink_Formation_Mass;
#else
    (void)sink;
    return sink_outflow_particlemass;
#endif
}
int sink_bh_wind_packet_size();
double sink_bh_wind_mdot(const struct particle_data& sink);
#endif

struct SinkWindTemplate {
    double r2 = MAX_REAL_NUMBER;
    int index = -1;
    bool is_wind = false;

    GIZMO_GPU_FUNCTION bool better_than(const SinkWindTemplate& other) const
    {
        if(index < 0) {return false;}
        if(other.index < 0) {return true;}
        if(is_wind != other.is_wind) {return !is_wind;}
        return r2 < other.r2 || (r2 == other.r2 && index < other.index);
    }
};
#endif

/* sink_feed.c / sink_feed_loop.cc */
void sink_feed_loop(void);
void sink_feed_reset_swallow_tracker(void);
bool sink_feed_swallow_tracker_type5_or_overflow(void);
int  sink_feed_clear_tracked_swallow_ids(void);
void sink_feed_release_swallow_tracker(void);
void sink_swk_release_ctx_pool(void);
void sink_env2_release_ctx_pool(void);

void set_sink_mdot(int i, int n, double dt);
void set_sink_new_mass(int i, int n, double dt);
void set_sink_drag(int i, int n, double dt);
void set_sink_long_range_rp(int i, int n);



#endif // top-level flag
