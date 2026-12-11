#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#ifdef ML_SMOOTH_ORBIT
#include "../ml/smooth_orbit.h"
#endif
#ifdef ML_LOCAL_ISLANDS
#include "../ml/local_islands.h"
#endif
#ifdef ML_DEEP_ORBIT
#include "../ml/deep_orbit.h"
#endif
#ifdef ML_FEWBODY_MULTIPLES
#include "../ml/fewbody_multiples.h"
#endif
#include "timestep_functions.h" /* apply_special_boundary_conditions_P */
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
#include "../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#include "../hydro/cr_shock_finder.h"
#endif
#ifdef GENERAL_RELATIVITY
#include "../gr/gr_kick_functions.h" /* gr_kick_impl */
#endif
#include "../system/gpu_particles_arena.h"
#include "../mesh/gpu_neighbor_list.h" /* gpu_sidx_notify_owned_changed */
#include <vector>
#ifdef CBE_INTEGRATOR
#include "../sidm/sidm_gpu_decls.h"
#endif
#if defined(CBE_INTEGRATOR_ON_GAS_MESH) || defined(CBE_INTEGRATOR_RAD_OWN_MESH)
#include "../sidm/cbe_integrator_functions.h"
#endif
#ifdef CBE_INTEGRATOR_RADIATION
#include "../radiation/rt_functions.h"
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
#include "../hydro/nonideal_mhd_functions.h"
#endif

/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * substantially by Phil Hopkins (phopkins@caltech.edu) for GIZMO 
 * (added energy/entropy switch, terms for explicit mass conservation in mass fluxes, 
 *  and updates to additional fluid variables, options for different hydro solvers,
 *  libraries and architectures for different grid/cell structures, rewritten
 *  to allow boundary conditions other than periodic and open, etc.)
 */

void apply_long_range_kick(integertime tstart, integertime tend);

void do_first_halfstep_kick(void)
{
    int i; integertime ti_step, tstart=0, tend=0;
    
#ifdef TURB_DRIVING
    do_turb_driving_step_first_half();
#endif
    
#ifdef PMGRID
    if(All.PM_Ti_begstep == All.Ti_Current)	/* need to do long-range kick */
    {
        ti_step = All.PM_Ti_endstep - All.PM_Ti_begstep;
        tstart = All.PM_Ti_begstep;
        tend = tstart + ti_step / 2;
        apply_long_range_kick(tstart, tend);
    }
#endif
#ifdef _OPENMP
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    const int kick_chunk = gizmo_omp_particle_chunk((long long) NumPart);
#else
    const int kick_chunk = gizmo_omp_particle_chunk((long long) ActiveParticleList.size());
#endif
#pragma omp parallel for schedule(dynamic, kick_chunk) private(ti_step, tstart, tend)
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    /* as currently written with some revisions to MFV methods, should only update on active timesteps */
    for(i = 0; i < NumPart; i++)
    {
        if((TimeBinActive[P[i].TimeBin]) || (P[i].Type==0)) /* active OR gas, need to check each timestep to ensure manifest conservation */
#else
    for (int _apl = 0; _apl < (int)ActiveParticleList.size(); _apl++) /* 'full' kick for active particles */
    { int i = ActiveParticleList[_apl];
#endif
        {
            if(P[i].Mass > 0)
            {
                ti_step = P[i].integertime_step();
                tstart = P[i].Ti_begstep;	/* beginning of step */
                tend = P[i].Ti_begstep + ti_step / 2;	/* midpoint of step */
                do_the_kick(i, tstart, tend, P[i].Ti_current, 0);
            }
        }
    } // for(i = 0; i < NumPart; i++) //
#if defined(CBE_INTEGRATOR_OWN_MESH)
    {
        int n = (int)ActiveParticleList.size();
        int    *cbe_active = (int *)   mymalloc("cbe_kick_idx", (n>0?n:1)*sizeof(int));
        double *cbe_dt     = (double *)mymalloc("cbe_kick_dt",  (n>0?n:1)*sizeof(double));
        int k = 0;
        for(int _a = 0; _a < n; _a++) {
            int ii = ActiveParticleList[_a];
            if(P[ii].Mass > 0 && CBE_INTEGRATOR_MASSIVE_DOES_TYPE(P[ii].Type)) {
                cbe_active[k] = ii;
                cbe_dt[k] = (double)(P[ii].integertime_step()/2) * unit_integertime_in_physical(ii, P);
                k++;
            }
        }
        cbe_drift_kick_evaluate_gpu(P, cbe_active, k, cbe_dt);
        myfree(cbe_dt); myfree(cbe_active);
    }
#endif
    gpu_particles_arena_invalidate(); /* host Vel/Entropy kicked; arena stale */
}

void do_second_halfstep_kick(void)
{
    int i; integertime ti_step, tstart=0, tend=0;
#ifdef ML_SMOOTH_ORBIT
    ml_smooth_orbit_sync_group_momentum();
#endif
#ifdef ML_LOCAL_ISLANDS
    ml_local_islands_refresh_ext_accel_before_kick2();
#endif

#if defined(CBE_INTEGRATOR_OWN_MESH)
    /* Palindromic operator split: kick1 is gravity->CBE; kick2 is CBE->gravity,
     * so the full step is G C | C G — symmetric in the gravity/CBE coupling
     * (2nd-order split instead of 1st). Run the CBE kick BEFORE BOTH gravity
     * half-kicks here (the PM long-range kick is moved below the CBE block too);
     * the predicted state is resynced to conserved AFTER all gravity below (the
     * pre-gravity CBE-kick reset would otherwise leave it stale). */
    {
        int n = (int)ActiveParticleList.size();
        int    *cbe_active = (int *)   mymalloc("cbe_kick_idx", (n>0?n:1)*sizeof(int));
        double *cbe_dt     = (double *)mymalloc("cbe_kick_dt",  (n>0?n:1)*sizeof(double));
        int k = 0;
        for(int _a = 0; _a < n; _a++) {
            int ii = ActiveParticleList[_a];
            if(P[ii].Mass > 0 && CBE_INTEGRATOR_MASSIVE_DOES_TYPE(P[ii].Type)) {
                cbe_active[k] = ii;
                cbe_dt[k] = (double)(P[ii].integertime_step()/2) * unit_integertime_in_physical(ii, P);
                k++;
            }
        }
        cbe_drift_kick_evaluate_gpu(P, cbe_active, k, cbe_dt);
        myfree(cbe_dt); myfree(cbe_active);
    }
#endif
#ifdef PMGRID
    if(All.PM_Ti_endstep == All.Ti_Current)	/* second-half PM long-range kick — AFTER the CBE block so all of gravity (PM long-range + short-range) lands on one side of the CBE kick, keeping kick2 = C->G palindromic with kick1 G->C. */
    {
        ti_step = All.PM_Ti_endstep - All.PM_Ti_begstep;
        tstart = All.PM_Ti_begstep + ti_step / 2;
        tend = tstart + ti_step / 2;
        apply_long_range_kick(tstart, tend);
    }
#endif
#ifdef _OPENMP
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    const int kick_chunk = gizmo_omp_particle_chunk((long long) NumPart);
#else
    const int kick_chunk = gizmo_omp_particle_chunk((long long) ActiveParticleList.size());
#endif
#pragma omp parallel for schedule(dynamic, kick_chunk) private(ti_step, tstart, tend)
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    for(i = 0; i < NumPart; i++)
    {
        if((TimeBinActive[P[i].TimeBin]) || (P[i].Type==0)) /* active OR gas, need to check each timestep to ensure manifest conservation */
#else
    for (int _apl = 0; _apl < (int)ActiveParticleList.size(); _apl++) /* 'full' kick for active particles */
    { int i = ActiveParticleList[_apl];
#endif
        {
            if(P[i].Mass > 0)
            {
                ti_step = P[i].integertime_step();
                tstart = P[i].Ti_begstep + ti_step / 2;	/* midpoint of step */
                tend = P[i].Ti_begstep + ti_step;	/* end of step */
                do_the_kick(i, tstart, tend, P[i].Ti_current, 1, true);
                set_predicted_quantities_for_extra_physics(i);
            }
        }
    } // for(i = 0; i < NumPart; i++) //
#if defined(CBE_INTEGRATOR_OWN_MESH)
    /* Resync predicted CBE state to conserved AFTER the gravity half-kick. The
     * CBE kick (above, before gravity) reset pred=conserved in the pre-gravity
     * frame; gravity has since advanced pi.Vel, so without this the predicted
     * frame velocity would be stale at kick completion. Restores pred==conserved
     * at the end of the step. */
    for(int _apl = 0; _apl < (int)ActiveParticleList.size(); _apl++) {
        int i = ActiveParticleList[_apl];
        if(P[i].Mass > 0 && CBE_INTEGRATOR_MASSIVE_DOES_TYPE(P[i].Type)) cbe_sync_pred_to_conserved(i);
    }
#endif
#ifdef TURB_DRIVING
    do_turb_driving_step_second_half();
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
    eos_limits_count_cell_updates();
#endif
    gpu_particles_arena_invalidate(); /* host Vel/Entropy kicked; arena stale */
}

#ifdef HERMITE_INTEGRATION
/* The Hermite predictor and corrector write positions outside a drift (in parallel loops); the device leaf
 * mirror is told afterwards, on one thread, about every particle they may have moved. */
static void mark_hermite_positions_written(void)
{
    std::vector<int> moved;
    for(int _apl = 0; _apl < (int)ActiveParticleList.size(); _apl++) {
        const int i = ActiveParticleList[_apl];
        if(eligible_for_hermite(i, P) && P[i].Mass > 0) {moved.push_back(i);}
    }
    gizmo_mark_position_dirty_indices(moved.data(), (int)moved.size());
}

// Initial "prediction" step of Hermite integration, performed after the initial force evaluation 
// Note: the below routines only account for gravitational acceleration - only appropriate for stars or collisionless particles
void do_hermite_prediction(void)
{
    int i; integertime ti_step, tstart=0, tend=0;
#ifdef _OPENMP
    const int hermite_chunk = gizmo_omp_particle_chunk((long long) ActiveParticleList.size());
#pragma omp parallel for schedule(dynamic, hermite_chunk) private(ti_step, tstart, tend)
#endif
    for (int _apl = 0; _apl < (int)ActiveParticleList.size(); _apl++) {
        int i = ActiveParticleList[_apl];
	if(eligible_for_hermite(i, P)) { /* check if we're actually eligible */
	    if(P[i].Mass > 0) { /* skip massless particles scheduled for deletion */
		ti_step = P[i].integertime_step();
		tstart = P[i].Ti_begstep;    /* beginning of step */
		tend = P[i].Ti_begstep + ti_step;    /* end of step */
            double dt_grav = get_gravkick_factor(tstart, tend, i, 0);
#ifdef PMGRID
            //Add the long-range kick from the first half-step, if necessary (since we are overwriting the previous kick operations with the Hermite scheme)
            if(All.PM_Ti_begstep == All.Ti_Current)	/* need to do long-range kick */
            {
                double dt_grav_pm = get_gravkick_factor(All.PM_Ti_begstep, All.PM_Ti_begstep + (All.PM_Ti_endstep - All.PM_Ti_begstep)/2, i, 0);
                P[i].OldVel += P[i].GravPM * dt_grav_pm;
            }
#endif
            P[i].Pos = P[i].OldPos + (P[i].OldVel + (P[i].Hermite_OldAcc + P[i].OldJerk * (dt_grav/3)) * (dt_grav/2)) * dt_grav;
            P[i].Vel = P[i].OldVel + (P[i].Hermite_OldAcc + P[i].OldJerk * (dt_grav/2)) * dt_grav;
		}}} // for (int _apl : ActiveParticleList)
    mark_hermite_positions_written();
}

void do_hermite_correction(void) // corrector step
{
    int i; integertime ti_step, tstart=0, tend=0;
    int gas_corrected = 0; /* the corrector writes positions, which the kept gas neighbour index must see */
#ifdef _OPENMP
    const int hermite_chunk = gizmo_omp_particle_chunk((long long) ActiveParticleList.size());
#pragma omp parallel for schedule(dynamic, hermite_chunk) private(ti_step, tstart, tend) reduction(+:gas_corrected)
#endif
    for (int _apl = 0; _apl < (int)ActiveParticleList.size(); _apl++) {
        int i = ActiveParticleList[_apl];
	if(eligible_for_hermite(i, P)){
                if(P[i].Mass > 0) {
                    if(P[i].Type == 0) {gas_corrected++;}
                    ti_step = P[i].integertime_step();
                    tstart = P[i].Ti_begstep;    /* beginning of step */
                    tend = P[i].Ti_begstep + ti_step;    /* end of step */
                    double dt_grav = get_gravkick_factor(tstart, tend, i, 0);
                    P[i].Vel = P[i].OldVel + (P[i].Hermite_OldAcc + P[i].GravAccel) * (dt_grav * 0.5) + (P[i].OldJerk - P[i].GravJerk) * (dt_grav * dt_grav / 12);
                    P[i].Pos = P[i].OldPos + (P[i].Vel + P[i].OldVel) * (dt_grav * 0.5) + (P[i].Hermite_OldAcc - P[i].GravAccel) * (dt_grav * dt_grav / 12);
#ifdef PMGRID
                    //Add the long-range kick from the second half-step, if necessary (since we are overwriting the previous kick operations with the Hermite scheme)
                    if(All.PM_Ti_endstep == All.Ti_Current)	/* need to do long-range kick */
                    {
                        double dt_grav_pm = get_gravkick_factor(All.PM_Ti_begstep + (All.PM_Ti_endstep - All.PM_Ti_begstep)/2, All.PM_Ti_endstep, i, 0);
                        P[i].Vel += P[i].GravPM * dt_grav_pm;
                    }
#endif
		}}} //     for (int _apl : ActiveParticleList)
    mark_hermite_positions_written();
    if(gas_corrected > 0) {gpu_sidx_notify_owned_changed();}
}
#endif // HERMITE_INTEGRATION


#ifdef PMGRID
void apply_long_range_kick(integertime tstart, integertime tend)
{
    int i;
    double dt_gravkick = get_gravkick_factor(tstart, tend, -1, 0);
#ifdef STELLAR_DILATION_LOCAL_FRAME
    std::vector<int> pm_dilated_stars;
#endif
#ifdef _OPENMP
    const int pm_kick_chunk = gizmo_omp_particle_chunk((long long) NumPart);
#pragma omp parallel
    {
#ifdef STELLAR_DILATION_LOCAL_FRAME
        std::vector<int> local_dilated;
#endif
#pragma omp for schedule(dynamic, pm_kick_chunk) nowait
#endif
    for(i = 0; i < NumPart; i++)
    {
        if(P[i].Mass > 0)
        {
#ifdef CBE_INTEGRATOR_RAD_OWN_MESH
            if(CBE_INTEGRATOR_RAD_DOES_TYPE(P[i].Type)) continue;
#endif
            Vec3<double> dvel = P[i].GravPM * dt_gravkick; /* do the kick, only collisionless particles */
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
            if(P[i].Type == 0) {
                const double dw_pm[3] = {dvel[0], dvel[1], dvel[2]};
                cbe_boost_gas_cell_moments(CellP[i], dw_pm);
            }
#endif
            P[i].Vel += dvel;
#ifdef STELLAR_DILATION_LOCAL_FRAME
            if(P[i].Type == 4) {
                P[i].vel_of_nearest_special += dvel;
                if(timestep_dilation_factor(i, P) < 1.) {
#ifdef _OPENMP
                    local_dilated.push_back(i);
#else
                    pm_dilated_stars.push_back(i);
#endif
                }
            }
#endif
            P[i].dp += dvel * P[i].Mass;
        }
    }
#ifdef _OPENMP
#ifdef STELLAR_DILATION_LOCAL_FRAME
        if(!local_dilated.empty()) {
#pragma omp critical(pm_dilated_stars_merge)
            pm_dilated_stars.insert(pm_dilated_stars.end(), local_dilated.begin(), local_dilated.end());
        }
#endif
    }
#endif
#ifdef STELLAR_DILATION_LOCAL_FRAME
    if(!pm_dilated_stars.empty()) {
        gravity_note_motion_bound(pm_dilated_stars.data(), (int)pm_dilated_stars.size());
    }
#endif
}
#endif


void do_the_kick(int i, integertime tstart, integertime tend, integertime tcurrent, int mode, bool regular_closing_kick)
{
#if defined(CBE_INTEGRATOR_RAD_OWN_MESH)
    const volatile int is_rad_packet = CBE_INTEGRATOR_RAD_DOES_TYPE(P[i].Type);
    if(is_rad_packet) {
        if(TimeBinActive[P[i].TimeBin]) {
            /* Packet transport and material exchange advance together after the force calculation. */
            double redshift = 1.0;
            if(All.ComovingIntegrationOn) {
                const double a_old = All.TimeBegin * exp(tstart*All.Timebase_interval);
                const double a_new = All.TimeBegin * exp(tend*All.Timebase_interval);
                if(a_old > 0 && a_new > 0) redshift = a_old/a_new;
            }
            double E_tot=0, M_tot[3]={0,0,0};
            for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
                for(int km=0;km<9;km++) {
                    P[i].CBE_Rad_moments[kf][kb][km] *= redshift;
                    P[i].CBE_Rad_moments_pred[kf][kb][km] = P[i].CBE_Rad_moments[kf][kb][km];
                }
                E_tot += P[i].CBE_Rad_moments[kf][kb][0];
                for(int kd=0;kd<3;kd++) M_tot[kd] += P[i].CBE_Rad_moments[kf][kb][1+kd];
            }
#ifdef FREEZE_HYDRO
            for(int kd=0;kd<3;kd++) {
                P[i].Vel[kd] = 0;
            }
#else
            const double M2=M_tot[0]*M_tot[0]+M_tot[1]*M_tot[1]+M_tot[2]*M_tot[2];
            if(E_tot>0 && M2>=(1.0-2.0e-12)*E_tot*E_tot)
                for(int kd=0;kd<3;kd++) P[i].Vel[kd]=C_LIGHT_CODE_REDUCED*All.cf_atime*M_tot[kd]/E_tot;
            else
                for(int kd=0;kd<3;kd++) P[i].Vel[kd]=0;
#endif
        }
        (void)tcurrent; (void)mode;
        return;
    }
#endif
    Vec3<double> dp; double dt_entr, dt_gravkick, dt_hydrokick;
    double mass_old, mass_pred, mass_new;
    mass_old = mass_pred = mass_new = P[i].Mass;    
    
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    /* need to do the slightly more complicated update scheme to maintain exact mass conservation */
    if(P[i].Type==0)
    {
        if(CellP[i].dMass != 0) //ent_old = CellP[i].InternalEnergy; for(j=0;j<3;j++) v_old[j] = P[i].Vel[j];
        {
            double dMass=0; // fraction of delta_conserved to couple per kick step (each 'kick' is 1/2-timestep) // double dv[3], v_old[3], dMass, ent_old=0, d_inc = 0.5;
            if(mode != 0) // update the --conserved-- variables of each particle //
            {
                dMass = ((tend - tstart) * unit_integertime_in_physical(i, P)) * CellP[i].DtMass; if(dMass * CellP[i].dMass < 0) {dMass = 0;} // slope-limit: no opposite reconstruction! //
                if((fabs(dMass) > fabs(CellP[i].dMass))) {dMass = CellP[i].dMass;} // try to get close to what the time-integration scheme would give //
                CellP[i].dMass -= dMass;
            } else {dMass = CellP[i].dMass;}
            if(dMass < -0.99*CellP[i].MassTrue) {dMass = -0.99*CellP[i].MassTrue;} // limiter to prevent madness //

            /* load and update the particle masses : particle mass update here, from hydro fluxes */
            mass_old = CellP[i].MassTrue; mass_pred = P[i].Mass; mass_new = mass_old + dMass; CellP[i].MassTrue = mass_new; // UNITS: remember all time derivatives (DtX, dX) are in -physical- units; as are mass, entropy/internal energy, but -not- velocity //
#ifdef HYDRO_EXPLICITLY_INTEGRATE_VOLUME
            if(mass_old > 0 && mass_new > 0 && CellP[i].Density_ExplicitInt > 0) {CellP[i].Density_ExplicitInt *= mass_new / mass_old;} /* the integrated density follows -rho div(v) below; the mass a cell exchanges here changes its density at fixed volume */
#endif
            /* double e_old = mass_old * CellP[i].InternalEnergy; for(j = 0; j< 3; j++) e_old += 0.5*mass_old * (P[i].Vel[j]/All.cf_atime)*(P[i].Vel[j]/All.cf_atime); // physical //
            for(j = 0; j < 3; j++) // momentum-space-kick
            {
                dp[j] = d_inc * CellP[i].dMomentum[j]; // now update the velocity based on the total momentum change
                P[i].Vel[j] = (mass_old*P[i].Vel[j] + dp[j]*All.cf_atime) / mass_new; // call after tabulating dP[j] //
            } // kick for gas internal energy/entropy
            e_old += d_inc * CellP[i].dInternalEnergy; // for(j = 0; j< 3; j++) e_old -= 0.5*mass_new * (P[i].Vel[j]/All.cf_atime)*(P[i].Vel[j]/All.cf_atime); // increment of total (thermal+kinetic) energy; subtract off the new kinetic energy //
            CellP[i].InternalEnergy = e_old / mass_new; CellP[i].enforce_temperature_floor(); // obtain the new internal energy per unit mass, check floor // */
             
            // at the end of this kick, need to re-zero the dInternalEnergy, and other conserved-variable gas/fluid quantities set in the hydro loop, to avoid double-counting them
            if(mode==0) {CellP[i].dMass=0;} /* CellP[i].dInternalEnergy=0; CellP[i].dMomentum[0]=CellP[i].dMomentum[1]=CellP[i].dMomentum[2]=0; */
        }
    } // if(P[i].Type==0) //
#endif
    
    /* only enter the 'normal' kick loop below for genuinely active particles */
    if(TimeBinActive[P[i].TimeBin])
    {
        /* get the timestep (physical units for dt_entr and dt_hydrokick) */
        dt_entr = dt_hydrokick = (tend - tstart) * unit_integertime_in_physical(i, P);
        dt_gravkick = get_gravkick_factor(tstart, tend, i, 0);
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
        double cr_shock_work = 0., cr_shock_floor = 0.;
#endif
        
        if(P[i].Type==0)
        {
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
            const double cbe_dt_over_h = (P[i].KernelRadius > 0) ? (All.cf_a2inv * dt_hydrokick / P[i].KernelRadius) : 0.0;
            if(mode == 1)
                do_cbe_drift_kick_gas_kernel(CellP[i], dt_hydrokick,
#ifdef CBE_INTEGRATOR_DUST
                                              All.CBEMassEffFloor, &P[i].Grain_Size,
                                              All.Grain_Size_Min,
#ifdef GRAIN_EVOLUTION
                                              P[i].Composition,
#else
                                              (MyFloat *)0,
#endif
                                              cbe_dt_over_h);
#else
                                              All.CBEMassEffFloor, (MyFloat *)0, 0.0, (MyFloat *)0, cbe_dt_over_h);
#endif
            const double dw[3] = {P[i].GravAccel[0] * dt_gravkick,
                                  P[i].GravAccel[1] * dt_gravkick,
                                  P[i].GravAccel[2] * dt_gravkick};
            cbe_boost_gas_cell_moments(CellP[i], dw);
            if(mode == 0)
                do_cbe_drift_kick_gas_kernel(CellP[i], dt_hydrokick,
#ifdef CBE_INTEGRATOR_DUST
                                              All.CBEMassEffFloor, &P[i].Grain_Size,
                                              All.Grain_Size_Min,
#ifdef GRAIN_EVOLUTION
                                              P[i].Composition,
#else
                                              (MyFloat *)0,
#endif
                                              cbe_dt_over_h);
#else
                                              All.CBEMassEffFloor, (MyFloat *)0, 0.0, (MyFloat *)0, cbe_dt_over_h);
#endif
            else
                cbe_sync_gas_pred_to_conserved(CellP[i]);
#endif
            Vec3<double> grav_acc; double dEnt_Gravity = 0;
            grav_acc = P[i].GravAccel * All.cf_a2inv;
#ifdef PMGRID
            grav_acc += P[i].GravPM * All.cf_a2inv;
#endif

#ifdef GENERAL_RELATIVITY
            {
                /* GR: update the conserved variables (fluxes from the hydro loop + metric source terms) and convert the result back into
                   rates of change of the primitive velocity and specific internal energy (HydroAccel, DtInternalEnergy), applied below */
                /* the masses before and after this half-kick are those of the mass update above (MFV: MassTrue before and after the
                   limited dMass; MFM: P.Mass), so that D = mass/V in the inversion is the mass the cell actually has, whatever the limiter
                   or the remainder of dMass do) */
                gr_kick_impl(i, dt_hydrokick, mass_old, mass_new, mode, P, CellP);
            }
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            /* calculate the contribution to the energy change from the mass fluxes in the gravitation field */
            dEnt_Gravity += dot(CellP[i].GravWorkTerm, grav_acc) * All.cf_atime * dt_hydrokick;
#endif
#ifdef GENERAL_RELATIVITY
            double du_tot = mass_pred/mass_new*CellP[i].DtInternalEnergy * dt_hydrokick + dEnt_Gravity; /* the GR kick rate is defined with this mass_pred/mass_new factor */
#else
            double du_tot = CellP[i].DtInternalEnergy * dt_hydrokick + dEnt_Gravity;
#endif
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
            if((mode == 1) && (du_tot != 0) && (dt_hydrokick > 0)) { /* if about to consider second-halfstep kick (just after hydro) */
                CellP[i].CoolingIsOperatorSplitThisTimestep=0; /* default to assume un-split */
#ifdef EOS_TYPES_DEFAULTGAS_AND_SOLIDS
                if(eos_branch_of(CellP[i].CompositionType) != EOS_BRANCH_NONE) {CellP[i].CoolingIsOperatorSplitThisTimestep=1;} /* a solid material takes no gas cooling, so its hydro work is applied here, never handed to the cooling solver */
#endif
#if 0 /* this is a more sophisticated check to see if we need to split the cooling from the hydro work term, but it is not currently used because it is less accurate for complicated non-trivial chemistry, which we now adopt, and the energy conservation issues were more related to older problems in the code that we have since fixed*/
                /* decide if we need to split this particular cell on this particular timestep, since this un-split solver can lead to energy conservation problems if the mechanical heating is much larger than cooling; compare the effective heating rate from the hydro work term to a reference cooling time (which is set to a typical cooling time for the cell, based on its density and the current timestep) */
                CellP[i].CoolingIsOperatorSplitThisTimestep=1; /* default to assume split */
                double DtInternalEnergyEff = du_tot / dt_hydrokick; double DtInternalEnergyReference = 1.e-20*CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS / ((UNIT_SPECEGY_IN_CGS/UNIT_TIME_IN_CGS) * (PROTONMASS_CGS/HYDROGEN_MASSFRAC)); /* define the effective work term and a reference typical cooling time (converted to code units) */
                double DtInternalEnergyDyn = DMAX(2.*CellP[i].InternalEnergy / dt_hydrokick, CellP[i].InternalEnergy * fabs(P[i].Particle_DivVel)*All.cf_a2inv); /* define a dynamical time for the cell, based on either the timestep or the divergence of the velocity field */
                DtInternalEnergyReference = DMAX(DtInternalEnergyReference, DtInternalEnergyDyn); /* use the larger of the two as the reference cooling time */
                if(DtInternalEnergyEff < DtInternalEnergyReference) {CellP[i].CoolingIsOperatorSplitThisTimestep=0;} /* cooling is fast compared to the hydro work term, or the hydro term is negative [cooling], so un-split the operation */
#endif
            }
            if(CellP[i].CoolingIsOperatorSplitThisTimestep==0) {du_tot=0;} /* cooling in unsplit, so zero contribution here */
#endif
            double dEnt = CellP[i].InternalEnergy + du_tot;
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
            const double u_before_kick = CellP[i].InternalEnergy;
            const bool can_close_cr_shock = regular_closing_kick && dt_hydrokick > 0.;
            bool can_pay_cr_shock = can_close_cr_shock && CellP[i].CRShock.available(All.Ti_Current) > 0.;
#endif
            
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
            /* if we're using a Riemann solver, we include an energy/entropy-type switch to ensure
                that we don't corrupt the temperature evolution of extremely cold, adiabatic flows */
            /* MHD tests suggest that this switch often does more harm than good: we will
             pay the price of noisier temperature fields (corrupting them when c_s << v_A << v_bulk)
             and they are dynamically irrelevant, in exchange for avoiding potentially much more
             serious errors if this tripped when the B-fields were important */
            double e_thermal,e_kinetic,e_potential;
            e_potential = grav_acc.norm_sq();
            e_potential = P[i].Mass * sqrt(e_potential) * (P[i].Get_Particle_Size()*All.cf_atime); // = M*|a_grav|*h (physical)
            e_kinetic = 0.5 * P[i].Mass * All.cf_a2inv * CellP[i].MaxKineticEnergyNgb;
            e_thermal = DMAX(0.5*CellP[i].InternalEnergy, dEnt) * P[i].Mass;
#ifdef MAGNETIC
            e_thermal += 0.5*CellP[i].B.norm_sq()*CellP[i].Density/(All.cf_atime*P[i].Mass);
#endif
            int do_entropy = 0;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            if(0.01*(e_thermal+e_kinetic) > e_thermal) {do_entropy=1;}
#else
            if(0.005*(e_thermal+e_kinetic) > e_thermal) {do_entropy=1;}
#endif
            do_entropy = 0;
            if(0.01*e_potential > e_thermal) {do_entropy=1;}
            // note that for the Zeldovich problem, either the gravity or kinetic energy switch is sufficient for good resolution;
            //  both are not needed. we find slightly cleaner results on that test keeping the gravity and removing the KE switch
            
            // also check for flows which are totally dominated by the adiabatic component of their temperature evolution //
            // double mach = fabs(CellP[i].MaxSignalVel/CellP[i].effective_soundspeed() - 2.0); //
            // if(mach < 1.1) {do_entropy=1;} // (actually, this switch tends to do more harm than good!) //
            //do_entropy = 0; // seems unstable in tests like interacting blastwaves... //
            if(do_entropy)
            {
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
                if(can_close_cr_shock) {CellP[i].CRShock.clear_balance(); can_pay_cr_shock = false;}
#endif
                /* use the pure-SPH entropy equation, which is exact up to the mass flux, for adiabatic flows */
                CellP[i].DtInternalEnergy = -(CellP[i].Pressure/CellP[i].Density) * P[i].Particle_DivVel*All.cf_a2inv;
#ifdef MAGNETIC
                CellP[i].DtB = CellP[i].B * ((1./3.) * All.cf_atime * P[i].Particle_DivVel*All.cf_a2inv);
#ifdef DIVBCLEANING_DEDNER
                CellP[i].DtPhi = (1./3.) * (CellP[i].Phi*All.cf_a3inv) * P[i].Particle_DivVel*All.cf_a2inv; // cf_a3inv from mass-based phi-fluxes
#endif
#endif
                if(All.ComovingIntegrationOn) {CellP[i].DtInternalEnergy -= 3*(CellP[i].Gamma-1) * CellP[i].InternalEnergyPred * All.cf_hubble_a;}
                dEnt = CellP[i].InternalEnergy + CellP[i].DtInternalEnergy * dt_hydrokick; /* gravity term not included here, as it makes this unstable */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                CellP[i].dMass = CellP[i].DtMass = 0;
#endif
            }
#endif // closes ENERGY_ENTROPY_SWITCH_IS_ACTIVE
            
#ifdef HYDRO_EXPLICITLY_INTEGRATE_VOLUME
            double divergence_for_volume = P[i].Particle_DivVel;
#ifdef SOLID_VOLUME_FROM_SOLID_NEIGHBOURS
            if(CellP[i].SolidBesideGas) {divergence_for_volume = CellP[i].SolidVelocityDivergence;} /* a solid beside gas: its own material's divergence */
#endif
            CellP[i].Density_ExplicitInt *= exp(-DMIN(1.5,DMAX(-1.5,divergence_for_volume*All.cf_a2inv * dt_hydrokick))); /*!< explicitly integrated volume/density variable to be used if integrating the SPH-like form of the continuity directly */
            int relax_to_kernel_density = (CellP[i].KernelDensityForVolumeRelaxation > 0 && isfinite(CellP[i].KernelDensityForVolumeRelaxation));
#ifdef SOLID_VOLUME_FROM_SOLID_NEIGHBOURS
            if(CellP[i].SolidBesideGas) {relax_to_kernel_density = 0;} /* its kernel density counts the gas around it: it keeps its own integrated volume */
#endif
            if(relax_to_kernel_density) {double drho2 = CellP[i].Gradients.Density.norm_sq(); /* the evolved density evolves back to the explicit density on a relaxation time of order the sound-crossing or tension wave-crossing time across the density gradient length */
                if(drho2>0 && CellP[i].Density_ExplicitInt>0 && CellP[i].Density>0) {
                    double Lgrad = CellP[i].Density / sqrt(drho2); Lgrad=DMAX(Lgrad,P[i].KernelRadius); double cs_eff_forrestoringforce=CellP[i].effective_soundspeed(); /* gradient scale length and sound speed */
#if defined(EOS_ELASTIC)
                    {double mu_shear = solid_material_is_elastic(CellP[i].CompositionType) ? solid_material_of(CellP[i].CompositionType).ShearModulus : 0;
                    if(mu_shear > 0) {cs_eff_forrestoringforce=DMIN(cs_eff_forrestoringforce , sqrt(mu_shear / CellP[i].Density));}} /* speed of deviatoric (transverse) waves, which is most relevant, in a solid with strength */
#endif
                    double delta = 0.1 * dt_hydrokick * cs_eff_forrestoringforce / Lgrad, q0=log(CellP[i].Density_ExplicitInt), q1=log(CellP[i].KernelDensityForVolumeRelaxation), qn=0; if(delta > 0.005) {qn=q0*exp(-delta) + q1*(1.-exp(-delta));} else {qn=q0 + (q1-q0)*delta*(1.-0.5*delta);} /* evolves in log-space across this span */
                    if(isfinite(qn)) {CellP[i].Density_ExplicitInt = exp(qn);} /* set final density (relaxed toward the kernel density) */
                }}
#endif

            double u_floor = 0; /* the lowest energy the material's equation of state is valid at (0: none) */
#ifdef EOS_ANEOS
            {double rho_eos = CellP[i].Density;
#ifdef HYDRO_EXPLICITLY_INTEGRATE_VOLUME
            if(mode == 1) {rho_eos = CellP[i].Density_ExplicitInt;} /* the density the equation of state is evaluated at after this kick (assigned below) */
#endif
            u_floor = lowest_valid_internal_energy(ANEOS_Tables, CellP[i].CompositionType, rho_eos);}
#endif
#ifdef RADTRANSFER /* block here to deal with tricky cases where radiation energy density is -much- larger than thermal, re-distribute the energy that would have taken us negative in gas back into radiation */
            int kfreq; double erad_tot=0,emin=0,enew=0,demin=0,dErad=0,rsol_fac=C_LIGHT_CODE_REDUCED/C_LIGHT_CODE;  for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {erad_tot+=CellP[i].Rad_E_gamma[kfreq];}
            if(erad_tot > 0) // do some checks if this helps or hurts (identical setup in predict)
            {
                double u_before_radblock = CellP[i].InternalEnergy;
                demin=DMAX(0.025*CellP[i].InternalEnergy, u_floor); emin=0.025*(erad_tot/rsol_fac + CellP[i].InternalEnergy*P[i].Mass); enew=DMAX(erad_tot/rsol_fac + dEnt*P[i].Mass, emin);
                if(enew > erad_tot/rsol_fac + dEnt*P[i].Mass) {dEnt=(enew - erad_tot/rsol_fac) / P[i].Mass;} /* only where the floor binds: recomputing from enew otherwise leaves ~1e-16 of erad_tot/rsol_fac as an error in u */
                if(dEnt < demin) {dErad=rsol_fac*(dEnt-demin)*P[i].Mass; dEnt=demin; /* dErad is a total energy, like erad_tot */ EOS_LIMIT_RECORD_KICK_RADIATION_FLOOR(CellP[i].CompositionType);}
                if(dErad<-0.975*erad_tot) {dErad=-0.975*erad_tot;} CellP[i].InternalEnergy = dEnt;
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
                for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {const double dE_k=CellP[i].Rad_E_gamma[kfreq]*dErad/erad_tot; cbe_rad_absorb_external_delta(i,kfreq,dE_k,CellP[i].temperature(),P,CellP);}
#else
                for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {CellP[i].Rad_E_gamma[kfreq] *= 1 + dErad/erad_tot;}
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
                if(dErad < 0.) {can_pay_cr_shock = false;}
#endif
                for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) { /* the flux and intensities carry the same radiation: scale them with it (with intensities the band energy is rebuilt from them) */
#if defined(RT_EVOLVE_FLUX)
                    CellP[i].Rad_Flux[kfreq] *= 1 + dErad/erad_tot;
#endif
#if defined(RT_EVOLVE_INTENSITIES)
                    {int k_om; for(k_om=0;k_om<N_RT_INTENSITY_BINS;k_om++) {CellP[i].Rad_Intensity[kfreq][k_om] *= 1 + dErad/erad_tot;}}
#endif
                }
            } else {
                EOS_LIMIT_RECORD_KICK_CATCH(CellP[i].CompositionType, CellP[i].InternalEnergy, dEnt, u_floor, P[i].Mass);
                CellP[i].InternalEnergy = internal_energy_positivity_catch(CellP[i].InternalEnergy, dEnt, u_floor);
            }
#else
            EOS_LIMIT_RECORD_KICK_CATCH(CellP[i].CompositionType, CellP[i].InternalEnergy, dEnt, u_floor, P[i].Mass);
            CellP[i].InternalEnergy = internal_energy_positivity_catch(CellP[i].InternalEnergy, dEnt, u_floor);
#endif
            EOS_LIMIT_RECORD_KICK_MIN_ENERGY(CellP[i].CompositionType, CellP[i].InternalEnergy, P[i].Mass);
            CellP[i].enforce_temperature_floor(); /* if we've fallen below the minimum temperature, force the 'floor' */
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
#if defined(GALSF_FB_FIRE_RT_HIIHEATING) && (GALSF_FB_FIRE_STELLAREVOLUTION <= 2)
            if(CellP[i].DelayTimeHII > 0.) {can_pay_cr_shock = false;}
#endif
            if(can_pay_cr_shock && du_tot > 0.) {
                cr_shock_floor = DMAX(All.MinEgySpec, u_floor);
                const double retained_work = CellP[i].InternalEnergy - DMAX(u_before_kick, cr_shock_floor);
                const double hydro_work = du_tot - DMAX(dEnt_Gravity, 0.);
                cr_shock_work = DMAX(0., DMIN(hydro_work, retained_work));
            }
#endif
        }
        
        /* now, kick for non-gas/fluid quantities (accounting for momentum conservation if masses are changing) */
        dp = {};
        if(P[i].Type==0)
        {
            dp += P[i].GravAccel * (mass_pred * dt_gravkick);
            dp += CellP[i].HydroAccel * (mass_pred * All.cf_atime * dt_hydrokick); // convert to code units
#ifdef TURB_DRIVING
            dp += CellP[i].TurbAccel * (mass_pred * dt_gravkick);
#endif
#ifdef RT_RAD_PRESSURE_OUTPUT
            dp += CellP[i].Rad_Accel * (mass_pred * All.cf_atime * dt_hydrokick);
#endif
        } else {
            dp += P[i].GravAccel * (mass_pred * dt_gravkick);
        }
#if (SINGLE_STAR_TIMESTEPPING > 0)  //if we're super-timestepping, the above accounts for the change in COM velocity. Now we do the internal binary velocity change
        if((P[i].Type == 5) && (P[i].SuperTimestepFlag>=2)) {dp += (P[i].COM_GravAccel - P[i].GravAccel) * (mass_pred * dt_gravkick);}
#endif
#ifdef ML_SMOOTH_ORBIT
        if(P[i].ML_SmoothOrbitActive > 0 && ml_smooth_orbit_is_group_active())
        {
            const SmoothOrbitModel *ml_m = ml_smooth_orbit_host_model_ptr();
            if(P[i].ML_CohortGen == ml_m->cohort_gen)
            {
                const Vec3<double> a_com{ml_m->center_acc[0], ml_m->center_acc[1], ml_m->center_acc[2]};
                dp += (a_com - P[i].GravAccel) * (mass_pred * dt_gravkick);
            }
        }
#endif
#ifdef ML_LOCAL_ISLANDS
        if(ml_local_islands_is_member_active(i))
        {
            dp += (P[i].ML_IslandExtAccel - P[i].GravAccel) * (mass_pred * dt_gravkick);
        }
#endif
#ifdef ML_DEEP_ORBIT
        if((mode == 0 && ml_deep_orbit_is_opening_member(i)) ||
           (mode == 1 && ml_deep_orbit_is_closing_member(i)))
        {
            dp -= P[i].GravAccel * (mass_pred * dt_gravkick);
        }
#endif
#ifdef ML_FEWBODY_MULTIPLES
        if((mode == 0 && ml_fewbody_is_opening_member(i)) ||
           (mode == 1 && ml_fewbody_is_closing_member(i)))
        {
            dp -= P[i].GravAccel * (mass_pred * dt_gravkick);
        }
#endif
#ifdef HERMITE_INTEGRATION
        // we augment this to a whole-step kick for the initial Hermite prediction step, which is done alongside the first half-step kick.
        if((1<<P[i].Type) & HERMITE_INTEGRATION)
        {
            if(mode == 0)
            {
                P[i].OldVel = P[i].Vel;
                P[i].OldPos = P[i].Pos;
                P[i].OldJerk = P[i].GravJerk;
                P[i].Hermite_OldAcc = P[i].GravAccel; // this is the value from the first Hermite tree pass for this timestep
            }
        }
#endif
        P[i].Vel += dp * (1.0 / mass_new); /* correctly accounts for mass change if its allowed */

#ifdef DILATION_FOR_STELLAR_KINEMATICS_ONLY
        double dilation = timestep_dilation_factor(i, P); /* f = 1/a <= 1 */
#ifdef STELLAR_DILATION_LOCAL_FRAME
        if(P[i].Type == 4) {
            const Vec3<double> frame_accel = P[i].GravAccel - P[i].acc_of_nearest_special;
            if(dilation < 1.) {
                double cfac = dt_gravkick * (1./dilation - 1.);
                const Vec3<double> frame_dv = frame_accel * cfac;
                P[i].Vel += frame_dv;
                dp += mass_new * frame_dv;
            }
            /* Advance the local frame velocity on every half-kick so it stays in sync
               across the transition when dilation first engages. */
            P[i].vel_of_nearest_special += frame_accel * (dt_gravkick / dilation);
        }
#else
        if(dilation < 1.) {
            /* the kick above spanned only the fraction f of the raw interval, since dt_gravkick
               already carries the f. add back the mean kick of the surroundings over the remaining
               (1-f) of the raw interval, so that only the relative dynamics are dilated */
            double cfac = dt_gravkick * (1./dilation - 1.);
            P[i].Vel += P[i].acc_of_nearest_special * cfac;
        }
#endif
#endif

 
        /* check for reflecting or outflow or otherwise special boundaries: if so, do the reflection/boundary! */
        apply_special_boundary_conditions(i,mass_new,1);
        if(P[i].Mass <= 0 || !isfinite(P[i].Mass)) {
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
            if(P[i].Type == 0) {CellP[i].CRShock = {};}
#endif
            return; /* outflow or invalid mass */
        }

        /* any other gas-specific kicks (e.g. B-fields, radiation) go here */
        if(P[i].Type==0)
        {
            do_kick_for_extra_physics(i, tstart, tend, dt_entr);

            /* after completion of a full step, set the predicted values of gas/fluid quantities
             * to the current values. They will then predicted further along in drift operations */
            if(mode==1)
            {
#ifdef HYDRO_GENERATE_TARGET_MESH // it is often desirable to damp transient velocities when setting up a stable mesh: do so here by un-commenting the line below //
                //for(j=0;j<3;j++) {P[i].Vel[j] *= exp(-0.15);} // coefficient is constant per-timestep: adjust to make as aggressive or weak as desired //
#endif

                CellP[i].VelPred = P[i].Vel; //(mass_old*v_old[j] + dp[j]) / mass_new;
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                P[i].Mass = CellP[i].MassTrue; CellP[i].Mass = P[i].Mass; //mass_old + CellP[i].DtMass * dt_hydrokick;
#endif
#ifdef HYDRO_EXPLICITLY_INTEGRATE_VOLUME
                CellP[i].Density = CellP[i].Density_ExplicitInt; /*!< explicitly integrated volume/density variable to be used if integrating the SPH-like form of the continuity directly */
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
                if(cr_shock_work > 0. && cr_shock_thermal_donor(P[i], CellP[i])) {
                    const double mass = P[i].Mass, old_u = CellP[i].InternalEnergy;
                    const double work = DMIN(cr_shock_work, old_u - cr_shock_floor);
                    const double debit = DMIN(CellP[i].CRShock.remaining, 0.5 * mass * work);
                    if(debit > 0.) {
                        double new_u = DMAX(cr_shock_floor, old_u - debit / mass);
                        double paid = (old_u - new_u) * mass;
                        if(paid > debit) {
                            new_u = std::nextafter(new_u, old_u);
                            paid = (old_u - new_u) * mass;
                        }
                        if(paid > 0. && paid <= debit) {
                            CellP[i].InternalEnergy = new_u;
                            cr_shock_deposit_paid_energy(i, paid, P, CellP);
                        }
                    }
                }
#endif
                CellP[i].InternalEnergyPred = CellP[i].InternalEnergy;
            }
        }
        
        /* set the momentum shift so we know how to move the tree! */
        P[i].dp += dp;
#ifdef DM_FUZZY
        do_dm_fuzzy_drift_kick(i, dt_entr, 0); /* kicks for fuzzy-dm integration */
#endif
        
    } // if(TimeBinActive[P[i].TimeBin]) //
}


void set_predicted_quantities_for_extra_physics(int i)
{
    if(P[i].Type == 0 && P[i].Mass > 0)
    {
        int k, kf; k=0, kf=0;
#if defined(MAGNETIC)
#ifndef MHD_ALTERNATIVE_LEAPFROG_SCHEME
        CellP[i].BPred = CellP[i].B;
#if defined(DIVBCLEANING_DEDNER)
        CellP[i].PhiPred = CellP[i].Phi;
#endif
#endif
#endif
#ifdef COSMIC_RAY_FLUID
        for(kf=0;kf<N_CR_PARTICLE_BINS;kf++)
        {
            CellP[i].CosmicRayEnergyPred[kf] = CellP[i].CosmicRayEnergy[kf];
            CellP[i].CosmicRayFluxPred[kf] = CellP[i].CosmicRayFlux[kf];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            for(k=0;k<2;k++) {CellP[i].CosmicRayAlfvenEnergyPred[kf][k] = CellP[i].CosmicRayAlfvenEnergy[kf][k];}
#endif
        }
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
        CellP[i].NonIdealMHDFluxPred = CellP[i].NonIdealMHDFlux;
#endif
        
#if defined(RT_EVOLVE_ENERGY)
        for(kf=0;kf<N_RT_FREQ_BINS;kf++)
        {
            CellP[i].Rad_E_gamma_Pred[kf] = CellP[i].Rad_E_gamma[kf];
#if defined(RT_EVOLVE_FLUX)
            CellP[i].Rad_Flux_Pred[kf] = CellP[i].Rad_Flux[kf];
#endif
        }
        rt_eddington_update_calculation(i, P, CellP);
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
        for(int kfr=0;kfr<N_RT_FREQ_BINS;kfr++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) for(int km=0;km<9;km++) CellP[i].CBE_Rad_moments_pred[kfr][kb][km]=CellP[i].CBE_Rad_moments[kfr][kb][km];
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) CellP[i].CBE_Rad_IR_S_pred[kb]=CellP[i].CBE_Rad_IR_S[kb];
#endif
        cbe_rad_publish_bridge(i,P,CellP);
#endif
#endif
#ifdef RT_EVOLVE_INTENSITIES
        for(kf=0;kf<N_RT_FREQ_BINS;kf++) {for(k=0;k<N_RT_INTENSITY_BINS;k++) {CellP[i].Rad_Intensity_Pred[kf][k] = CellP[i].Rad_Intensity[kf][k];}}
#endif

#ifdef EOS_ELASTIC
        CellP[i].Elastic_Stress_Tensor_Pred = CellP[i].Elastic_Stress_Tensor;
#ifdef EOS_ELASTIC_MELT
        CellP[i].StrengthFractionPred = CellP[i].StrengthFraction;
#endif
#endif
        
        refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
    }
}



void do_kick_for_extra_physics(int i, integertime tstart, integertime tend, double dt_entr)
{
    int j; j=0;
#ifdef MAGNETIC
#ifndef MHD_ALTERNATIVE_LEAPFROG_SCHEME
    double BphysVolphys_to_BcodeVolCode = 1 / All.cf_atime;
    CellP[i].B += CellP[i].DtB * (dt_entr * BphysVolphys_to_BcodeVolCode); // fluxes are always physical, convert to code units //
#ifdef DIVBCLEANING_DEDNER
    double PhiphysVolphys_to_PhicodeVolCode = 1 / All.cf_a3inv; // for mass-based phi-fluxes (otherwise is just "1")
    /* phi units are [vcode][Bcode]=a^3 * vphys*Bphys */
    if(CellP[i].Density > 0)
    {
        /* now we're going to check for physically reasonable phi values */
        double cs_phys = CellP[i].effective_soundspeed();
        double b_phys = sqrt(CellP[i].Bfield().norm_sq())*All.cf_a2inv;
        double vsig1 = sqrt(cs_phys*cs_phys + b_phys*b_phys/(CellP[i].Density*All.cf_a3inv));
        double vsig2 = 0.5 * fabs(CellP[i].MaxSignalVel);
        double vsig_max = DMAX( DMAX(vsig1,vsig2) , All.FastestWaveSpeed );
        double phi_phys_abs = fabs(Get_Gas_PhiField(i)) * All.cf_a3inv;
        double vb_phy_abs = vsig_max * b_phys;

        if((!isnan(CellP[i].DtPhi))&&(phi_phys_abs>0)&&(vb_phy_abs>0)&&(!isnan(phi_phys_abs))&&(!isnan(vb_phy_abs)))
        {
            double phi_max_tolerance = 10.0;
            if(phi_phys_abs > 1000. * phi_max_tolerance * vb_phy_abs)
            {
                /* this can indicate a problem! issue a warning and zero phi */
                if(phi_phys_abs > 1.0e6 * phi_max_tolerance * vb_phy_abs) {
                    PRINT_WARNING("significant growth detected in phi-field: phi_phys_abs=%g vb_phy_abs=%g vsig_max=%g b_phys=%g particle_id_i=%d dtphi_code=%g Pressure=%g rho=%g x/y/z=%g/%g/%g vx/vy/vz=%g/%g/%g Bx/By/Bz=%g/%g/%g h=%g u=%g m=%g phi=%g bin=%d SigVel=%g a=%g \n",
                       phi_phys_abs,vb_phy_abs,vsig_max,b_phys,i,CellP[i].DtPhi,CellP[i].Pressure,CellP[i].Density,P[i].Pos[0],P[i].Pos[1],P[i].Pos[2],
                       P[i].Vel[0],P[i].Vel[1],P[i].Vel[2],CellP[i].B[0],CellP[i].B[1],CellP[i].B[2],
                       P[i].KernelRadius,CellP[i].InternalEnergy,P[i].Mass,CellP[i].Phi,P[i].TimeBin,CellP[i].MaxSignalVel,All.cf_atime);}
                CellP[i].PhiPred = CellP[i].Phi = CellP[i].DtPhi = 0;
            } else {
                if(phi_phys_abs > phi_max_tolerance * vb_phy_abs)
                {
                    /* in this limit, only allow for decay of phi: to avoid over-shooting, we apply the force as damping */
                    if(CellP[i].Phi > 0) {CellP[i].DtPhi=DMIN(CellP[i].DtPhi,0);} else {CellP[i].DtPhi=DMAX(CellP[i].DtPhi,0);}
                    double dtphi_code = dt_entr * PhiphysVolphys_to_PhicodeVolCode * CellP[i].DtPhi;
                    if(CellP[i].Phi != 0) {CellP[i].Phi *= exp( - fabs(dtphi_code) / fabs(CellP[i].Phi) );}
                } else {
                    /* ok, in this regime, we're safe to apply the 'normal' time evolution */
                    double dtphi_code = dt_entr * PhiphysVolphys_to_PhicodeVolCode * CellP[i].DtPhi;
                    CellP[i].Phi += dtphi_code;
                }
            }
        }
    } else {
        CellP[i].Phi = CellP[i].PhiPred = CellP[i].DtPhi = 0;
    }
    /* now apply the usual damping term */
    double t_damp = Get_Gas_PhiField_DampingTimeInv(i);
    if((t_damp>0) && (!isnan(t_damp)) && (dt_entr>0))
    {
        CellP[i].Phi *= exp( -dt_entr * t_damp );
    }
    if(isnan(CellP[i].DtPhi)) {CellP[i].DtPhi=0;}
    if(isnan(CellP[i].Phi)) {CellP[i].Phi=0;}
    if(isnan(CellP[i].PhiPred)) {CellP[i].PhiPred=CellP[i].Phi;}
#endif
#endif
#endif
    
#ifdef COSMIC_RAY_FLUID
#ifndef TRANSPORT_SUBCYCLE
    CosmicRay_Update_DriftKick(i,dt_entr,0,P,CellP);
#endif
#endif
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    nonideal_mhd_flux_update_driftkick(i,dt_entr,0,P,CellP);
#endif

#ifdef RADTRANSFER
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    if(All.ComovingIntegrationOn) {
        const double a_beg=All.TimeBegin*exp(tstart*All.Timebase_interval);
        const double a_end=All.TimeBegin*exp(tend*All.Timebase_interval);
        cbe_rad_apply_redshift(i,a_beg,a_end,0,P,CellP);
    }
#endif
#ifndef TRANSPORT_SUBCYCLE  /* when subcycling, RT kicks are handled in the subcycle loop */
    rt_update_driftkick(i,dt_entr,0,P,CellP);
#endif
#ifdef GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION
    if(P[i].Pos[2] > DMIN(19., DMAX(1.1*All.Time*C_LIGHT_CODE_REDUCED, DMIN(18.*boxSize_X + (All.Vertical_Grain_Accel*All.Dust_to_Gas_Mass_Ratio - All.Vertical_Gravity_Strength)*All.Time*All.Time/2., 19.)))) {for(j=0;j<N_RT_FREQ_BINS;j++) {CellP[i].Rad_E_gamma[j]*=0.5; CellP[i].Rad_E_gamma_Pred[j]*=0.5;
#ifdef RT_EVOLVE_FLUX
        if(CellP[i].Rad_Flux[j][2] < 0) {CellP[i].Rad_Flux[j][2]=-CellP[i].Rad_Flux[j][2]; CellP[i].Rad_Flux_Pred[j][2]=CellP[i].Rad_Flux[j][2];}
#endif
    }}
#endif
#endif // RADTRANSFER

#ifdef EOS_ELASTIC
    elastic_body_update_driftkick(i,dt_entr,0);
#endif
}

    
    
void apply_special_boundary_conditions(int i, double mass_for_dp, int mode) { apply_special_boundary_conditions_P(i, mass_for_dp, mode, All.Ti_Current, P, CellP); }
