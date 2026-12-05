#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_rng.h"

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
#pragma omp parallel for schedule(dynamic) private(ti_step, tstart, tend)
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    /* as currently written with some revisions to MFV methods, should only update on active timesteps */
    for(i = 0; i < NumPart; i++)
    {
        if((TimeBinActive[P[i].TimeBin]) || (P[i].Type==0)) /* active OR gas, need to check each timestep to ensure manifest conservation */
#else
    for (int i : ActiveParticleList) /* 'full' kick for active particles */
    {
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
}

void do_second_halfstep_kick(void)
{
    int i; integertime ti_step, tstart=0, tend=0;
    
#ifdef PMGRID
    if(All.PM_Ti_endstep == All.Ti_Current)	/* need to do long-range kick */
    {
        ti_step = All.PM_Ti_endstep - All.PM_Ti_begstep;
        tstart = All.PM_Ti_begstep + ti_step / 2;
        tend = tstart + ti_step / 2;
        apply_long_range_kick(tstart, tend);
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(ti_step, tstart, tend)
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    for(i = 0; i < NumPart; i++)
    {
        if((TimeBinActive[P[i].TimeBin]) || (P[i].Type==0)) /* active OR gas, need to check each timestep to ensure manifest conservation */
#else
    for (int i : ActiveParticleList) /* 'full' kick for active particles */
    {
#endif
        {
            if(P[i].Mass > 0)
            {
                ti_step = P[i].integertime_step();
                tstart = P[i].Ti_begstep + ti_step / 2;	/* midpoint of step */
                tend = P[i].Ti_begstep + ti_step;	/* end of step */
                do_the_kick(i, tstart, tend, P[i].Ti_current, 1);
                set_predicted_quantities_for_extra_physics(i);
            }
        }
    } // for(i = 0; i < NumPart; i++) //
    
#ifdef TURB_DRIVING
    do_turb_driving_step_second_half();
#endif
}

#ifdef HERMITE_INTEGRATION
int eligible_for_hermite(int i)
{
    if(!(HERMITE_INTEGRATION & (1<<P[i].Type))) {return 0;} // hermite flag said to not include these types
#if defined(DM_FUZZY) || defined(CBE_INTEGRATOR)
    if(P[i].Type==1) {return 0;} // not compatible with these flags for these types
#endif
#if defined(GRAIN_FLUID)
    if((1 << P[i].Type) & (GRAIN_PTYPES)) {return 0;} // not compatible with these flags for these types
#endif
#if defined(SINK_PARTICLES) || defined(GALSF)
    if(particle_time_since_formation_in_physical(i) <= 2*get_particle_timestep_in_physical(i)) {return 0;} // if we were literally born yesterday then let things settle down a bit with the less-accurate, but more-robust regular integration
    /* Accreting sinks stay Hermite-integrated. Falling back to KDK per particle lets the two
       members of a pair use different schemes in the same step, so their mutual forces stop
       being reciprocal and momentum is not conserved. Instead, accretion shifts the Hermite carry
       state along with Pos/Vel (see sinks/sink.cc), so the predictor never works from a stale
       base. Demoting both members together was rejected: demotion shortens the step, a one-way
       ratchet on the hierarchy. */
#endif
#ifdef KETJU_REGULARIZATION
    if(P[i].KetjuIntegrated) {return 0;} /* KETJU particles use MSTAR, not Hermite */
    if(ketju_is_particle_in_region(i)) {return 0;} /* current chain members: KETJU only */
    if(P[i].HermiteHistoryStale) { /* just exited a chain — OldPos/Acc/Jerk are stale; do KDK this step, Hermite picks up next step */
        P[i].HermiteHistoryStale = 0; return 0;
    }
#endif
    return 1;
}

// Initial "prediction" step of Hermite integration, performed after the initial force evaluation 
// Note: the below routines only account for gravitational acceleration - only appropriate for stars or collisionless particles
void do_hermite_prediction(void)
{
    int i; integertime ti_step, tstart=0, tend=0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(ti_step, tstart, tend)
#endif
    for (int i : ActiveParticleList) {
	if(eligible_for_hermite(i)) { /* check if we're actually eligible */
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
		}}} // for (int i : ActiveParticleList)
}

void do_hermite_correction(int final_pass) // corrector step; final_pass: last of the HERMITE_CORRECTOR_ITERATIONS passes
{
    int i; integertime ti_step, tstart=0, tend=0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) private(ti_step, tstart, tend)
#endif
    for (int i : ActiveParticleList) {
	if(eligible_for_hermite(i)){
                if(P[i].Mass > 0) {
                    ti_step = P[i].integertime_step();
                    tstart = P[i].Ti_begstep;    /* beginning of step */
                    tend = P[i].Ti_begstep + ti_step;    /* end of step */
                    double dt_grav = get_gravkick_factor(tstart, tend, i, 0);
                    P[i].Vel = P[i].OldVel + (P[i].Hermite_OldAcc + P[i].GravAccel) * (dt_grav * 0.5) + (P[i].OldJerk - P[i].GravJerk) * (dt_grav * dt_grav / 12);
                    P[i].Pos = P[i].OldPos + (P[i].Vel + P[i].OldVel) * (dt_grav * 0.5) + (P[i].Hermite_OldAcc - P[i].GravAccel) * (dt_grav * dt_grav / 12);
#ifdef STARS_HERMITE_DIRECT_GRAVITY
                    if(final_pass && dt_grav > 0) /* Aarseth (1985) criterion from the step's Hermite interpolant (Makino & Aarseth 1992) */
                    {
                        Vec3<double> da = P[i].Hermite_OldAcc - P[i].GravAccel, j0 = P[i].OldJerk, j1 = P[i].GravJerk;
                        Vec3<double> a3 = (12. * da + 6. * dt_grav * (j0 + j1)) / (dt_grav * dt_grav * dt_grav);
                        Vec3<double> a2 = (-6. * da - dt_grav * (4. * j0 + 2. * j1)) / (dt_grav * dt_grav) + dt_grav * a3; /* at step end */
                        double A1 = P[i].GravAccel.norm(), J1 = j1.norm(), A2 = a2.norm(), A3 = a3.norm(), den = J1 * A3 + A2 * A2;
                        P[i].Hermite_dt_ratio = (den > 0) ? sqrt(STARS_HERMITE_AARSETH_ETA * (A1 * A2 + J1 * J1) / den) / dt_grav : 0;
                    }
#endif
#ifdef PMGRID
                    //Add the long-range kick from the second half-step, if necessary (since we are overwriting the previous kick operations with the Hermite scheme)
                    //Final pass only: an intermediate corrected state is a force-evaluation point and, like the predicted state, carries no PM kick
                    if(final_pass && All.PM_Ti_endstep == All.Ti_Current)	/* need to do long-range kick */
                    {
                        double dt_grav_pm = get_gravkick_factor(All.PM_Ti_begstep + (All.PM_Ti_endstep - All.PM_Ti_begstep)/2, All.PM_Ti_endstep, i, 0);
                        P[i].Vel += P[i].GravPM * dt_grav_pm;
                    }
#endif
		}}} //     for (int i : ActiveParticleList)
}
#endif // HERMITE_INTEGRATION


#ifdef PMGRID
void apply_long_range_kick(integertime tstart, integertime tend)
{
    int i;
    double dt_gravkick = get_gravkick_factor(tstart, tend, -1, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for(i = 0; i < NumPart; i++)
    {
        if(P[i].Mass > 0)
        { /* KETJU members too: the negative half-kicks remove the full chain-self F_N, tree (S F_N) plus mesh ((1-S) F_N) restore it */
            Vec3<double> dvel = P[i].GravPM * dt_gravkick; /* do the kick, only collisionless particles */
            P[i].Vel += dvel;
            P[i].dp += dvel * P[i].Mass;
        }
    }
}
#endif


#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
double PsiDampEnergyCumul = 0; /* cumulative E_psi removed by parabolic damping, physical code energy, this task */
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
double MHDEnergyLedger[MHD_ENERGY_LEDGER_N]; /* cumulative code energy: clip, Powell, Dedner face, Dedner PhiCorr, closure, B^2 dV/2, B.d(VB) */
#endif
#ifdef MERGE_INACTIVE_PARENT_COMPLETES_STEP_WITH_OWN_RATES
int KickTreatsParticleAsActive = 0; /* set by merge_particles_ij around its kick of an inactive parent */
#endif
void do_the_kick(int i, integertime tstart, integertime tend, integertime tcurrent, int mode)
{
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
    rt_diag_kick_mode = mode;
#endif
    Vec3<double> dp; double dt_entr, dt_gravkick, dt_hydrokick;
    double mass_old, mass_pred, mass_new;
    mass_old = mass_pred = mass_new = P[i].Mass;

#ifdef GALSF_RESOLVEDISM_FROZEN_TEST_STARS
    /* FUV-field test ONLY (gated flag, set exclusively in the fuv_*_build Config, never
     * in production): pin the single-star sources so the tree columns — whose column/source walk
     * rides the gravity-tree force loop and therefore needs SELFGRAVITY *on* — can be
     * tested against a static source configuration. Zero the star's accel + velocity so
     * it never drifts; gas is left free. */
    if(P[i].Type == 4)
    {
        for(j = 0; j < 3; j++) {P[i].GravAccel[j] = 0; P[i].Vel[j] = 0;
#ifdef PMGRID
            P[i].GravPM[j] = 0;
#endif
        }
        return;
    }
#endif

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    /* need to do the slightly more complicated update scheme to maintain exact mass conservation */
    if(P[i].Type==0)
    {
        if(CellP[i].dMass != 0) //ent_old = CellP[i].InternalEnergy; for(j=0;j<3;j++) v_old[j] = P[i].Vel[j];
        {
            double dMass=0; // fraction of delta_conserved to couple per kick step (each 'kick' is 1/2-timestep) // double dv[3], v_old[3], dMass, ent_old=0, d_inc = 0.5;
            if(mode != 0) // update the --conserved-- variables of each particle //
            {
                dMass = ((tend - tstart) * unit_integertime_in_physical(i)) * CellP[i].DtMass; if(dMass * CellP[i].dMass < 0) {dMass = 0;} // slope-limit: no opposite reconstruction! //
                if((fabs(dMass) > fabs(CellP[i].dMass))) {dMass = CellP[i].dMass;} // try to get close to what the time-integration scheme would give //
                CellP[i].dMass -= dMass;
            } else {dMass = CellP[i].dMass;}
            if(dMass < -0.99*CellP[i].MassTrue) {dMass = -0.99*CellP[i].MassTrue;} // limiter to prevent madness //

            /* load and update the particle masses : particle mass update here, from hydro fluxes */
            mass_old = CellP[i].MassTrue; mass_pred = P[i].Mass; mass_new = mass_old + dMass; CellP[i].MassTrue = mass_new; // UNITS: remember all time derivatives (DtX, dX) are in -physical- units; as are mass, entropy/internal energy, but -not- velocity //
#ifdef HYDRO_EXPLICITLY_INTEGRATE_VOLUME
            if(mass_old > 0 && mass_new > 0 && CellP[i].Density_ExplicitInt > 0) {CellP[i].Density_ExplicitInt *= mass_new / mass_old;} /* the exchanged mass changes the density at fixed volume; -rho div(v) is applied below */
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
#ifdef MERGE_INACTIVE_PARENT_COMPLETES_STEP_WITH_OWN_RATES
    if(TimeBinActive[P[i].TimeBin] || KickTreatsParticleAsActive) /* the merge kicks an inactive parent back to the current time */
#else
    if(TimeBinActive[P[i].TimeBin])
#endif
    {
        /* get the timestep (physical units for dt_entr and dt_hydrokick) */
        dt_entr = dt_hydrokick = (tend - tstart) * unit_integertime_in_physical(i);
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
        double tk_u0 = (P[i].Type == 0) ? CellP[i].InternalEnergy : 0, tk_h = 0, tk_floor = 0; Vec3<double> tk_v0 = P[i].Vel / All.cf_atime; /* kick energy split (test output) */
#endif
        dt_gravkick = get_gravkick_factor(tstart, tend, i, 0);
        
        if(P[i].Type==0)
        {
            Vec3<double> grav_acc; double dEnt_Gravity = 0;
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
            double rt_diag_u0 = CellP[i].InternalEnergy;
#endif
            grav_acc = P[i].GravAccel * All.cf_a2inv;
#ifdef PMGRID
            grav_acc += P[i].GravPM * All.cf_a2inv;
#endif

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            /* calculate the contribution to the energy change from the mass fluxes in the gravitation field */
            dEnt_Gravity += dot(CellP[i].GravWorkTerm, grav_acc) * All.cf_atime * dt_hydrokick;
#endif
            double du_tot = CellP[i].DtInternalEnergy * dt_hydrokick + dEnt_Gravity;
#ifdef HYDRO_KICK_TOTAL_ENERGY_EXACT
            {Vec3<double> v_phys = P[i].Vel / All.cf_atime, a_h = CellP[i].HydroAccel; /* u takes the exact complement of the hydro velocity kick, applied before gravity */
             du_tot += dot(CellP[i].HydroVelRef - v_phys, a_h) * dt_hydrokick - 0.5 * a_h.norm_sq() * dt_hydrokick * dt_hydrokick;}
#endif
#if defined(TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC) && defined(MAGNETIC)
            test_powell_work_add(CellP[i].TestPowellMomRate * dt_hydrokick, CellP[i].TestPowellEgyRate * dt_hydrokick);
#endif
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
            tk_h = P[i].Mass * du_tot + 0.5 * P[i].Mass * ((tk_v0 + CellP[i].HydroAccel * dt_hydrokick).norm_sq() - tk_v0.norm_sq());
#endif
#if defined(MHD_RESCALE_B_TO_BOOKED_MAGNETIC_ENERGY) && defined(MAGNETIC) && !defined(HYDRO_SPH) && !defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME)
            { /* rescale |VB| so the cell E_B after this kick equals the E_B the u equation booked (kernel-volume changes then move no energy) */
                double rho_over_m = (CellP[i].Density > 0) ? CellP[i].Density / P[i].Mass : 0; /* physical E_B = |VB_code|^2 (rho/m)_code / (2a) */
                Vec3<double> dVB = CellP[i].DtB * (dt_hydrokick / All.cf_atime), VB_new = CellP[i].B + dVB;
                double eb_new = 0.5 * VB_new.norm_sq() * rho_over_m / All.cf_atime;
                double eb_target = CellP[i].EB_last + CellP[i].DtEB_booked * dt_hydrokick;
                if(CellP[i].EB_last >= 0 && eb_target > 0 && eb_new > 0) {CellP[i].B = VB_new * sqrt(eb_target / eb_new) - dVB; CellP[i].EB_last = eb_target;}
                else {CellP[i].EB_last = eb_new;}
            }
#endif
#if defined(MHD_CONSERVE_ENERGY_ON_KERNEL_VOLUME_CHANGE) && defined(MAGNETIC) && !defined(HYDRO_SPH) && !defined(MHD_ALTERNATIVE_LEAPFROG_SCHEME)
            { /* charge u with the actual E_B change (kernel volume since last kick + this kick's dVB) minus what the u equation booked */
                double rho_over_m = (CellP[i].Density > 0) ? CellP[i].Density / P[i].Mass : 0; /* physical E_B = |VB_code|^2 (rho/m)_code / (2a) */
                Vec3<double> VB_new = CellP[i].B + CellP[i].DtB * (dt_hydrokick / All.cf_atime);
                double eb_new = 0.5 * VB_new.norm_sq() * rho_over_m / All.cf_atime;
                if(CellP[i].EB_last >= 0) {du_tot -= (eb_new - CellP[i].EB_last - CellP[i].DtEB_booked * dt_hydrokick) / P[i].Mass;}
                CellP[i].EB_last = eb_new;
            }
#endif
#if defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
            if((mode == 1) && (du_tot != 0) && (dt_hydrokick > 0)) { /* if about to consider second-halfstep kick (just after hydro), decide if we need to split this particular cell on this particular timestep, since this un-split solver can lead to energy conservation problems if the mechanical heating is much larger than cooling */
                CellP[i].CoolingIsOperatorSplitThisTimestep=1; /* default to assume split */
                double DtInternalEnergyEffCGS = (UNIT_SPECEGY_IN_CGS/UNIT_TIME_IN_CGS) * (PROTONMASS_CGS/HYDROGEN_MASSFRAC) * (du_tot/dt_hydrokick), DtInternalEnergyReference = 1.e-23*CellP[i].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS; /* define the effective work term in cgs and a reference typical cooling time */
                if(DtInternalEnergyEffCGS < DtInternalEnergyReference) {CellP[i].CoolingIsOperatorSplitThisTimestep=0;} /* cooling is fast compared to the hydro work term, or the hydro term is negative [cooling], so un-split the operation */
            }
            if(CellP[i].CoolingIsOperatorSplitThisTimestep==0) {du_tot=0;} /* cooling in unsplit, so zero contribution here */
#endif
            double dEnt = CellP[i].InternalEnergy + du_tot;
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
            double u_ledger_target = dEnt;
#if defined(MAGNETIC) && !defined(HYDRO_SPH)
            for(int kl=0;kl<5;kl++) {MHDEnergyLedger[kl+1] += CellP[i].DtE_MHDLedger[kl] * dt_hydrokick;}
#endif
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
#ifdef FREEZE_HYDRO_FULL
            do_entropy = 0; /* frozen gas: no adiabatic compression term */
#endif
            // note that for the Zeldovich problem, either the gravity or kinetic energy switch is sufficient for good resolution;
            //  both are not needed. we find slightly cleaner results on that test keeping the gravity and removing the KE switch
            
            // also check for flows which are totally dominated by the adiabatic component of their temperature evolution //
            // double mach = fabs(CellP[i].MaxSignalVel/CellP[i].effective_soundspeed() - 2.0); //
            // if(mach < 1.1) {do_entropy=1;} // (actually, this switch tends to do more harm than good!) //
            //do_entropy = 0; // seems unstable in tests like interacting blastwaves... //
            if(do_entropy)
            {
                /* use the pure-SPH entropy equation, which is exact up to the mass flux, for adiabatic flows */
                CellP[i].DtInternalEnergy = -(CellP[i].Pressure/CellP[i].Density) * P[i].Particle_DivVel*All.cf_a2inv;
#ifdef MAGNETIC
                CellP[i].DtB = CellP[i].B * ((1./3.) * All.cf_atime * P[i].Particle_DivVel*All.cf_a2inv);
#ifdef DIVBCLEANING_DEDNER
                CellP[i].DtPhi = (1./3.) * (CellP[i].Phi*All.cf_a3inv) * P[i].Particle_DivVel*All.cf_a2inv; // cf_a3inv from mass-based phi-fluxes
#endif
#endif
                if(All.ComovingIntegrationOn) {CellP[i].DtInternalEnergy -= 3*(CellP[i].gamma_eos_value()-1) * CellP[i].InternalEnergyPred * All.cf_hubble_a;}
                dEnt = CellP[i].InternalEnergy + CellP[i].DtInternalEnergy * dt_hydrokick; /* gravity term not included here, as it makes this unstable */
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                CellP[i].dMass = CellP[i].DtMass = 0;
#endif
            }
#endif // closes ENERGY_ENTROPY_SWITCH_IS_ACTIVE
            
#if defined(HYDRO_EXPLICITLY_INTEGRATE_VOLUME) && !defined(FREEZE_HYDRO_FULL) /* frozen gas keeps its density */
            CellP[i].Density_ExplicitInt *= exp(-DMIN(1.5,DMAX(-1.5,P[i].Particle_DivVel*All.cf_a2inv * dt_hydrokick))); /*!< explicitly integrated volume/density variable to be used if integrating the SPH-like form of the continuity directly */
            if(CellP[i].KernelDensityForVolumeRelaxation > 0 && isfinite(CellP[i].KernelDensityForVolumeRelaxation)) {double drho2 = CellP[i].Gradients.Density.norm_sq(); /* the evolved density evolves back to the explicit density on a relaxation time of order the sound-crossing or tension wave-crossing time across the density gradient length */
                if(drho2>0 && CellP[i].Density_ExplicitInt>0 && CellP[i].Density>0) {
                    double Lgrad = CellP[i].Density / sqrt(drho2); Lgrad=DMAX(Lgrad,P[i].KernelRadius); double cs_eff_forrestoringforce=CellP[i].effective_soundspeed(); /* gradient scale length and sound speed */
#if defined(EOS_ELASTIC)
                    {double mu_shear = All.Tillotson_EOS_params[elastic_material_row(CellP[i].CompositionType)][10];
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
            u_floor = lowest_valid_internal_energy(CellP[i].CompositionType, rho_eos);}
#endif
#ifdef RADTRANSFER /* block here to deal with tricky cases where radiation energy density is -much- larger than thermal, re-distribute the energy that would have taken us negative in gas back into radiation */
            int kfreq; double erad_tot=0,emin=0,enew=0,demin=0,dErad=0,rsol_fac=C_LIGHT_CODE_REDUCED/C_LIGHT_CODE;  for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {erad_tot+=CellP[i].Rad_E_gamma[kfreq];}
            if(erad_tot > 0) // do some checks if this helps or hurts (identical setup in predict) - seems relatively ok for now, in new form
            {
                demin=DMAX(0.025*CellP[i].InternalEnergy, u_floor); emin=0.025*(erad_tot/rsol_fac + CellP[i].InternalEnergy*P[i].Mass); enew=DMAX(erad_tot/rsol_fac + dEnt*P[i].Mass, emin);
                if(enew > erad_tot/rsol_fac + dEnt*P[i].Mass) {dEnt=(enew - erad_tot/rsol_fac) / P[i].Mass;} /* only where the floor binds: recomputing dEnt from enew keeps about 1e-16 of the radiation energy/(c_r/c) as its error */ if(dEnt < demin) {dErad=rsol_fac*(dEnt-demin); dEnt=demin;}
                if(dErad<-0.975*erad_tot) {dErad=-0.975*erad_tot;} CellP[i].InternalEnergy = dEnt; for(kfreq=0;kfreq<N_RT_FREQ_BINS;kfreq++) {CellP[i].Rad_E_gamma[kfreq] *= 1 + dErad/erad_tot;}
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
                rt_diag_sc(RT_DIAG_SC_KICK_DERAD, dErad);
#endif
            } else {
                CellP[i].InternalEnergy = internal_energy_positivity_catch(CellP[i].InternalEnergy, dEnt, u_floor);
            }
#else
            CellP[i].InternalEnergy = internal_energy_positivity_catch(CellP[i].InternalEnergy, dEnt, u_floor);
#endif
            CellP[i].enforce_temperature_floor(); /* if we've fallen below the minimum temperature, force the 'floor' */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
            if(CellP[i].InternalEnergy != dEnt) {pairflux_note_kick_floor((CellP[i].InternalEnergy - dEnt) * P[i].Mass);} /* diagnostic */
#endif
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
            tk_floor = (CellP[i].InternalEnergy - dEnt) * P[i].Mass;
#endif
#if defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
            {double de_floor = (CellP[i].InternalEnergy - dEnt) * P[i].Mass; if(de_floor != 0) { /* ledger: energy the 0.5u limiter and the floor add */
                #pragma omp atomic
                CumulKickFloorEnergy += de_floor;}}
#endif
#ifdef TEST_KICK_FLOOR_DUMP
            {double de_fl = (CellP[i].InternalEnergy - dEnt) * P[i].Mass; if(fabs(de_fl) > TEST_KICK_FLOOR_DUMP) { /* one line per floor event above the threshold */
                printf("TEST_KICK_FLOOR_DUMP kick step %lld t %.10e ID %llu mode %d bin %d dt %.6e u_new %.6e dEnt %.6e du_tot %.6e du_rate %.6e m %.6e ah %.6e vsig %.6e h %.6e dE %.6e\n", (long long) All.NumCurrentTiStep, All.Time,
                       (unsigned long long) P[i].ID, mode, (int) P[i].TimeBin, dt_hydrokick, (double) CellP[i].InternalEnergy, dEnt, du_tot, CellP[i].DtInternalEnergy * dt_hydrokick, (double) P[i].Mass,
                       sqrt((double) CellP[i].HydroAccel.norm_sq()), (double) CellP[i].MaxSignalVel, (double) P[i].KernelRadius, de_fl);}}
#endif
#if defined(MAGNETIC) && defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
            #pragma omp atomic
            CumulMHDNumEnergy += CellP[i].DtEnergyMHDNum * dt_hydrokick; /* ledger: hydro/MHD energy rate over the dt this kick applies */
#endif
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
            rt_diag_sc(RT_DIAG_SC_KICK_DU, (CellP[i].InternalEnergy - rt_diag_u0) * P[i].Mass);
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
            MHDEnergyLedger[0] += (CellP[i].InternalEnergy - u_ledger_target) * P[i].Mass;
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
            /* Apply tree gravity to ALL particles (including KETJU-integrated ones).
             * KETJU's integrate_region() calls do_negative_halfstep_kick() before AND
             * after MSTAR to cancel the chain-self contribution of the tree kicks.
             * Skipping the tree kick here would leave those cancellations uncompensated,
             * producing a spurious -chain_self*dt/2 - chain_self_end*dt/2 velocity drift
             * that pulls chain members apart and unbinds nominally circular binaries. */
            dp += P[i].GravAccel * (mass_pred * dt_gravkick);
        }
#ifdef FREEZE_HYDRO_FULL
        if(P[i].Type==0) /* frozen gas keeps its velocity: no force is applied, the radiation force's momentum is recorded */
        {
#ifdef RT_RAD_PRESSURE_OUTPUT
            CellP[i].FrozenRadMom_Force += CellP[i].Rad_Accel * (mass_pred * All.cf_atime * dt_hydrokick);
#endif
            dp = {};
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
#ifdef HERMITE_SYMMETRIC_TIMESTEP_ACTIVE
                P[i].dt_crit_prev = P[i].dt_crit_last; // criterion at the start of this step, for the next step choice
#endif
            }
        }
#endif
        P[i].Vel += dp * (1.0 / mass_new); /* correctly accounts for mass change if its allowed */
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
        {double tk_tot = 0.5 * P[i].Mass * ((P[i].Vel / All.cf_atime).norm_sq() - tk_v0.norm_sq()) + ((P[i].Type == 0) ? P[i].Mass * (CellP[i].InternalEnergy - tk_u0) : 0);
         test_kick_energy_split_add(P[i].Type == 0, tk_h, tk_floor, tk_tot);}
#endif

#ifdef DILATION_FOR_STELLAR_KINEMATICS_ONLY
        double a_fac = return_timestep_dilation_factor(i,0);
        if(a_fac > 1.) {
            double cfac = dt_gravkick * (1. - 1./a_fac);
            P[i].Vel += P[i].acc_of_nearest_special * cfac; /* add back in the mean kick of the surrounding stuff to dilate only the local dynamics */
        }
#endif

 
        /* check for reflecting or outflow or otherwise special boundaries: if so, do the reflection/boundary! */
        apply_special_boundary_conditions(i,mass_new,1,All.Ti_Current);
        if(P[i].Mass <= 0 || !isfinite(P[i].Mass)) {return;} /* exit if we have zero'd the particle mass, to avoid errors with dividing by zero */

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
                CellP[i].InternalEnergyPred = CellP[i].InternalEnergy; //ent_old + CellP[i].DtInternalEnergy * dt_entr;
#ifdef HYDRO_EXPLICITLY_INTEGRATE_VOLUME
                CellP[i].Density = CellP[i].Density_ExplicitInt; /*!< explicitly integrated volume/density variable to be used if integrating the SPH-like form of the continuity directly */
#endif
            }
        }
        
        /* set the momentum shift so we know how to move the tree! */
        P[i].dp += dp;
#ifdef DM_FUZZY
        do_dm_fuzzy_drift_kick(i, dt_entr, 0); /* kicks for fuzzy-dm integration */
#endif
#ifdef CBE_INTEGRATOR
        do_cbe_drift_kick(i, dt_entr); /* kicks for cbe integration of phase-space distribution function */
#endif
        
    } // if(TimeBinActive[P[i].TimeBin]) //
}


void set_predicted_quantities_for_extra_physics(int i)
{
    if(P[i].Type == 0 && P[i].Mass > 0)
    {
        int k, kf; k=0, kf=0;
#if defined(MAGNETIC)
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
        CellP[i].PsiZPred = CellP[i].PsiZ;
#endif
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
        
#if defined(RT_EVOLVE_ENERGY)
        for(kf=0;kf<N_RT_FREQ_BINS;kf++)
        {
            CellP[i].Rad_E_gamma_Pred[kf] = CellP[i].Rad_E_gamma[kf];
#if defined(RT_EVOLVE_FLUX)
            CellP[i].Rad_Flux_Pred[kf] = CellP[i].Rad_Flux[kf];
#endif
        }
        rt_eddington_update_calculation(i, CellP);
#endif
#ifdef RT_EVOLVE_INTENSITIES
        for(kf=0;kf<N_RT_FREQ_BINS;kf++) {for(k=0;k<N_RT_INTENSITY_BINS;k++) {CellP[i].Rad_Intensity_Pred[kf][k] = CellP[i].Rad_Intensity[kf][k];}}
#endif

#ifdef EOS_ELASTIC
        CellP[i].Elastic_Stress_Tensor_Pred = CellP[i].Elastic_Stress_Tensor;
#endif
        
        set_eos_pressure(i, P, CellP);
    }
}



void do_kick_for_extra_physics(int i, integertime tstart, integertime tend, double dt_entr)
{
    int j; j=0;
#ifdef MAGNETIC
#ifndef MHD_ALTERNATIVE_LEAPFROG_SCHEME
    double BphysVolphys_to_BcodeVolCode = 1 / All.cf_atime;
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
    MHDEnergyLedger[6] += dot(CellP[i].Bfield() * All.cf_a2inv, CellP[i].DtB) * dt_entr;
    double eb_ledger_now = (CellP[i].Density > 0) ? 0.5 * CellP[i].B.norm_sq() * CellP[i].Density / P[i].Mass : 0; /* non-cosmological test only */
    if(CellP[i].LedgerEB >= 0) {MHDEnergyLedger[7] += eb_ledger_now - CellP[i].LedgerEB;}
#endif
    CellP[i].B += CellP[i].DtB * (dt_entr * BphysVolphys_to_BcodeVolCode); // fluxes are always physical, convert to code units //
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
    { /* hyperbolic update, then parabolic damping; damped E_psi goes to heat unless _NO_DAMPING_HEAT */
        CellP[i].PsiZ += sqrt(All.cf_atime) * CellP[i].DtPsiZ * dt_entr;
        double ch = Get_Gas_CleaningSpeed(i), h = 1.2 * P[i].Get_Particle_Size() * All.cf_atime; /* TP12 h = 1.2 (m/rho)^(1/d) */
        if(ch > 0 && h > 0 && dt_entr > 0)
        {
            double z0 = CellP[i].PsiZ; CellP[i].PsiZ *= exp(-dt_entr * DIVBCLEANING_CONSERVATIVE_SIGMA * ch / h);
            double dE_damp = 0.5 * (z0*z0 - CellP[i].PsiZ*CellP[i].PsiZ) / All.cf_atime;
            PsiDampEnergyCumul += dE_damp;
#ifndef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH_NO_DAMPING_HEAT
            if(P[i].Mass > 0) {CellP[i].InternalEnergy += dE_damp / P[i].Mass;}
#endif
        }
    }
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
    CellP[i].LedgerEB = (CellP[i].Density > 0) ? 0.5 * CellP[i].B.norm_sq() * CellP[i].Density / P[i].Mass : 0;
    MHDEnergyLedger[8] += CellP[i].LedgerEB - eb_ledger_now;
#endif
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
    CosmicRay_Update_DriftKick(i,dt_entr,0,P,CellP); /* once per hydro step, also under TRANSPORT_SUBCYCLE (the sub-steps do not recompute CR fluxes) */
#endif

#ifdef RADTRANSFER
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

    
    
/* Reflecting and outflow faces of the box. A reflecting face mirrors the particle's state through it: the position is folded
   back into the box (with both faces of an axis reflecting, through as many crossings as the step carried it), and on an odd
   number of crossings the normal components of its velocity, its finite-volume mesh velocity and its radiation and cosmic-ray
   fluxes change sign; a particle, or its image, exactly on a face crosses it once more only when moving out. An image within
   1e-8 of the box length of a reflecting face is set a small random distance off it, so particles cannot sit on the face or on
   each other; the draw is keyed on the particle's identity and the target time. An outflow face removes the particle if its
   path crossed that face, before or after a reflection. mass_for_dp is the caller's (the kick passes the mass it has just
   assigned, the drift the particle's current mass); only the kick (mode 1) books the momentum change. */
void apply_special_boundary_conditions(int i, double mass_for_dp, int mode, integertime ti_target)
{
#if BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE
    static constexpr uint64_t SPECIAL_BOUNDARY_RNG_SALT = gizmo_loop_rng_salt("special_boundary");
    double box_upper[3]; int j;
    box_upper[0]=boxSize_X; box_upper[1]=boxSize_Y; box_upper[2]=boxSize_Z;
    for(j=0; j<3; j++)
    {
        const double L = box_upper[j], x0 = P[i].Pos[j];
        int lower_hit = (x0 <= 0), upper_hit = (x0 >= L); /* the faces the step's path crossed */
        if(!lower_hit && !upper_hit) {continue;}
        const int r = special_boundary_condition_xyz_def_reflect[j], o = special_boundary_condition_xyz_def_outflow[j];
        const int reflect_lower = (r == 0 || r == -1), reflect_upper = (r == 0 || r == 1);
        if((lower_hit && reflect_lower) || (upper_hit && reflect_upper))
        {
            double x; long long crossings;
            if(x0 == 0 || x0 == L) {x = x0; crossings = 0;}
            else if(reflect_lower && reflect_upper)
            {
                const double n = floor(x0 / L);
                if(!(fabs(n) < 9.e15)) {x = (x0 < 0) ? 0 : L; crossings = 0;} /* no finite path: put it on the face it left by */
                else
                {
                    crossings = (long long) fabs(n);
                    const double y = DMIN(DMAX(x0 - n * L, 0.), L); /* the position within its image cell */
                    x = (crossings & 1) ? L - y : y;
                    if(crossings >= 2) {lower_hit = upper_hit = 1;}
                }
            }
            else if(lower_hit) {x = -x0; crossings = 1; if(x >= L) {upper_hit = 1;}}
            else {x = 2 * L - x0; crossings = 1; if(x <= 0) {lower_hit = 1;}}
            const double v_image = (crossings & 1) ? -P[i].Vel[j] : P[i].Vel[j]; /* an image exactly on a face crosses it once more if moving out through it */
            if((x == 0 && reflect_lower && v_image < 0) || (x == L && reflect_upper && v_image > 0)) {crossings++;}
            if(x <= 0) {lower_hit = 1;}
            if(x >= L) {upper_hit = 1;}
            if(crossings & 1)
            {
                const double vel_before = P[i].Vel[j];
                P[i].Vel[j] = -P[i].Vel[j];
                if(mode==1) {P[i].dp[j] += (P[i].Vel[j] - vel_before) * mass_for_dp;}
                if(P[i].Type==0)
                {
                    CellP[i].VelPred[j]=P[i].Vel[j]; CellP[i].HydroAccel[j]=0;
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
                    CellP[i].PairFluxSumMom[j] = 0; /* the boundary replaces this momentum component */
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    CellP[i].ParticleVel[j] = -CellP[i].ParticleVel[j];
#endif
#ifdef RT_EVOLVE_FLUX
                    for(int kf=0;kf<N_RT_FREQ_BINS;kf++) {CellP[i].Rad_Flux[kf][j]=-CellP[i].Rad_Flux[kf][j]; CellP[i].Rad_Flux_Pred[kf][j]=CellP[i].Rad_Flux[kf][j];}
#endif
#ifdef COSMIC_RAY_FLUID
                    for(int kf=0;kf<N_CR_PARTICLE_BINS;kf++) {CellP[i].CosmicRayFlux[kf][j]=-CellP[i].CosmicRayFlux[kf][j]; CellP[i].CosmicRayFluxPred[kf][j]=CellP[i].CosmicRayFlux[kf][j];}
#endif
                }
            }
            const double wall_gap = 1.e-8 * L;
            if((reflect_lower && x < wall_gap) || (reflect_upper && L - x < wall_gap))
            {
                const int face = (reflect_lower && x < wall_gap) ? 0 : 1;
                const double offset = wall_gap * (0.5 + gizmo_gpu_rand_double(gizmo_rng_particle_identity((uint64_t) P[i].ID, (uint64_t) P[i].ID_child_number, (uint64_t) P[i].ID_generation), gizmo_rng_event_counter(SPECIAL_BOUNDARY_RNG_SALT, (uint64_t) ti_target, (uint64_t) (6*crossings + 2*j + face))));
                x = (face == 0) ? offset : L - offset;
            }
            P[i].Pos[j] = x;
#ifdef GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION
            if(lower_hit && reflect_lower) {P[i].Pos[j]+=3.e-3*boxSize_X; P[i].Vel[j] += 0.1;} /* special because of our wierd boundary condition for this problem, sorry to have so many hacks for this! */
#endif
        }
        const int outflow_lower = (o == 0 || o == -1), outflow_upper = (o == 0 || o == 1);
        if((lower_hit && outflow_lower) || (upper_hit && outflow_upper))
        {
            ESTEP_BOOK(EBK_OUTFLOW, -estep_cell_energy(i)); /* energy leaving through the outflow boundary */
            ESTEP_BOOK(EBK_OUTFLOW_POT, -estep_cell_pot_energy(i)); /* and its potential energy: first order in Phi's staleness; the other cells' half leaves E_pot at the next gravity call */
            mbary_book_outflow(i);
            P[i].Mass=0; if(P[i].Type==0) {CellP[i].Mass=0;} if(mode==1) {P[i].dp[0]=P[i].dp[1]=P[i].dp[2]=0;}
#pragma omp atomic write
            TreeMomentsStaleFlag=1; /* reached from the OpenMP-parallel drift; every thread writes the same value, but keep it a defined write */
        }
    }
#else
    (void)i; (void)mass_for_dp; (void)mode; (void)ti_target;
#endif
    return;
}
