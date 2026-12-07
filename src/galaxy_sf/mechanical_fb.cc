#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/wakeup_sidecar.h"
#include "../mesh/gpu_neighbor_list.h"   /* gizmo_motion_bound_raise */
#include "../system/gpu_particles_arena.h"
#include <vector>
#include "../mesh/kernel.h"
#include "mechanical_fb_types.h"  /* provides struct MechFBGasDelta */
#include "mechanical_fb_cell_energy.h" /* the thermal energy of one deposit into one cell */
#include "galsf_gpu_decls.h"      /* mechfb_{alloc,free,run_iterative,fill_call_scalars} prototypes */
#include "single_star_checks.h"
#include "stellar_solar_abundances.h" /* STELLAR_EXTRA_NELEM */

/* Routines for mechanical feedback/enrichment models: stellar winds, supernovae, etc
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifdef GALSF_FB_MECHANICAL

int addFB_evaluate_active_check(int i, int fb_loop_iteration);
int addFB_evaluate_active_check(int i, int fb_loop_iteration)
{
    if(P[i].Type <= 1) {return 0;} // note quantities used here must -not- change in the loop [hence not using mass here], b/c can change offsets for return from different processors, giving a negative mass and undefined behaviors
    if(P[i].KernelRadius <= 0) {return 0;}
    if(P[i].NumNgb <= 0) {return 0;}
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(P[i].Type == 5 && !P[i].do_gas_search_this_timestep) {return 0;}
#endif
    if(P[i].SNe_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==0) {return 1;}}
#ifdef GALSF_FB_MASS_RETURN_EVENTS
    if(P[i].MassReturn_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==1) {return 1;}}
#ifdef GALSF_FB_FIRE_RPROCESS
    if(P[i].RProcessEvent_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==2) {return 1;}}
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    if(P[i].AgeDeposition_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==3) {return 1;}}
#endif
#endif
#if defined(SINGLE_STAR_FB_WINDS) && defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
    if(P[i].wind_mode != 2 || P[i].ProtoStellarStage != 5) {return 0;}
#endif
    return 0;
}


void determine_where_SNe_occur(void)
{
    if(All.Time<=0) return;
    double npossible,nhosttotal,ntotal,ptotal,dtmean,rmean;
    npossible=nhosttotal=ntotal=ptotal=dtmean=rmean=0;
    double mpi_npossible,mpi_nhosttotal,mpi_ntotal,mpi_ptotal,mpi_dtmean,mpi_rmean;
    mpi_npossible=mpi_nhosttotal=mpi_ntotal=mpi_ptotal=mpi_dtmean=mpi_rmean=0;
    /* every particle's events depend only on that particle (its random numbers are keyed on the particle and the
       timestep), so the loop runs on all threads when there are enough active particles; only the six log-file sums are shared */
    const long n_act = (long) ActiveParticleList.size();
    const int *act = ActiveParticleList.data();
    const int threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_act);
#ifdef _OPENMP
    const int sn_chunk = gizmo_omp_particle_chunk((long long) n_act);
#pragma omp parallel for schedule(dynamic, sn_chunk) if(threaded) reduction(+:npossible,nhosttotal,ntotal,ptotal,dtmean,rmean)
#endif
    for(long k = 0; k < n_act; k++)
    {
        const int i = act[k]; double dt, star_age;
        P[i].SNe_ThisTimeStep=0;
#ifdef GALSF_FB_MASS_RETURN_EVENTS
        P[i].MassReturn_ThisTimeStep=0;
#ifdef GALSF_FB_FIRE_RPROCESS
        P[i].RProcessEvent_ThisTimeStep=0;
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
        P[i].AgeDeposition_ThisTimeStep=0;
#endif
#endif
    

#if defined(SINGLE_STAR_SINK_DYNAMICS)
        if(P[i].Type == 0) {continue;} // any non-gas type is eligible to be a 'star' here
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
        if(P[i].Type == 5)
        {   // single sink type, for type 5
            if((P[i].ProtoStellarStage != 5) && (P[i].ProtoStellarStage != 6)) {continue;} // only MS or SN-tagged particles eligible to have winds or SN in this routine
        } else { // stellar population type allowed here
            if(!is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn)) {continue;} // stellar-candidate type (see proto.h)
        }
#endif
#else
        if(!is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn)) {continue;} // stellar-candidate type (see proto.h)
#endif
        if(P[i].Mass<=0) {continue;}
        dt = get_particle_feedback_timestep_in_physical(i, P);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
        if(P[i].Type == 5) {dt = P[i].dt_since_last_gas_search;}
#endif
        if(dt<=0) {continue;} // no time, no events
        star_age = evaluate_stellar_age_Gyr(i);
        if(star_age<=0) {continue;} // unphysical age, no events
        // now use a calculation of mechanical event rates to determine where/when the events actually occur //
        npossible++;
        double RSNe = mechanical_fb_calculate_eventrates(i,dt);
        rmean += RSNe; ptotal += RSNe * (P[i].Mass*UNIT_MASS_IN_SOLAR) * (dt*UNIT_TIME_IN_MYR);
#ifdef GALSF_SFR_IMF_SAMPLING
        if(P[i].Type<5) {if(P[i].IMF_NumMassiveStars>0) {P[i].IMF_NumMassiveStars=DMAX(0,P[i].IMF_NumMassiveStars-P[i].SNe_ThisTimeStep);}} // lose an O-star for every SNe //
#endif
        if(P[i].SNe_ThisTimeStep>0) {ntotal+=P[i].SNe_ThisTimeStep; nhosttotal++;}
        dtmean += dt;
    } // for each active particle //

    /* The six log-file diagnostics are independent sums to rank 0, so they ride
     * one six-element reduction rather than six single-value ones: same values,
     * one collective latency instead of six. This routine runs on every step
     * that has any feedback-eligible particle, so the five saved collectives
     * are five fewer places for rank skew to be absorbed. */
    const double loc_fb_diag[6] = {dtmean, rmean, ptotal, nhosttotal, ntotal, npossible};
    double glob_fb_diag[6] = {0,0,0,0,0,0};
    MPI_Reduce(loc_fb_diag, glob_fb_diag, 6, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    mpi_dtmean = glob_fb_diag[0]; mpi_rmean = glob_fb_diag[1]; mpi_ptotal = glob_fb_diag[2];
    mpi_nhosttotal = glob_fb_diag[3]; mpi_ntotal = glob_fb_diag[4]; mpi_npossible = glob_fb_diag[5];

    if(ThisTask == 0)
    {
        if(mpi_ntotal > 0 && mpi_nhosttotal > 0 && mpi_dtmean > 0)
        if(mpi_npossible>0)
        {
            mpi_dtmean /= mpi_npossible; mpi_rmean /= mpi_npossible;
            fprintf(FdSNeFBLogFile, "%.16g %g %g %g %g %g %g \n", All.Time,mpi_npossible,mpi_nhosttotal,mpi_ntotal,mpi_ptotal,mpi_dtmean,mpi_rmean); fflush(FdSNeFBLogFile);
        }
        if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) {fflush(FdSNeFBLogFile);}
    } // if(ThisTask == 0) //

} // void determine_where_SNe_occur() //



/* this is a temporary structure for quantities used ONLY in the loops below,
 for example for ensuring conservation if there are many overlapping events.
 Struct type MechFBGasDelta is defined in mechanical_fb_functions.h so the
 GPU port can share the exact layout. */
static struct MechFBGasDelta *LocalGasMechFBInfoTemp;






/* subroutine to check for total kinetic energy change and thermal energy change after integrating the effects of all SNe over all cells, and coupling this to particles,  */
void verify_and_assign_local_mechfb_integrals(void)
{
    int *touched_ptr = NULL;
    int n_touched = 0;
    const int have_compact = mechfb_take_touched_local_gas(&touched_ptr, &n_touched);
    if(have_compact && n_touched == 0) {return;}

    /* Shared per-cell drain body (used by both the O(N_touched) compact path and the
     * zero-allocation ascending fallback scan when the tracker overflows or could not
     * allocate). Returns 1 if cell j was kicked and needs its motion bound raised. */
    auto drain_one_cell = [&](int j) -> int {
        if(j < 0 || j >= N_gas) {return 0;}
        if(LocalGasMechFBInfoTemp[j].N_injected <= 0) {return 0;} /* all mechanisms deposit non-zero mass, so skip if this is not >0*/
        int kicked_cell = 0;
        if(P[j].Type==0 && P[j].Mass>0)
        {
            kicked_cell = 1;
            int k;
#if defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK) && defined(RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB)
            FBHydroRedoReceivers++; /* any deposit (SN, Ia, wind, AGB) repeats the hydro pass */
#elif defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK)
            if(LocalGasMechFBInfoTemp[j].N_injected_sn > 0) {FBHydroRedoReceivers++;} /* SN and Ia only */
#endif
            const Vec3<MyDouble> vel_before_deposit = P[j].Vel;
#ifdef TEST_KICK_FLOOR_DUMP
            const double test_dump_energy_before = P[j].Mass * (CellP[j].InternalEnergy + 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv);
#endif
            double m0=P[j].Mass, dm=LocalGasMechFBInfoTemp[j].m_injected; P[j].Mass += dm; /* update mass */ if(P[j].Type==0) {CellP[j].Mass = P[j].Mass;}
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
            ledger_add(LEDGER_M_FB_TO_GAS, dm); ledger_add(LEDGER_MZ_FB_TO_GAS, LocalGasMechFBInfoTemp[j].Z_injected[0]);
#ifdef LEDGER_SLOTS
            for(k=0;k<NUM_METAL_SPECIES;k++) {ledger_add_slot(LEDGER_SLOT_TO_GAS, k, LocalGasMechFBInfoTemp[j].Z_injected[k]);}
#endif
#endif
#ifdef GALSF_RESOLVEDISM_IA_COMPANION_SHARE
            single_star_ia_conversion_book(LocalGasMechFBInfoTemp[j].Z_ia_conv, LocalGasMechFBInfoTemp[j].N_ia_clamped);
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            m0=CellP[j].MassTrue; CellP[j].MassTrue += dm; /* update conserved mass */
#endif
            double mf=m0+dm; /* save for below */
#if defined(TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS) && defined(METALS)
            double Z_before[NUM_METAL_SPECIES]; for(k=0;k<NUM_METAL_SPECIES;k++) {Z_before[k]=P[j].Metallicity[k];}
#endif
            for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = (m0/mf)*P[j].Metallicity[k] + (1./mf)*LocalGasMechFBInfoTemp[j].Z_injected[k];} /* update metallicity */
#if defined(TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS) && defined(METALS)
            single_star_check_receiver(j, m0, mf, Z_before, LocalGasMechFBInfoTemp[j].Z_injected);
#endif
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(METALS)
            /* a slot the blend's round-off left below zero (a Type Ia converting the cell whole) is set to zero and the amount booked
               as deposited; a metal element's amount also goes to total Z (slot 0). Helium and the tracer slots: the slot only */
            for(k=1;k<NUM_METAL_SPECIES;k++)
            {
                double x_neg=P[j].Metallicity[k]; if(x_neg >= 0) {continue;}
                int is_metal_element = (k >= 2 && k <= NUM_LIVE_ELEMENT_SPECIES);
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                if(k >= METALS_EXTRA_PASSIVE_SPECIES_OFFSET && k < METALS_EXTRA_PASSIVE_SPECIES_OFFSET+STELLAR_EXTRA_NELEM) {is_metal_element = 1;} /* the table elements outside the cooling slots */
#endif
                P[j].Metallicity[k] = 0; if(is_metal_element) {P[j].Metallicity[0] -= x_neg;}
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
                if(is_metal_element) {ledger_add(LEDGER_MZ_FB_TO_GAS, -x_neg*mf);}
#ifdef LEDGER_SLOTS
                ledger_add_slot(LEDGER_SLOT_TO_GAS, k, -x_neg*mf); if(is_metal_element) {ledger_add_slot(LEDGER_SLOT_TO_GAS, 0, -x_neg*mf);}
#endif
#endif
            }
#endif
#if defined(GALSF_ISMDUSTCHEM_MODEL)
#ifdef GALSF_RESOLVEDISM_IA_COMPANION_SHARE
            if(LocalGasMechFBInfoTemp[j].M_ia_conv > 0) { /* converted gas keeps no dust */
#ifdef TEST_SINGLE_STARS_PRINT_IA_DUST_REMOVAL
                double d_before = CellP[j].ISMDustChem_Dust_Metal[0], s_before = 0; for(int q = 0; q < NUM_ISMDUSTCHEM_SPECIES; q++) {s_before += CellP[j].ISMDustChem_Dust_Species[q];}
#endif
                ISMDustChem_remove_converted_gas_dust(j, DMIN(LocalGasMechFBInfoTemp[j].M_ia_conv / m0, 1.));
#ifdef TEST_SINGLE_STARS_PRINT_IA_DUST_REMOVAL
                double s_after = 0; for(int q = 0; q < NUM_ISMDUSTCHEM_SPECIES; q++) {s_after += CellP[j].ISMDustChem_Dust_Species[q];}
                printf("IA_DUST_REMOVAL ID=%llu f=%.17g dust_metal %.17g -> %.17g species %.17g -> %.17g\n", (unsigned long long)P[j].ID, DMIN(LocalGasMechFBInfoTemp[j].M_ia_conv / m0, 1.), d_before, CellP[j].ISMDustChem_Dust_Metal[0], s_before, s_after);
#endif
            }
#endif
            update_ISMDustChem_after_mechanical_injection(j, LocalGasMechFBInfoTemp[j].Mass_Where_Dust_Shocked, m0, mf, LocalGasMechFBInfoTemp[j].Z_injected); /* update dust chemistry quantities */
#endif
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
            double TE_cell_0 = m0*CellP[j].InternalEnergy; /* the heat row is the change of the cell's energy over this step */
#endif
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
            /* single stars: the density stays the cell's own until its next density pass, as the reference implementation */
            CellP[j].InternalEnergy *= m0/mf; CellP[j].InternalEnergyPred *= m0/mf; /* cold ejecta dilute u at once, whatever the energy of the event (mechanical_fb_cell_energy.h) */
#else
            CellP[j].Density *= mf/m0; /* update density [semi-drift] */
#endif
            double dTE=LocalGasMechFBInfoTemp[j].TE_injected;
#if defined(GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS) || defined(GALSF_FB_MECHANICAL_HEALPIX_WEIGHTS)
            { /* sources overlapping in a cell: all their momentum lands, the kinetic energy the vector sum does not take stays as heat */
                double p0_2=0, pf_2=0; for(k=0;k<3;k++) {double p0_k=m0*P[j].Vel[k]/All.cf_atime, pf_k=p0_k+LocalGasMechFBInfoTemp[j].p_injected[k]; p0_2+=p0_k*p0_k; pf_2+=pf_k*pf_k;}
                dTE += LocalGasMechFBInfoTemp[j].KE_injected - (pf_2/(2.*mf) - p0_2/(2.*m0));
            }
#endif
            if(mechfb_cell_takes_deposit(dTE, dm)) /* the added mass shares the cell's specific energy even when no thermal energy is coupled */
            {
                double dU = mechfb_cell_dU(m0, mf, dm, CellP[j].InternalEnergy, &dTE); /* dTE clamped: the cell keeps non-negative energy */
                double dt = get_particle_timestep_in_physical(j, P), implied_heating_cgs=(dU*UNIT_SPECEGY_IN_CGS*PROTONMASS_CGS)/(dt*UNIT_TIME_IN_CGS), typical_cooling_cgs=1.e-23*(CellP[j].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS);
                int weak_heating = (dU <= 0) || ((implied_heating_cgs < 0.3*typical_cooling_cgs) && (dt > MIN_REAL_NUMBER) && ((dU < 4.*CellP[j].InternalEnergy) || ((dU < 1000.*CellP[j].InternalEnergy) && ((dU+CellP[j].InternalEnergy)*U_TO_TEMP_UNITS*2./3.*1.28 < 5.e5))));
                CellP[j].InternalEnergyPred = mechfb_cell_u_pred_after(CellP[j].InternalEnergyPred, dU, dTE, m0, mf);
                CellP[j].InternalEnergy += dU; /* always injected now: a heating rate here would be reset by the hydro pass before any kick applied it */
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
                weak_heating = 1; /* every receiver is woken below, whatever the heat */
#endif
                if(!weak_heating) {
                    /* Strong heating: mark this receiver for positive wakeup
                     * from the most-aggressive source TimeBin that contributed.
                     * Without this, the receiver's stale post-injection state
                     * (huge u, low MaxSignalVel) is only "discovered" later by a
                     * pair-body wakeup-check, which then propagates shell-by-shell
                     * with waker_bin - offset per generation, cascading bins down.
                     * Coupled to the process_wake_ups floor at lowest_occupied_
                     * active_bin, this gets the receiver active at the right pace
                     * immediately, killing the cascade at its root. Standard
                     * wakeup encoding via max_source_wakeup accumulator
                     * -- no special encoding, no EOS/MaxSignalVel refresh (which
                     * would be silent suppression of legitimate wakeup; only a receiver active now,
                     * whose next step is chosen right after the deposit, has its signal speed raised).
                     * Weak heating, small next to cooling over the receiver's own step, is not marked. */
                    int wakeup_val = LocalGasMechFBInfoTemp[j].max_source_wakeup;
                    if(wakeup_val > 0 && wakeup_val > P[j].wakeup) {
                        P[j].wakeup = wakeup_val;
                        wakeup_sidecar_mark(j);
                        NeedToWakeupParticles_local = 1;
                    }
                }
            }
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
            if(!TimeBinActive[P[j].TimeBin]) {P[j].wakeup = -1; wakeup_sidecar_mark(j); NeedToWakeupParticles_local = 1;} /* single stars: every receiver off its sync point starts a new step now, in the highest active bin */
#endif
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
            ledger_add(LEDGER_E_FB_THERMAL_NOW, mf*CellP[j].InternalEnergy - TE_cell_0); /* what reached u */
#endif
            double dKE=LocalGasMechFBInfoTemp[j].KE_injected, dp[3];
            if(dKE != 0 || LocalGasMechFBInfoTemp[j].p_injected[0] != 0 || LocalGasMechFBInfoTemp[j].p_injected[1] != 0 || LocalGasMechFBInfoTemp[j].p_injected[2] != 0 )
            {
                double KE_0=0, p0[3], p2=0, dp2=0, pdp=0; /* define variables for momentum update (the non-trivial update term) */
                for(k=0;k<3;k++) {p0[k]=m0*P[j].Vel[k]/All.cf_atime; dp[k]=LocalGasMechFBInfoTemp[j].p_injected[k]; p2+=p0[k]*p0[k]; dp2+=dp[k]*dp[k]; pdp+=p0[k]*dp[k];} /* define variables */
                KE_0=p2/(2.*m0); dKE=DMAX(-KE_0,dKE); /* limit to retain positive definite kinetic energy */
                double a0=dp2, b0=2.*pdp, c0=p2*dm/m0+2.*mf*dKE, sfac=b0*b0+4.*a0*c0, f0=0; /* assume coupled delta_p = f0*delta_p, and solve for the multiplier f0 that gives the desired total kinetic energy change */
                if(sfac<=0 || !isfinite(sfac)) {if((fabs(a0)<1.e-40) || !isfinite(b0/a0)) {f0=0;} else {f0=-b0/(2.*a0);}} // catches for floating-point error
                    else {if((b0>0) && fabs(4.*a0*c0)<1.e-3*b0*b0) {f0=c0/b0;} // catches for floating-point error
                    else {if(fabs(a0)<1.e-40 || !isfinite(a0)) {f0=0;} else {f0=(-b0+sqrt(b0*b0+4.*a0*c0))/(2.*a0);}}} // catches for floating-point error, if pass all of them, use exact solution for desired KE
                if(f0<0 || !isfinite(f0)) {f0=0;} else {if(f0>1.) {f0=1.;}} /* limit to physical values (should never be an issue but again because of float error it could be) */
#if defined(GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS) || defined(GALSF_FB_MECHANICAL_HEALPIX_WEIGHTS)
                f0=1.;
#endif
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
                {double p2f = 0; for(k=0;k<3;k++) {p2f += (p0[k]+f0*dp[k])*(p0[k]+f0*dp[k]);} ledger_add(LEDGER_E_FB_KINETIC, p2f/(2.*mf) - KE_0);} /* as applied below */
#endif
                for(k=0;k<3;k++) {
                    double dv = (-dm/mf)*P[j].Vel[k] + f0*(1./mf)*dp[k]*All.cf_atime; /* calculate total momentum change and mass change and therefore final velocity (in code units) */
                    P[j].Vel[k] += dv; CellP[j].VelPred[k] += dv; P[j].dp[k] += f0*dp[k]*All.cf_atime; /* update velocities, and the momentum the tree nodes carry, in code units */
                }
            }
#if defined(COSMIC_RAY_FLUID)
            /* Apply CR deltas accumulated by the batched GPU kernel. On CPU-only
             * builds, the existing inject_cosmic_rays in the pair loop writes
             * directly to CellP, so these delta fields remain zero and this block
             * is a no-op. */
            {
                double cr_tot = 0;
                for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) cr_tot += LocalGasMechFBInfoTemp[j].CR_energy_injected[kb];
                if(cr_tot > 0) {
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
                    ledger_add(LEDGER_E_CR_INJECTED_SN, LocalGasMechFBInfoTemp[j].CR_energy_from_sn); ledger_add(LEDGER_E_CR_INJECTED_WIND, cr_tot - LocalGasMechFBInfoTemp[j].CR_energy_from_sn);
#endif
                    /* compute unit injection direction from weighted sum */
                    double dmag_sq = 0;
                    for(int c = 0; c < 3; c++) dmag_sq += LocalGasMechFBInfoTemp[j].CR_dir_weighted[c] * LocalGasMechFBInfoTemp[j].CR_dir_weighted[c];
                    double dmag = sqrt(dmag_sq);
                    double dir_hat[3];
                    if(dmag > 0) { for(int c = 0; c < 3; c++) dir_hat[c] = LocalGasMechFBInfoTemp[j].CR_dir_weighted[c] / dmag; }
                    else         { dir_hat[0] = 0; dir_hat[1] = 0; dir_hat[2] = 1; }
#ifdef MAGNETIC
                    /* project onto B, keeping sign from requested direction */
                    {
                        double B_dot_d = 0;
                        for(int c = 0; c < 3; c++) B_dot_d += dir_hat[c] * CellP[j].BPred[c];
                        for(int c = 0; c < 3; c++) dir_hat[c] = B_dot_d * CellP[j].BPred[c];
                        double bmag_sq = 0;
                        for(int c = 0; c < 3; c++) bmag_sq += dir_hat[c] * dir_hat[c];
                        double bmag = sqrt(bmag_sq);
                        if(bmag > 0) { for(int c = 0; c < 3; c++) dir_hat[c] /= bmag; }
                        else         { dir_hat[0] = 0; dir_hat[1] = 0; dir_hat[2] = 1; }
                    }
#endif
                    /* apply per-bin energy / number / flux */
                    for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) {
                        double dEcr = LocalGasMechFBInfoTemp[j].CR_energy_injected[kb];
                        if(dEcr <= 0) continue;
                        CellP[j].CosmicRayEnergy[kb]     += dEcr;
                        CellP[j].CosmicRayEnergyPred[kb] += dEcr;
#if defined(CRFLUID_EVOLVE_SPECTRUM)
                        CellP[j].CosmicRay_Number_in_Bin[kb] += LocalGasMechFBInfoTemp[j].CR_number_injected[kb];
#endif
                        double flux_mag = dEcr * CRFLUID_REDUCED_C_CODE(kb);
                        for(int c = 0; c < 3; c++) {
                            double dflux = flux_mag * dir_hat[c];
                            CellP[j].CosmicRayFlux[kb][c]     += dflux;
                            CellP[j].CosmicRayFluxPred[kb][c] += dflux;
                        }
                    }
                }
            }
#endif /* COSMIC_RAY_FLUID */
#ifndef GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES /* with it, this step's fluxes and closing kick act with the pressure the opening kick saw: a pressure raised inside the step lets half a kick of the hot state straddle the deposit and creates energy. The next drift refreshes it, and the hydro pass that follows sets the signal speed */
            refresh_eos_and_project(j, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED); /* the deposit is an accepted change to both state copies */
#ifndef RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED /* with it, the one rule below holds for every receiver */
            if(TimeBinActive[P[j].TimeBin]) /* its next step is chosen right after this, from a signal speed the hydro pass set before the deposit: raise it to the new state. An inactive cell keeps its own, which its active neighbours' wakeup check compares against */
                {CellP[j].MaxSignalVel = DMAX(CellP[j].MaxSignalVel, 2.*CellP[j].effective_soundspeed()) + sqrt((P[j].Vel - vel_before_deposit).norm_sq()) / All.cf_atime;}
#endif
#endif
#ifdef RESOLVED_ISM_FB_RAISES_RECEIVER_SIGNAL_SPEED
            { /* every receiver, active or not: its signal speed is raised to that of the state the deposit left, so the timestep criterion and its own-timestep wake (WAKEUP_MERGE_SPLIT_FROM_OWN_TIMESTEP) see the heated state */
                double vsig_new = 2.*sqrt(CellP[j].soundspeed2_from_u(CellP[j].InternalEnergy)) + sqrt((P[j].Vel - vel_before_deposit).norm_sq()) / All.cf_atime;
                if(vsig_new > CellP[j].MaxSignalVel) {CellP[j].MaxSignalVel = vsig_new;}
            }
#elif defined(GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES)
            (void) vel_before_deposit;
#endif
#ifdef TEST_KICK_FLOOR_DUMP
            printf("TEST_KICK_FLOOR_DUMP recv step %lld t %.10e ID %llu site 0 bin %d active %d u %.6e vsig %.6e h %.6e m %.6e dE %.6e\n", (long long) All.NumCurrentTiStep, All.Time, (unsigned long long) P[j].ID, (int) P[j].TimeBin,
                   (int) TimeBinActive[P[j].TimeBin], (double) CellP[j].InternalEnergy, (double) CellP[j].MaxSignalVel, (double) P[j].KernelRadius, (double) P[j].Mass,
                   mf * (CellP[j].InternalEnergy + 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv) - test_dump_energy_before);
#endif
            /* apply to every home gas cell with pending deltas (N_injected>0):
               this buffer is the single source of truth for received feedback,
               populated by all paths (single/multi-rank, both dispatch modes)
               before this routine runs, so no source-side coupling count is
               consulted -- that count was rank-attributed to sources, not
               receivers, and truncated cross-rank deposits. */
        }
        /* drain-zero: re-zero this touched cell (SSOT) so the persistent buffer
         * stays all-zero between steps. Runs for every N_injected>0 cell (incl.
         * Type!=0/Mass<=0, drained-but-not-applied) so no dirty cell survives. */
        mechfb_reset_one_gas_delta(LocalGasMechFBInfoTemp, j);
        return kicked_cell;
    };

    /* The cells this pass kicks: their motion bounds are raised so the neighbour
     * indexes stay valid for the velocities they now have. Both paths avoid heap
     * allocations so a memory-pressure fallback cannot throw std::bad_alloc. */
    if(have_compact)
    {
        int n_kicked = 0;
        for(int tidx = 0; tidx < n_touched; tidx++)
        {
            const int j = touched_ptr[tidx];
            if(drain_one_cell(j)) {touched_ptr[n_kicked++] = j;}
        }
        if(n_kicked > 0) {gizmo_motion_bound_raise(touched_ptr, n_kicked);}
    }
    else
    {
        /* Fallback (tracker overflow > MECHFB_TOUCHED_CAP or tracker alloc refusal):
         * when <= 4096 cells are kicked, raise only those kicked indices via one
         * gizmo_motion_bound_raise() call; when > 4096 cells are kicked, stream each
         * bounded chunk into the tree and spatial index (ancestor walks while sparse,
         * switching to deferred single-sweep propagation once dense) and always call
         * gpu_step_sidx_finish_motion_raise() to complete any deferred sweep and reset
         * chunk state. */
        int kicked_buf[4096];
        int n_kicked = 0;
        int spilled_chunks = 0;
        for(int j = 0; j < N_gas; j++)
        {
            if(LocalGasMechFBInfoTemp[j].N_injected <= 0) {continue;}
            if(drain_one_cell(j))
            {
                if(n_kicked == 4096)
                {
                    gravity_note_motion_bound(kicked_buf, n_kicked);
                    gpu_step_sidx_raise_motion_chunk(kicked_buf, n_kicked);
                    n_kicked = 0;
                    spilled_chunks = 1;
                }
                kicked_buf[n_kicked++] = j;
            }
        }
        if(!spilled_chunks)
        {
            if(n_kicked > 0) {gizmo_motion_bound_raise(kicked_buf, n_kicked);}
        }
        else
        {
            if(n_kicked > 0)
            {
                gravity_note_motion_bound(kicked_buf, n_kicked);
                gpu_step_sidx_raise_motion_chunk(kicked_buf, n_kicked);
            }
            gpu_step_sidx_finish_motion_raise();
        }
    }
    return;
}



#ifdef TEST_DUMP_STATE_AROUND_WIND_DEPOSIT
/* test only: record = int phase (0 before, 1 after), long long record number, double time, long long n, then n x {unsigned long long ID, int type, double mass, vx, vy, vz, u} */
static void mechfb_test_state_dump(int phase)
{
    static long long ncall = 0;
    char fn[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    snprintf(fn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%swind_dep_dump.%d.bin", All.OutputDir, ThisTask);
    FILE *fd = fopen(fn, "ab"); if(!fd) {return;}
    long long n = NumPart, rec = ncall / 2; double t = All.Time;
    fwrite(&phase, sizeof(int), 1, fd); fwrite(&rec, sizeof(long long), 1, fd); fwrite(&t, sizeof(double), 1, fd); fwrite(&n, sizeof(long long), 1, fd);
    for(int i = 0; i < NumPart; i++) {
        unsigned long long id = P[i].ID; int ty = P[i].Type;
        double row[5] = {(double)P[i].Mass, (double)P[i].Vel[0], (double)P[i].Vel[1], (double)P[i].Vel[2], (P[i].Type == 0) ? (double)CellP[i].InternalEnergy : 0.0};
        fwrite(&id, sizeof(unsigned long long), 1, fd); fwrite(&ty, sizeof(int), 1, fd); fwrite(row, sizeof(double), 5, fd);
    }
    fclose(fd); ncall++;
}
#endif

/* parent routine which calls all of the mechanical fb loops and verifies coupling, if needed */
void mechanical_fb_calc_toplevel(void)
{
#ifdef TEST_DUMP_STATE_AROUND_WIND_DEPOSIT
    int n_wind_all = 0;
#endif
    PRINT_STATUS("Start mechanical feedback computation...");

    /* GPU port: dispatch all 6 modes at once on the GPU, sharing a single
       neighbor list across modes. See galaxy_sf/mechfb_loop.{h,cc} (runner-template
       port); the legacy galaxy_sf/mechanical_fb_gpu.cc evaluator has been deleted. */
    {
        /* Build SUPERSET active list: any star active in ANY mode is included.
           addFB_evaluate_active_check(ii, -2) with a negative iteration acts as
           "check all modes" — the fb_loop_iteration<0 branch fires for every
           event type. Canonical single-predicate form; avoids hard-coding the
           {-2..3} range in multiple call sites (MechFBSpec::is_active is the
           runner-side mirror of this same predicate). */
        int num_active = 0;
        for(int ii : ActiveParticleList) {
            if(addFB_evaluate_active_check(ii, -2)) num_active++;
        }
        /* Multi-rank correctness: ghost_prep is collective so all ranks must agree
         * on whether to call it. MPI_Allreduce first; if no rank has any source,
         * every rank skips the mech_fb path entirely (no allocation, no kernel). */
        int any_local = (num_active > 0) ? 1 : 0, any_active = 0;
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
        int rounds_possible = 0; /* a death this step with another death or a wind anywhere: events may share receivers */
        { /* whether any rank may write an event row rides this reduction; slot 2: a supernova this step (gates the causal wake);
             slots 3-6: the highest and lowest rank with a death (AGB, supernova, Type Ia), the most deaths on one rank (up to 2), any wind */
            const int n_in = 7;
            int loc_in[7] = {any_local, single_star_feedback_log_rows_local(), 0, 0, 0, 0, 0}, glob_in[7] = {0, 0, 0, 0, 0, 0, 0};
            {int n_death = 0, n_wind = 0;
             for(int ii : ActiveParticleList) {if(!addFB_evaluate_active_check(ii, -2)) {continue;} int cls = single_star_event_class(ii); if(cls == 2) {n_wind++;} else if(cls > 0) {n_death++;}}
             if(n_death > 0) {loc_in[3] = ThisTask + 1; loc_in[4] = NTask - ThisTask; loc_in[5] = IMIN(n_death, 2);}
             loc_in[6] = (n_wind > 0) ? 1 : 0;}
#ifdef SNE_BROADCAST_TIMESTEP
            loc_in[2] = single_star_sn_wake_pending_local();
            for(int ii : ActiveParticleList) {if(P[ii].Type > 1 && P[ii].StarIdx > 0 && P[ii].SNe_ThisTimeStep > 0) {loc_in[2] = 1; break;}}
#endif
            MPI_Allreduce(loc_in, glob_in, n_in, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            any_active = glob_in[0]; single_star_feedback_set_log_rows(glob_in[1]);
            rounds_possible = (glob_in[3] > 0) && (glob_in[5] >= 2 || glob_in[3] + glob_in[4] != NTask + 1 || glob_in[6] > 0);
#ifdef SNE_BROADCAST_TIMESTEP
            single_star_sn_this_step(glob_in[2]);
#endif
        }
#else
        MPI_Allreduce(&any_local, &any_active, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
        if(!any_active) { return; }
#ifdef HOT_GAS_TIMESTEP_SYNC
        HotGasSyncArmed = 1;
#endif
#ifdef RESOLVEDISM_HOTSYNC_CLAMP
        HotsyncClampArmed = 1;
#endif

        /* persistent grow-only buffer: no per-step alloc or O(N_gas) zero. The
         * buffer is all-zero at entry by the drain-zero invariant below.
         * Kept AFTER the active-count reduce above so a globally quiet step
         * never allocates it. If any rank could not obtain it, every rank must
         * skip together: peers deposit into this buffer through the feedback
         * exchange, so one rank cannot bow out alone. The failing rank has
         * already asked for the stop, naming the buffer. */
        LocalGasMechFBInfoTemp = mechfb_get_persistent_gas_delta(N_gas);
        int deposit_buffer_missing = (LocalGasMechFBInfoTemp == NULL) ? 1 : 0, any_missing = 0;
        MPI_Allreduce(&deposit_buffer_missing, &any_missing, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(any_missing) { return; }
        int *nl_active = (int *) mymalloc("mechfb_nl_active",
            (num_active > 0 ? num_active : 1) * sizeof(int));
        {int aa = 0; for(int ii : ActiveParticleList) {
            if(addFB_evaluate_active_check(ii, -2)) nl_active[aa++] = ii;
        }}
#ifdef TEST_DUMP_STATE_AROUND_WIND_DEPOSIT
        int n_wind = 0;
        for(int a = 0; a < num_active; a++) {if(P[nl_active[a]].MassReturn_ThisTimeStep > 0) {n_wind++;}}
        MPI_Allreduce(&n_wind, &n_wind_all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(n_wind_all > 0) {mechfb_test_state_dump(0);}
#endif
        int *nl_round = nl_active, n_round = num_active, n_rounds = 1; /* the sources of one round; all of them unless single-star events share receivers */
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
        std::vector<int> round_of, round_list;
        if(rounds_possible) {round_of.resize(num_active > 0 ? num_active : 1); round_list.reserve(num_active > 0 ? num_active : 1); n_rounds = single_star_feedback_rounds(nl_active, num_active, round_of.data());}
#endif
#ifdef TEST_SINGLE_STARS_FEEDBACK_KERNEL_AT_MOST
        for(int a = 0; a < num_active; a++) {if(P[nl_active[a]].StarIdx > 0) {P[nl_active[a]].KernelRadius = DMIN(P[nl_active[a]].KernelRadius, All.TestFBKernelAtMost);}} /* test only: a star in a bubble */
#endif
        for(int round = 0; round < n_rounds; round++)
        {
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
        if(n_rounds > 1) { /* events sharing receivers: each round weighs and deposits on the gas the earlier rounds left */
            if(round > 0) {verify_and_assign_local_mechfb_integrals(); gpu_particles_arena_invalidate();}
            round_list.clear(); for(int a = 0; a < num_active; a++) {if(round_of[a] == round) {round_list.push_back(nl_active[a]);}}
            nl_round = round_list.data(); n_round = (int)round_list.size();
        }
        single_star_feedback_prepare(nl_round, n_round);
#endif
        int *nl_loop = nl_round, n_loop = n_round;
#ifdef TEST_SINGLE_STARS_NO_GAS_IN_REACH_UNTIL_TIME
        if(All.Time < All.TestFBNoGasUntilTime) {n_loop = 0;} /* test only: events find no gas, stay pending */
#endif
        mechfb_run_iterative(nl_loop, n_loop,
                              LocalGasMechFBInfoTemp, N_gas);
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
        for(int retry = 0; retry < 3; retry++) { /* an event that reached no gas widens its kernel x1.4 and tries again this step */
#ifdef TEST_SINGLE_STARS_NO_GAS_IN_REACH_UNTIL_TIME
            if(All.Time < All.TestFBNoGasUntilTime) {break;}
#endif
            std::vector<int> again(n_loop > 0 ? n_loop : 1); int n_again = single_star_feedback_uncoupled(nl_loop, n_loop, again.data()), n_all = 0;
            MPI_Allreduce(&n_again, &n_all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if(n_all == 0) {break;}
            for(int a = 0; a < n_again; a++) {P[again[a]].KernelRadius *= 1.4;}
            mechfb_run_iterative(again.data(), n_again, LocalGasMechFBInfoTemp, N_gas);
        }
#endif
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
        single_star_feedback_finalize(nl_round, n_round); /* remnant = table, or the event stays pending */
#endif
        }
        myfree(nl_active);
    }



    verify_and_assign_local_mechfb_integrals();
#ifdef GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES
    gpu_particles_arena_invalidate(); /* the gradients and forces that follow read the deposited state */
#endif
#if defined(TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS) && defined(METALS)
    single_star_check_gas_after_feedback();
#endif
#ifdef TEST_DUMP_STATE_AROUND_WIND_DEPOSIT
    if(n_wind_all > 0) {mechfb_test_state_dump(1);} /* after the deposits are applied to the cells */
#endif
    /* persistent buffer: NOT freed -- reused across steps, kept all-zero by the
     * drain-zero in verify_and_assign_local_mechfb_integrals. */
}




#endif /* GALSF_FB_MECHANICAL */
