#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#define GRAVTREE_SOURCE_HOST_OWNER_TU  /* host-inline stellar-evolution cores ... */
#define MECHFB_EVENTRATES_TU           /* ... and the event-draw cores, for determine_where_SNe_occur's host loop */
#include "stellar_evolution_functions.h"
#undef MECHFB_EVENTRATES_TU
#undef GRAVTREE_SOURCE_HOST_OWNER_TU
#include "../core/wakeup_sidecar.h"
#include "../mesh/gpu_neighbor_list.h"   /* gizmo_motion_bound_raise */
#include "../mesh/mode_b_local_walker.h" /* host_walk_shadow_ptr */
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../mesh/kernel.h"
#include "mechanical_fb_types.h"  /* provides struct MechFBGasDelta */
#include "galsf_gpu_decls.h"      /* mechfb_{alloc,free,run_iterative,fill_call_scalars} prototypes */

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
#if defined(GALSF_FB_FIRE_STELLAREVOLUTION) || defined(GALSF_RESOLVEDISM_MASS_RETURN_EVENTS)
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


struct MechFBQuietReceipt {
    long long step = -1;
    integertime tick = -1;
    bool quiet = false;
};
static MechFBQuietReceipt g_mechfb_quiet_receipt{};

/* Rank-uniform quiet-step certificate stamped by determine_where_SNe_occur() either from
 * its 8-double collective or directly when the sync-point receipt proves zero active
 * non-gas particles globally (pending stops are then caught at the next collective poll).
 * Deliberately does NOT inspect any rank-local stop flag so all ranks take identical control flow.
 * Not stamped under GALSF_RESOLVEDISM_STELLAR_TABLES (safe default: quiet skip stays disabled). */
bool mechanical_fb_step_known_quiet(void)
{
    return g_mechfb_quiet_receipt.quiet
        && g_mechfb_quiet_receipt.step == All.NumCurrentTiStep
        && g_mechfb_quiet_receipt.tick == All.Ti_Current;
}

void determine_where_SNe_occur(void)
{
    g_mechfb_quiet_receipt = {-1, -1, false};
    if(All.Time<=0) return;
#if !(defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)) && !(defined(GENERAL_RELATIVITY) && defined(GR_TEST_PARTICLE))
    /* Gas particles (Type == 0) are never SNe/mechanical-FB event candidates. When this
     * step's rank-uniform sync-point receipt proves zero active non-gas particles globally,
     * stamp the quiet receipt and skip device/host event scans and the 8-double Allreduce.
     * Kept disabled under GALSF_RESOLVEDISM_STELLAR_TABLES where single_star_deaths_reduce()
     * drains pending deaths independently of active non-gas count. */
    {
        long long active_nongas_glob = -1;
        if(sync_point_global_active_nongas_count(&active_nongas_glob) && active_nongas_glob == 0) {
            g_mechfb_quiet_receipt = {All.NumCurrentTiStep, All.Ti_Current, true};
            if(ThisTask == 0 && All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) {
                fflush(FdSNeFBLogFile);
            }
            return;
        }
    }
#endif
    double mpi_npossible,mpi_nhosttotal,mpi_ntotal,mpi_ptotal,mpi_dtmean,mpi_rmean;
    /* every particle's events depend only on that particle (its random numbers are keyed on the particle and the
       timestep), so they are drawn on the device over the step's active particles where it can (mechfb_loop.cc),
       and otherwise on all host threads when there are enough active particles; both run the per-particle cores
       in stellar_evolution_functions.h, and only the six log-file sums are shared:
       loc_fb_diag = {dtmean, rmean, ptotal, nhosttotal, ntotal, npossible} */
    double loc_fb_diag[6] = {0,0,0,0,0,0};
    long bad_age_bins = 0;
    int loc_any_event = 1;
    if(!mechfb_eventrates_device(loc_fb_diag, &bad_age_bins, &loc_any_event))
    {
        loc_any_event = 0;
        int *gpu_ev_cands = NULL;
        int gpu_n_ev_cands = 0;
        const bool used_gpu_ev_filter =
            (!gizmo_controlled_stop_local_reason()
             && mechfb_filter_event_candidates_device(&gpu_ev_cands, &gpu_n_ev_cands) != 0);
        if(used_gpu_ev_filter) {
            if(gpu_n_ev_cands > 0) {
                gpu_finish_second_halfstep_kick();
#if defined(COOLING) && defined(GALSF_FB_FIRE_RT_LONGRANGE)
                selfshield_finish_async();
#endif
            }
        } else {
            step_materialize_active();
        }
        double dtmean=0, rmean=0, ptotal=0, nhosttotal=0, ntotal=0, npossible=0;
        const long n_act = used_gpu_ev_filter ? (long) gpu_n_ev_cands : (long) ActiveParticleList.size();
        const int *act = used_gpu_ev_filter ? gpu_ev_cands : ActiveParticleList.data();
        int shadow_n = 0;
        const HostWalkShadowParticle *walk_shadow = used_gpu_ev_filter ? NULL : host_walk_shadow_ptr(&shadow_n);
        const int threaded = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_act);
#ifdef _OPENMP
        const int sn_chunk = gizmo_omp_particle_chunk((long long) n_act);
#pragma omp parallel for schedule(dynamic, sn_chunk) if(threaded) reduction(+:npossible,nhosttotal,ntotal,ptotal,dtmean,rmean,bad_age_bins) reduction(|:loc_any_event)
#endif
        for(long k = 0; k < n_act; k++)
        {
            const int i = act[k];
            /* Avoid touching ineligible type records when the host shadow is available. */
            if(walk_shadow && i >= 0 && i < shadow_n) {
#if defined(SINGLE_STAR_SINK_DYNAMICS) && !defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
                if(walk_shadow[i].Type == 0) {continue;}
#else
                if(walk_shadow[i].Type <= 1) {continue;}
#endif
            }
            mechfb_clear_events_core(i, P);
            if(!mechfb_event_candidate_core(i, P)) {continue;}
            double d[6] = {0,0,0,0,0,0};
            bad_age_bins += mechfb_draw_events_core(i, P, d);
            loc_any_event |= mechfb_has_any_event_core(i, P);
            dtmean += d[0]; rmean += d[1]; ptotal += d[2]; nhosttotal += d[3]; ntotal += d[4]; npossible += d[5];
        } // for each active particle //
        free(gpu_ev_cands);
        loc_fb_diag[0] = dtmean; loc_fb_diag[1] = rmean; loc_fb_diag[2] = ptotal;
        loc_fb_diag[3] = nhosttotal; loc_fb_diag[4] = ntotal; loc_fb_diag[5] = npossible;
    }
    if(bad_age_bins > 0) {mechfb_age_tracer_bin_failed(bad_age_bins);}

    /* Keep the diagnostic sums together and drain any pending stop before a
     * feedback pass can consume partial draws. The Stella reducer also tracks
     * pending stellar deaths and event rows. */
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
    gizmo_exit_bad_stop_if_requested("mechfb:after_event_draws");
    double glob_fb_diag[6] = {};
    single_star_deaths_reduce(loc_fb_diag, glob_fb_diag);
#else
    double loc_fb_red[8] = {loc_fb_diag[0], loc_fb_diag[1], loc_fb_diag[2], loc_fb_diag[3], loc_fb_diag[4], loc_fb_diag[5],
                            gizmo_controlled_stop_local_reason() ? 1.0 : 0.0,
                            (loc_any_event != 0) ? 1.0 : 0.0};
    double glob_fb_red[8] = {0,0,0,0,0,0,0,0};
    MPI_Allreduce(loc_fb_red, glob_fb_red, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    g_mechfb_quiet_receipt = {All.NumCurrentTiStep, All.Ti_Current, (glob_fb_red[6] == 0.0 && glob_fb_red[7] == 0.0)};
    if(glob_fb_red[6] > 0) {gizmo_exit_bad_stop_if_requested("mechfb:after_event_draws");}
    const double *glob_fb_diag = glob_fb_red;
#endif
    mpi_dtmean = glob_fb_diag[0]; mpi_rmean = glob_fb_diag[1]; mpi_ptotal = glob_fb_diag[2];
    mpi_nhosttotal = glob_fb_diag[3]; mpi_ntotal = glob_fb_diag[4]; mpi_npossible = glob_fb_diag[5];

    if(ThisTask == 0)
    {
        if(mpi_ntotal > 0 && mpi_nhosttotal > 0 && mpi_dtmean > 0)
        if(mpi_npossible>0)
        {
            mpi_dtmean /= mpi_npossible; mpi_rmean /= mpi_npossible;
            fprintf(FdSNeFBLogFile, "%.16g %g %g %g %g %g %g \n", All.Time,mpi_npossible,mpi_nhosttotal,mpi_ntotal,mpi_ptotal,mpi_dtmean,mpi_rmean);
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
    /* The touched list holds each home cell once: a cell is entered on its first deposit of the
     * call, in the pair kernel or in the reverse fold of ghost deposits, and the list was admitted
     * with room for every local gas cell before any deposit. A list that is not usable here means
     * that bound was broken after deposits were made; they cannot be found again without a scan of
     * every cell, nor replayed, so the run stops. */
    if(!mechfb_take_touched_local_gas(&touched_ptr, &n_touched))
    {
        gizmo_request_controlled_stop(7731, "mechanical feedback: the touched-cell list was lost after deposits were made",
                                      __FILE__, __LINE__, __FUNCTION__);
        return;
    }
    if(n_touched == 0) {return;}
    ghost_pool_note_parked_mutation(0, 1);

    /* Per-cell drain body. Returns 1 if cell j was kicked and needs its motion bound raised. */
    auto drain_one_cell = [&](int j, int &local_wakeup) -> int {
        if(j < 0 || j >= N_gas) {return 0;}
        if(LocalGasMechFBInfoTemp[j].N_injected <= 0) {return 0;} /* all mechanisms deposit non-zero mass, so skip if this is not >0*/
        int kicked_cell = 0;
        if(P[j].Type==0 && P[j].Mass>0)
        {
            kicked_cell = 1;
            int k;
            const Vec3<MyDouble> vel_before_deposit = P[j].Vel;
            double m0=P[j].Mass, dm=LocalGasMechFBInfoTemp[j].m_injected; P[j].Mass += dm; /* update mass */ if(P[j].Type==0) {CellP[j].Mass = P[j].Mass;}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            m0=CellP[j].MassTrue; CellP[j].MassTrue += dm; /* update conserved mass */
#endif
            double mf=m0+dm; /* save for below */
#ifdef GALSF_RESOLVEDISM_TYPE_IA
            const double m_ia=LocalGasMechFBInfoTemp[j].m_ia_converted;
            if(m_ia > 0) { /* this much of the cell becomes Type Ia ejecta, at most all of it: composition only */
                const double x=DMIN(m_ia/m0, 1.);
                if(m_ia > m0) {printf("Type Ia: gas cell ID=%llu turns into ejecta as a whole: its share is %g Msun, its mass %g Msun\n", (unsigned long long)P[j].ID, m_ia*UNIT_MASS_IN_SOLAR, m0*UNIT_MASS_IN_SOLAR);}
                for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = (1.-x)*P[j].Metallicity[k] + x*LocalGasMechFBInfoTemp[j].Z_ia_converted[k]/m_ia;}
            }
#endif
            for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = (m0/mf)*P[j].Metallicity[k] + (1./mf)*LocalGasMechFBInfoTemp[j].Z_injected[k];} /* update metallicity */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            update_ISMDustChem_after_mechanical_injection(j, LocalGasMechFBInfoTemp[j].Mass_Where_Dust_Shocked, m0, mf, LocalGasMechFBInfoTemp[j].Z_injected); /* update dust chemistry quantities */
#endif
            CellP[j].Density *= mf/m0; /* update density [semi-drift] */
            double dTE=LocalGasMechFBInfoTemp[j].TE_injected;
#ifdef GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS
            { /* sources that share a cell: all their momentum lands, the kinetic energy its vector sum does not take is heat */
                double KE_0=0, KE_f=0; for(k=0;k<3;k++) {double p0_k=m0*P[j].Vel[k]/All.cf_atime, pf_k=p0_k+LocalGasMechFBInfoTemp[j].p_injected[k]; KE_0+=p0_k*p0_k/(2.*m0); KE_f+=pf_k*pf_k/(2.*mf);}
                dTE += LocalGasMechFBInfoTemp[j].KE_injected - (KE_f-KE_0);
            }
#endif
            if(dTE > 0 || dm > 0) /* the added mass shares the cell's specific energy even when no thermal energy is coupled */
            {
                double TE_0=m0*CellP[j].InternalEnergy; dTE=DMAX(-TE_0,dTE); /* ensure against non-negative values */
                double dU = (-dm/mf)*CellP[j].InternalEnergy + (1./mf)*dTE; /* using new mass get updated internal energy */
                double dt = get_particle_timestep_in_physical(j, P), implied_heating_cgs=(dU*UNIT_SPECEGY_IN_CGS*PROTONMASS_CGS)/(dt*UNIT_TIME_IN_CGS), typical_cooling_cgs=1.e-23*(CellP[j].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS);
                int weak_heating = (dU <= 0) || ((implied_heating_cgs < 0.3*typical_cooling_cgs) && (dt > MIN_REAL_NUMBER) && ((dU < 4.*CellP[j].InternalEnergy) || ((dU < 1000.*CellP[j].InternalEnergy) && ((dU+CellP[j].InternalEnergy)*U_TO_TEMP_UNITS*2./3.*1.28 < 5.e5))));
                CellP[j].InternalEnergy += dU; CellP[j].InternalEnergyPred = (m0/mf)*CellP[j].InternalEnergyPred + (1./mf)*dTE; /* always injected now: a heating rate here would be reset by the hydro pass before any kick applied it. The predicted energy is diluted the same way (equal to adding dU when it equals the energy), so it cannot go negative */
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
                        local_wakeup = 1;
                    }
                }
            }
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
#ifdef GALSF_FB_MECHANICAL_MASS_KERNEL_WEIGHTS
                f0=1.; /* the difference is in dTE above */
#endif
                for(k=0;k<3;k++) {
                    double dv = (-dm/mf)*P[j].Vel[k] + f0*(1./mf)*dp[k]*All.cf_atime; /* calculate total momentum change and mass change and therefore final velocity (in code units) */
                    P[j].Vel[k] += dv; CellP[j].VelPred[k] += dv; P[j].dp[k] += f0*dp[k]*All.cf_atime; /* update velocities, and the momentum the tree nodes carry, in code units */
                }
            }
            host_walk_shadow_update_particle(j);
#if defined(COSMIC_RAY_FLUID)
            /* Apply CR deltas accumulated by the batched GPU kernel. On CPU-only
             * builds, the existing inject_cosmic_rays in the pair loop writes
             * directly to CellP, so these delta fields remain zero and this block
             * is a no-op. */
            {
                double cr_tot = 0;
                for(int kb = 0; kb < N_CR_PARTICLE_BINS; kb++) cr_tot += LocalGasMechFBInfoTemp[j].CR_energy_injected[kb];
                if(cr_tot > 0) {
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
            refresh_eos_and_project(j, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED); /* the deposit is an accepted change to both state copies */
            if(TimeBinActive[P[j].TimeBin]) /* its next step is chosen right after this, from a signal speed the hydro pass set before the deposit: raise it to the new state. An inactive cell keeps its own, which its active neighbours' wakeup check compares against */
                {CellP[j].MaxSignalVel = DMAX(CellP[j].MaxSignalVel, 2.*CellP[j].effective_soundspeed()) + sqrt((P[j].Vel - vel_before_deposit).norm_sq()) / All.cf_atime;}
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
     * indexes stay valid for the velocities they now have. */
    int any_wakeup = 0;
    {
        int n_kicked = 0;
#if defined(_OPENMP) && !defined(GALSF_ISMDUSTCHEM_MODEL)
        if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_touched))
        {
            std::vector<unsigned char> kicked_flag((size_t) n_touched, 0u);
            const int chunk = gizmo_omp_particle_chunk((long long) n_touched);
#pragma omp parallel for schedule(dynamic, chunk) reduction(|:any_wakeup)
            for(int tidx = 0; tidx < n_touched; tidx++)
            {
                int my_wakeup = 0;
                if(drain_one_cell(touched_ptr[tidx], my_wakeup)) {kicked_flag[(size_t) tidx] = 1u;}
                any_wakeup |= my_wakeup;
            }
            for(int tidx = 0; tidx < n_touched; tidx++)
            {
                if(kicked_flag[(size_t) tidx]) {touched_ptr[n_kicked++] = touched_ptr[tidx];}
            }
        }
        else
#endif
        {
            for(int tidx = 0; tidx < n_touched; tidx++)
            {
                const int j = touched_ptr[tidx];
                if(drain_one_cell(j, any_wakeup)) {touched_ptr[n_kicked++] = j;}
            }
        }
        if(any_wakeup) {NeedToWakeupParticles_local = 1;}
        if(n_kicked > 0) {
            gizmo_motion_bound_raise(touched_ptr, n_kicked);
            ghost_s2_note_gas_vel_mutated_host(touched_ptr, n_kicked);
        }
    }
    return;
}



/* parent routine which calls all of the mechanical fb loops and verifies coupling, if needed */
bool mechanical_fb_calc_toplevel(void)
{
    PRINT_STATUS("Start mechanical feedback computation...");

#ifdef OTH_P0_SCOREBOARD
    struct MechFBTopStats {
        unsigned long long calls, firing_calls, dev_sel, dev_quiet;
        double select_s, mode_allreduce_s, admit_allreduce_s, runner_s, drain_s;
    };
    static MechFBTopStats s_mfb_stats{};
    const double t0_all = MPI_Wtime();
    double t_sel = 0.0, t_mode_ar = 0.0, t_admit_ar = 0.0, t_run = 0.0, t_drain = 0.0;
    bool did_fire = false, did_dev_sel = false, did_dev_quiet = false;
    int diag_num_active = 0;
#endif

    /* GPU port: dispatch all 6 modes at once on the GPU, sharing a single
       neighbor list across modes. See galaxy_sf/mechfb_loop.{h,cc} (runner-template
       port); the legacy galaxy_sf/mechanical_fb_gpu.cc evaluator has been deleted. */
    {
        /* Build SUPERSET active list AND per-mode activity mask in a single
         * pass while preserving exact ActiveParticleList order. Prefer device
         * selection from the borrowed active publication on discrete HBM so
         * quiet steps never materialize ActiveParticleList or XNACK-scan P[]. */
        const int modes_canonical[6] = {-2, -1, 0, 1, 2, 3};
        const int max_modes = mechfb_compute_num_modes();
        int mode_loc[7] = {0, 0, 0, 0, 0, 0, 0};
        std::vector<int> nl_active_vec;
        int *gpu_sel = NULL;
        int gpu_n_sel = 0;
        const bool used_gpu_sel =
            (mechfb_select_active_device(&gpu_sel, &gpu_n_sel, mode_loc, max_modes) != 0);
        if(!used_gpu_sel)
        {
            gpu_finish_second_halfstep_kick();
            step_materialize_active();
            const int n_act = (int) ActiveParticleList.size();
            int shadow_n = 0;
            const HostWalkShadowParticle *walk_shadow = host_walk_shadow_ptr(&shadow_n);
#ifdef _OPENMP
            if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_act)) {
                const int nthr = omp_get_max_threads();
                std::vector<std::vector<int>> t_act((size_t) nthr);
                std::vector<int> t_mode((size_t) nthr * 6u, 0);
#pragma omp parallel num_threads(nthr)
                {
                    const int tid = omp_get_thread_num();
                    auto &my_act = t_act[(size_t) tid];
                    int *my_mode = &t_mode[(size_t) tid * 6u];
#pragma omp for schedule(static)
                    for(int a = 0; a < n_act; a++) {
                        const int ii = ActiveParticleList[a];
                        if(walk_shadow && ii >= 0 && ii < shadow_n && walk_shadow[ii].Type <= 1) {continue;}
                        if(addFB_evaluate_active_check(ii, -2)) {
                            my_act.push_back(ii);
                            my_mode[0] = 1;
                            my_mode[1] = 1;
                            for(int m = 2; m < max_modes; m++) {
                                if(!my_mode[m] && addFB_evaluate_active_check(ii, modes_canonical[m])) {my_mode[m] = 1;}
                            }
                        }
                    }
                }
                size_t tot = 0;
                for(int t = 0; t < nthr; t++) {
                    tot += t_act[(size_t) t].size();
                    for(int m = 0; m < max_modes; m++) {
                        if(t_mode[(size_t) t * 6u + (size_t) m]) {mode_loc[m] = 1;}
                    }
                }
                nl_active_vec.reserve(tot);
                for(int t = 0; t < nthr; t++) {
                    nl_active_vec.insert(nl_active_vec.end(), t_act[(size_t) t].begin(), t_act[(size_t) t].end());
                }
            } else
#endif
            {
                for(int a = 0; a < n_act; a++) {
                    const int ii = ActiveParticleList[a];
                    if(walk_shadow && ii >= 0 && ii < shadow_n && walk_shadow[ii].Type <= 1) {continue;}
                    if(addFB_evaluate_active_check(ii, -2)) {
                        nl_active_vec.push_back(ii);
                        mode_loc[0] = 1;
                        mode_loc[1] = 1;
                        for(int m = 2; m < max_modes; m++) {
                            if(!mode_loc[m] && addFB_evaluate_active_check(ii, modes_canonical[m])) {mode_loc[m] = 1;}
                        }
                    }
                }
            }
        }
        const int num_active = used_gpu_sel ? gpu_n_sel : (int) nl_active_vec.size();
        int *active_ptr = used_gpu_sel ? gpu_sel : nl_active_vec.data();
#ifdef OTH_P0_SCOREBOARD
        const double t1_sel = MPI_Wtime();
        t_sel = t1_sel - t0_all;
        did_dev_sel = used_gpu_sel;
        did_dev_quiet = used_gpu_sel && (num_active == 0);
        diag_num_active = num_active;
#endif
        /* Single 7-int MPI_Allreduce carries the 6 mode flags plus a quiet-step stop vote. */
        gizmo_stop_poll_local_drains();
        mode_loc[6] = gizmo_controlled_stop_local_reason() != NULL ? 1 : 0;
        int mode_glob[7] = {0, 0, 0, 0, 0, 0, 0};
        MPI_Allreduce(mode_loc, mode_glob, 7, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#ifdef OTH_P0_SCOREBOARD
        const double t2_ar = MPI_Wtime();
        t_mode_ar = t2_ar - t1_sel;
#endif
        if(mode_glob[6] != 0) {
            free(gpu_sel);
            gizmo_exit_bad_stop_if_requested("run:after_mechanical_fb");
        }
        if(!mode_glob[0]) {
            free(gpu_sel);
#ifdef OTH_P0_SCOREBOARD
            ++s_mfb_stats.calls;
            if(did_dev_sel) ++s_mfb_stats.dev_sel;
            if(did_dev_quiet) ++s_mfb_stats.dev_quiet;
            s_mfb_stats.select_s += t_sel;
            s_mfb_stats.mode_allreduce_s += t_mode_ar;
            if((s_mfb_stats.calls == 1 && ThisTask == 0) || (ThisTask == 0 && (s_mfb_stats.calls % 512 == 0))) {
                printf("[MECHFB_TOP_SPLIT] rank=0 calls=%llu fire=%llu dev_sel=%llu dev_quiet=%llu sel=%.4fs mode_ar=%.4fs admit_ar=%.4fs run=%.4fs drain=%.4fs\n",
                       s_mfb_stats.calls, s_mfb_stats.firing_calls, s_mfb_stats.dev_sel, s_mfb_stats.dev_quiet,
                       s_mfb_stats.select_s, s_mfb_stats.mode_allreduce_s, s_mfb_stats.admit_allreduce_s,
                       s_mfb_stats.runner_s, s_mfb_stats.drain_s);
            }
#endif
            return true;
        }
        int active_modes[6] = {0, 0, 0, 0, 0, 0};
        int num_active_modes = 0;
        for(int m = 0; m < max_modes; m++) {
            if(mode_glob[m]) {active_modes[num_active_modes++] = modes_canonical[m];}
        }

        /* Admission before any deposit: the per-cell buffer and a touched list with room for every
         * local gas cell, so each deposited cell is listed once and the drain never scans N_gas.
         * Taking the list here (empty) also confirms it is usable. A rank that cannot have either
         * stops the run, and every rank skips the deposit together. */
        LocalGasMechFBInfoTemp = mechfb_get_persistent_gas_delta(N_gas);
        int *admitted_list = NULL, admitted_count = 0;
        int deposit_buffer_missing = (LocalGasMechFBInfoTemp == NULL) ? 1 : 0, any_missing = 0;
        if(!deposit_buffer_missing && (!mechfb_take_touched_local_gas(&admitted_list, &admitted_count) || admitted_count != 0))
        {
            deposit_buffer_missing = 1;
            gizmo_request_controlled_stop(7731, "mechanical feedback: could not admit a touched-cell list for every local gas cell; "
                                          "no feedback is deposited", __FILE__, __LINE__, __FUNCTION__);
        }
        MPI_Allreduce(&deposit_buffer_missing, &any_missing, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#ifdef OTH_P0_SCOREBOARD
        const double t3_admit = MPI_Wtime();
        t_admit_ar = t3_admit - t2_ar;
#endif
        if(any_missing) { free(gpu_sel); return false; }
        int dummy_active = 0;
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_RESOLVEDISM)
        single_star_feedback_prepare(num_active > 0 ? active_ptr : &dummy_active, num_active);
#endif
        mechfb_run_iterative(num_active > 0 ? active_ptr : &dummy_active,
                              num_active, LocalGasMechFBInfoTemp, N_gas,
                              active_modes, num_active_modes);
        free(gpu_sel);
#ifdef OTH_P0_SCOREBOARD
        const double t4_run = MPI_Wtime();
        t_run = t4_run - t3_admit;
        did_fire = true;
#endif
    }



#ifdef OTH_P0_SCOREBOARD
    const double t4_drain0 = MPI_Wtime();
#endif
    verify_and_assign_local_mechfb_integrals();
#ifdef OTH_P0_SCOREBOARD
    const double t5_end = MPI_Wtime();
    t_drain = t5_end - t4_drain0;
    ++s_mfb_stats.calls;
    if(did_fire) ++s_mfb_stats.firing_calls;
    if(did_dev_sel) ++s_mfb_stats.dev_sel;
    if(did_dev_quiet) ++s_mfb_stats.dev_quiet;
    s_mfb_stats.select_s += t_sel;
    s_mfb_stats.mode_allreduce_s += t_mode_ar;
    s_mfb_stats.admit_allreduce_s += t_admit_ar;
    s_mfb_stats.runner_s += t_run;
    s_mfb_stats.drain_s += t_drain;
    const double call_wall = t5_end - t0_all;
    static int s_slow_prints = 0;
    if(ThisTask == 0 && call_wall >= 0.05 && s_slow_prints < 16) {
        ++s_slow_prints;
        printf("[MECHFB_SLOW_STEP] rank=%d step=%lld n_sel=%d dev=%d wall=%.4fs (sel=%.4f mode_ar=%.4f admit_ar=%.4f run=%.4f drain=%.4f)\n",
               ThisTask, (long long)All.NumCurrentTiStep, diag_num_active, did_dev_sel ? 1 : 0,
               call_wall, t_sel, t_mode_ar, t_admit_ar, t_run, t_drain);
    }
    if((s_mfb_stats.calls == 1 && ThisTask == 0) || (ThisTask == 0 && (s_mfb_stats.calls % 512 == 0))) {
        printf("[MECHFB_TOP_SPLIT] rank=0 calls=%llu fire=%llu dev_sel=%llu dev_quiet=%llu sel=%.4fs mode_ar=%.4fs admit_ar=%.4fs run=%.4fs drain=%.4fs\n",
               s_mfb_stats.calls, s_mfb_stats.firing_calls, s_mfb_stats.dev_sel, s_mfb_stats.dev_quiet,
               s_mfb_stats.select_s, s_mfb_stats.mode_allreduce_s, s_mfb_stats.admit_allreduce_s,
               s_mfb_stats.runner_s, s_mfb_stats.drain_s);
    }
#endif
    /* persistent buffer: NOT freed -- reused across steps, kept all-zero by the
     * drain-zero in verify_and_assign_local_mechfb_integrals. */
    return false;
}




#endif /* GALSF_FB_MECHANICAL */
