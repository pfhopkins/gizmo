#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <ctype.h>
#include <vector>

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/transport_subcycle.h"   /* the sub-step count and the sub-step loop's stride */
#ifdef TEST_GAS_ENERGY_LEDGER_OUTPUT
double EnergyLedger[LG_N];
int ledger_met_slot(int k);
double LedgerOffered[LEDGER_NEL+2]; int LedgerNSN = 0;
#define LEDGER_STK (LEDGER_NEL+3)
/* E, M_gas, M_stars(non-gas), gas element masses */
static void ledger_stocks(double *s)
{
    for(int k=0;k<LEDGER_STK;k++) {s[k]=0;}
    for(int i=0;i<NumPart;i++) {
        if(P[i].Mass<=0) {continue;}
        if(P[i].Type!=0) {s[2]+=P[i].Mass; continue;}
        s[0]+=P[i].Mass*(0.5*P[i].Vel.norm_sq()*All.cf_a2inv + CellP[i].InternalEnergy); s[1]+=P[i].Mass;
        for(int k=0;k<LEDGER_NEL;k++) {int sl=ledger_met_slot(k); if(sl>=0) {s[3+k]+=P[i].Mass*P[i].Metallicity[sl];}}
    }
}
static double ledger_fb0[LEDGER_STK], ledger_off0[LEDGER_NEL+2]; static int ledger_nsn0;
void ledger_fb_begin(void) {ledger_stocks(ledger_fb0); for(int k=0;k<LEDGER_NEL+2;k++) {ledger_off0[k]=LedgerOffered[k];} ledger_nsn0=LedgerNSN;}
/* one integer reduction per feedback call; on a step with an SN one line per step to ledger_sn_events.txt: deposited (stocks) and offered (at the star) */
void ledger_fb_end(void)
{
    double s1[LEDGER_STK]; ledger_stocks(s1); int dn=LedgerNSN-ledger_nsn0, dng=0;
    MPI_Allreduce(&dn,&dng,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
    LEDGER_ADD((dng>0)?LG_FB_SN:LG_FB_OTHER, s1[0]-ledger_fb0[0]);
    if(dng<=0) {return;}
    double d[2*LEDGER_NEL+5], g[2*LEDGER_NEL+5]; for(int k=0;k<LEDGER_STK;k++) {d[k]=s1[k]-ledger_fb0[k];} for(int k=0;k<LEDGER_NEL+2;k++) {d[LEDGER_STK+k]=LedgerOffered[k]-ledger_off0[k];}
    MPI_Reduce(d,g,2*LEDGER_NEL+5,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
    if(ThisTask) {return;}
    static FILE *fd=NULL; if(!fd) {char fn[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(fn,DEFAULT_PATH_BUFFERSIZE_TOUSE,"%sledger_sn_events.txt",All.OutputDir); fd=fopen(fn,"a");}
    if(!fd) {return;}
    double e51=1.e51/UNIT_ENERGY_IN_CGS; fprintf(fd,"%.12g %d %.12g %.12g %.12g",All.Time,dng,g[0]/e51,g[1],g[2]);
    for(int k=0;k<LEDGER_NEL;k++) {fprintf(fd," %.12g",g[3+k]);} fprintf(fd," %.12g %.12g",g[LEDGER_STK+LEDGER_NEL]*1.,g[LEDGER_STK+LEDGER_NEL+1]/e51);
    for(int k=0;k<LEDGER_NEL;k++) {fprintf(fd," %.12g",g[LEDGER_STK+k]);} fprintf(fd,"\n"); fflush(fd);
}
/* at full syncs: masses, gas element masses and everything offered so far, code units, to ledger_mass.txt */
static void ledger_mass_report(void)
{
    double s[LEDGER_STK], o[LEDGER_NEL+3], go[LEDGER_NEL+3], gs[LEDGER_STK]; ledger_stocks(s);
    for(int k=0;k<LEDGER_NEL+2;k++) {o[k]=LedgerOffered[k];} o[LEDGER_NEL+2]=LedgerNSN;
    MPI_Reduce(s,gs,LEDGER_STK,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD); MPI_Reduce(o,go,LEDGER_NEL+3,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
    if(ThisTask) {return;}
    static FILE *fd=NULL; if(!fd) {char fn[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(fn,DEFAULT_PATH_BUFFERSIZE_TOUSE,"%sledger_mass.txt",All.OutputDir); fd=fopen(fn,"a");}
    if(!fd) {return;}
    fprintf(fd,"%.12g %.0f %.17g %.17g %.17g",All.Time,go[LEDGER_NEL+2],go[LEDGER_NEL],gs[1],gs[2]);
    for(int k=0;k<LEDGER_NEL;k++) {fprintf(fd," %.17g %.17g",gs[3+k],go[k]);} fprintf(fd,"\n"); fflush(fd);
}
static const char *LedgerNames[LG_N] = {"hydro_W","hydro_Q","grav_W","radP_long_W","turb_W","fb_SN","fb_other","photoion","cool","floors","SF","merge_split","n_wake"};
double ledger_local_gas_energy(void) {double e=0; for(int i=0;i<NumPart;i++) {if(P[i].Type==0 && P[i].Mass>0) {e += P[i].Mass*(0.5*P[i].Vel.norm_sq()*All.cf_a2inv + CellP[i].InternalEnergy);}} return e;}
void ledger_log_hydro_event(int i, double dQ, double dW, double dt, int mode)
{
    double u51 = 1.0e51/UNIT_ENERGY_IN_CGS;
    if(fabs(dQ + dW) < 0.01*u51) {return;}
    static FILE *fd = NULL;
    if(!fd) {char fn[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(fn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sledger_events_%d.txt", All.OutputDir, ThisTask); fd = fopen(fn, "a");}
    if(!fd) {return;}
    fprintf(fd, "%.10g %d %llu %.6g %.6g %.6g %.4g %.4g %.4g %.4g %.4g %.4g %d %.4g\n", All.Time, mode, (unsigned long long) P[i].ID, P[i].Pos[0], P[i].Pos[1], P[i].Pos[2],
        P[i].Mass, CellP[i].Density, CellP[i].InternalEnergy, dQ/u51, dW/u51, dt, P[i].TimeBin, CellP[i].MaxSignalVel);
    fflush(fd);
}
/* at full syncs: E_kin, E_th, E_B (1e51 erg), cumulative channels since the first report, residual = d(E_kin+E_th) - sum(closure channels) */
void energy_ledger_report(void)
{
    if(All.HighestActiveTimeBin != All.HighestOccupiedTimeBin) {return;}
    ledger_mass_report();
    double loc[LG_N+3], glob[LG_N+3]; int i;
    for(i=0;i<LG_N;i++) {loc[i] = EnergyLedger[i];}
    loc[LG_N] = loc[LG_N+1] = loc[LG_N+2] = 0;
    for(i=0;i<NumPart;i++) {if(P[i].Type==0 && P[i].Mass>0) {loc[LG_N] += 0.5*P[i].Mass*P[i].Vel.norm_sq()*All.cf_a2inv; loc[LG_N+1] += P[i].Mass*CellP[i].InternalEnergy;
#ifdef MAGNETIC
        if(CellP[i].Density>0) {loc[LG_N+2] += 0.5*CellP[i].B.norm_sq()*(CellP[i].Density/P[i].Mass)/All.cf_atime;}
#endif
        }}
    MPI_Reduce(loc, glob, LG_N+3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask != 0) {return;}
    static FILE *fd = NULL; static double E0 = -1, EB0 = 0, L0[LG_N];
    double u51 = 1.0e51/UNIT_ENERGY_IN_CGS, E = glob[LG_N]+glob[LG_N+1];
    if(E0 < 0) {E0 = E; EB0 = glob[LG_N+2]; for(i=0;i<LG_N;i++) {L0[i] = glob[i];}}
    if(!fd)
    {
        char fn[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(fn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%senergy_ledger.txt", All.OutputDir);
        fd = fopen(fn, "a");
        if(fd) {fprintf(fd, "# time step E_kin E_th E_B dE dE_B residual"); for(i=0;i<LG_N;i++) {fprintf(fd, " %s", LedgerNames[i]);} fprintf(fd, "\n");}
    }
    if(!fd) {return;}
    double sum = 0; for(i=0;i<LG_N_CLOSURE;i++) {sum += glob[i]-L0[i];}
    fprintf(fd, "%.10g %lld %.8g %.8g %.8g %.8g %.8g %.8g", All.Time, (long long)All.NumCurrentTiStep, glob[LG_N]/u51, glob[LG_N+1]/u51, glob[LG_N+2]/u51, (E-E0)/u51, (glob[LG_N+2]-EB0)/u51, ((E-E0)-sum)/u51);
    for(i=0;i<LG_WAKE_N;i++) {fprintf(fd, " %.8g", (glob[i]-L0[i])/u51);}
    fprintf(fd, " %.0f\n", glob[LG_WAKE_N]-L0[LG_WAKE_N]); fflush(fd);
}
#endif

#include "../gravity/gpu_gravity_tree.h"   /* gpu_gravity_tree_mark_born_current */
#include "../mesh/neighbor_list.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../cooling/disk_betacool.h"
#include "../cooling/planet_heating.h"
#include "../solids/grain_promotion.h"
#include "../system/loop_routes.h"


/*! \file run.c
 *  \brief  iterates over timesteps, main loop
 */
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * heavily (adding/removing calls, re-ordering some routines, and
 * adding hooks to new elements such as particle splitting, as necessary)
 * for GIZMO by Phil Hopkins (phopkins@caltech.edu) and Mike Grudic (also
 * adding options needed for higher-order Runge-Kutta and Hermite integration)
 */


/* Forward declarations for cpu.txt force-print flag (defined below near
 * write_cpu_log; called from the step loop in run() above). */
extern "C" void gizmo_cpu_log_request_force_print(void);
extern "C" int  gizmo_cpu_log_consume_force_print(void);



/* --------------------------------------------------------------------------
 * Controlled-stop / bad-stop helper (no-MPI_Abort policy). See core/proto.h for
 * the contract. First-set wins; the local code is not cleared after collection.
 * The diagnostic is COPIED into owned static storage (callers may pass stack
 * buffers), so there is no lifetime requirement on the caller's reason string.
 * -------------------------------------------------------------------------- */
static int  ControlledStop_LocalCode  = 0;
static int  ControlledStop_GlobalCode = 0;
/* Owned static storage for the first-set local diagnostic. We COPY here rather
 * than store the caller's pointer: callers may pass stack buffers, so a stored
 * const char* would dangle. */
static char ControlledStop_LocalDiag[MAX_PATH_BUFFERSIZE_TOUSE] = {0};

void gizmo_request_controlled_stop(int code, const char *reason,
                                   const char *file, int line, const char *func)
{
    /* No MPI, no allocation, no Kokkos calls — safe inside per-particle
     * loops or device-dispatcher callers. First-set-wins; copy the diagnostic
     * into owned storage immediately (subsequent bad-state flow may clobber
     * the caller's buffer or fail before global polling). Threaded particle loops can reach this, so the
     * first-set-wins check and the copy are one critical section. */
#ifdef _OPENMP
#pragma omp critical(gizmo_controlled_stop_request)
#endif
    if(ControlledStop_LocalCode == 0) {
        ControlledStop_LocalCode = code;
        snprintf(ControlledStop_LocalDiag, MAX_PATH_BUFFERSIZE_TOUSE,
                 "%s (%s()/%s/line %d)",
                 reason ? reason : "(no reason given)",
                 func ? func : "(?)", file ? file : "(?)", line);
        /* Printed here by the requesting rank: the drain reports only rank 0's own reason. */
        printf("Controlled stop requested on task %d (code=%d): %s\n", ThisTask, code, ControlledStop_LocalDiag);
        fflush(stdout);
    }
}

void gizmo_collect_controlled_stop(void)
{
    int local = ControlledStop_LocalCode, global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    ControlledStop_GlobalCode = global;
}

int         gizmo_controlled_stop_code(void)         { return ControlledStop_GlobalCode; }
const char *gizmo_controlled_stop_local_reason(void) { return (ControlledStop_LocalCode != 0) ? ControlledStop_LocalDiag : NULL; }

/* Collective poll helper: run the Allreduce and return the global stop code.
 * Use ONLY at top-level control-flow points every rank reaches (e.g. early in
 * begrun after each setup phase, or the run-loop boundaries) so a flagging
 * rank's request is propagated and the caller can return/break to the clean
 * gizmo_kokkos_finalize() + MPI_Finalize() shutdown. */
int gizmo_poll_controlled_stop(void) { gizmo_collect_controlled_stop(); return gizmo_controlled_stop_code(); }

/* Graceful drain at an existing collective phase
 * boundary (no MPI_Abort). Call ONLY on the unconditional all-rank path -- in place of, or
 * immediately after, an existing MPI_Barrier / collective -- so every rank
 * reaches it in the same collective order. gizmo_collect_controlled_stop() is
 * itself an Allreduce(MAX); it synchronizes all ranks exactly like a barrier, so
 * used as a drop-in barrier replacement it adds the bad-stop poll WITHOUT adding
 * a collective. If ANY rank requested a bad stop earlier in the phase, every
 * rank prints a receipt and unwinds via the clean shutdown (kokkos finalize +
 * MPI_Finalize + nonzero exit) -- never MPI_Abort. No-op return otherwise. */
void gizmo_exit_bad_stop_if_requested(const char *poll_site)
{
    gizmo_collect_controlled_stop();
    if(gizmo_controlled_stop_code() == 0) { return; }
    report_memory_ledger("controlled-stop");  /* all ranks past the code!=0 check; show memory state at the stop */
    if(ThisTask == 0) {
        const char *r = gizmo_controlled_stop_local_reason();
        printf("Graceful bad-stop drained at phase boundary '%s' (code=%d): %s. "
               "Finalizing cleanly (no MPI_Abort).\n",
               poll_site ? poll_site : "(?)", gizmo_controlled_stop_code(),
               r ? r : "(reason set on other rank only)");
        fflush(stdout);
    }
    gizmo_kokkos_finalize();  /* must precede MPI_Finalize */
    MPI_Finalize();
    exit(1);                  /* small fixed nonzero; full code/reason printed above */
}

/* The reviewed last-resort termination (formerly gizmo_emergency_hold_reviewed,
 * an infinite scancel-wait hold + device fence -- itself a GH200 node-lock
 * amplifier) is now gizmo_fatal_hard_exit_reviewed in core/gizmo_fatal.cc: a
 * no-cleanup fail-fast _exit. This function's graceful (collective) counterpart
 * gizmo_exit_bad_stop_if_requested() above is the ONLY path that finalizes. */


/*! This routine contains the main simulation loop that iterates over
 * single timesteps. The loop terminates when the cpu-time limit is
 * reached, when a `stop' file is found in the output directory, or
 * when the simulation ends because we arrived at TimeMax.
 */

#ifdef TRANSPORT_SUBCYCLE
/* Establish the current step's global transport subcycle count before hydro_force()
   consumes All.Transport_Subcycle_dt_fraction (radiation-pressure slab factor and
   momentum cap) and before calculate_non_standard_physics() runs the sub-step loop. */
static void compute_transport_subcycle_count(void)
{
    double min_transport_dt_local = MAX_REAL_NUMBER, max_hydro_dt_local = 0;
    for(int idx : ActiveParticleList) {
        if(P[idx].Type != 0 || P[idx].Mass <= 0) continue;
        double hydro_dt = get_particle_timestep_in_physical(idx, P);
        if(CellP[idx].Transport_Dt_Subcycle > 0) {min_transport_dt_local = DMIN(min_transport_dt_local, (double)CellP[idx].Transport_Dt_Subcycle);}
        max_hydro_dt_local = DMAX(max_hydro_dt_local, hydro_dt);
    }
    double min_transport_dt_global, max_hydro_dt_global;
    MPI_Allreduce(&min_transport_dt_local, &min_transport_dt_global, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&max_hydro_dt_local, &max_hydro_dt_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    All.Transport_Subcycle_N = transport_subcycle_need(max_hydro_dt_global, min_transport_dt_global, TRANSPORT_SUBCYCLE);
    All.Transport_Subcycle_dt_fraction = 1.0 / (double)All.Transport_Subcycle_N;
    if(ThisTask == 0 && All.Transport_Subcycle_N > 1)
        printf("Transport subcycling: %d sub-steps (hydro_dt/transport_dt = %.1f)\n",
               All.Transport_Subcycle_N, max_hydro_dt_global / min_transport_dt_global);
}
#endif

void run(void)
{
    cpu_charge(CPU_MISC, measure_time());

    if(RestartFlag != 1)		/* need to compute forces at initial synchronization time, unless we restarted from restart files */
    {
        output_log_messages();

        domain_Decomposition(0, 0, 0, 0);

        set_non_standard_physics_for_current_time();

        compute_grav_accelerations();	/* compute gravitational accelerations for synchronous particles */

#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_reset_rearranged(); /* the start-up rearranges precede the first records */
#endif
#ifdef TRANSPORT_SUBCYCLE
        compute_transport_subcycle_count();
#endif
#if !(defined(GENERAL_RELATIVITY) && defined(GR_TEST_PARTICLE)) /* GR geodesic test particles: no hydro */
        compute_hydro_densities_and_forces();	/* densities, gradients, & hydro-accels for synchronous particles */
#endif
#ifdef GENERAL_RELATIVITY
        compute_initial_accelerations(); /* GR: seed HydroAccel/DtInternalEnergy from the initial fluxes (a first kick over a nominal step) */
#endif

        calculate_non_standard_physics();	/* source terms are here treated in a strang-split fashion */
#ifdef GRAVITY_HYBRID_OPENING_CRIT
        /* The first step's single Barnes-Hut pass (accel.cc) leaves the relative criterion without a scale: OldAcc is
           promoted from the latest walk only by a tree build, and the import is pruned against it.  So the next step
           builds, whatever its active fraction (an all-active first step already asks for that build unless
           TreeRebuild_ActiveFraction >= 1; under RANDOMIZE_GRAVTREE the request makes it a full decomposition). */
        if(All.TypeOfOpeningCriterion == 1) {TreeReconstructFlag = 1;}
#endif
    }
    else
    {
        /* The restart files carry the authoritative state -- particles, domains, the integer
         * timeline -- but not the tree the gravity walk actually reads: its GPU node mirror and
         * its installed foreign nodes are derived from that state and are rebuilt, never stored.
         * Build them once here, from what was just restored, so the first step can reuse a tree
         * the same way any other step does. Particle order and the domain assignment are left
         * exactly as they were read. The full drift is the standard precondition for a tree
         * build: a restart file written on the periodic timer can hold particles that were never
         * drifted to the sync point. */
        set_softenings();
        gizmo_full_drift_to(All.Ti_Current);
        int build_status = force_treebuild_gravity();
        if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD)
        {
            /* A particle lies outside the extent the restored domain was built on: re-measure it with a
             * full decomposition, without a refinement pass, and build on that. */
            if(ThisTask == 0) {printf("Restart tree build: a particle lies outside the restored domain extent; doing a full domain decomposition first.\n"); fflush(stdout);}
            domain_Decomposition(0, 0, 0, 1);
            gravity_clear_pending_motion_bounds();   /* noted against the top tree just replaced */
            build_status = force_treebuild_gravity();
            if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD) {endrun(91574);}
        }
        if(build_status == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE)
        {
            /* The restart restored the domain assignment but not the tree, so there is no usable
             * attachment record for any particle that has since crossed a top-leaf boundary.  Hand
             * those back to the ranks whose top-leaves they now sit in, without a refinement pass,
             * and rebuild. */
            if(ThisTask == 0) {printf("Restart tree build: restoring geometric particle ownership first.\n"); fflush(stdout);}
            domain_Decomposition_light(0, 0);
            const int retry_status = force_treebuild_gravity();
            if(retry_status < 0)
            {
                if(ThisTask == 0) {printf("Restart tree build still failed (status %d) after restoring particle ownership. Stopping.\n", retry_status); fflush(stdout);}
                endrun(91568);
                gizmo_exit_bad_stop_if_requested("run:restart_treebuild_retry");
            }
        }
        /* Same proof as the main-step build in gravtree.cc: a full drift ran
         * immediately above, so this tree's node geometry describes this time and
         * its mirror was filled from it.  Record it, or the first post-restart
         * step reads the tree as uncertified whenever the dynamic tree update
         * routes to the host -- which it does on the same candidate-count test
         * the gravity walk uses, so the sweep that would otherwise certify is
         * exactly what gets skipped.
         * Recorded AFTER the bad-stop drain below: force_treebuild can request a
         * controlled stop during GPU finalize / LET / pseudo handling and still
         * return, and a tree whose build asked to stop must never be recorded as
         * current -- not even for the few statements before the poll exits. */
        gizmo_exit_bad_stop_if_requested("run:restart_treebuild");
        if(gizmo_full_drift_ti() == All.Ti_Current) {gpu_gravity_tree_mark_born_current(All.Ti_Current);}
    }
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
    eos_limits_emit(1); /* what startup needed, before any step */
#endif

    while(1)			/* main timestep iteration loop */
    {
#if defined(OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS) && (defined(OUTPUT_ENERGY_STEP_TRACE) || defined(ENERGY_BUDGET_DIAGNOSTIC))
        {static long long n_prev = -1; if(n_prev >= 0 && ledger_step_ncalls() == n_prev) {LEDGER_STEP("end_of_step");} n_prev = ledger_step_ncalls();} /* mass trace for steps with no other checkpoint (pure gravity), stella_dev 43ef69a46/29ccc7c6a */
#endif
#if defined(KETJU_REGULARIZATION) && defined(OUTPUT_STAR_ENERGY_DIRECT_SUM)
        ketju_energy_diagnostic(); /* ETOT_INCODE: direct-sum star energy, printed at synchronised snapshot times */
#endif
        compute_statistics();	/* regular statistics outputs (like total energy) */
        cpu_charge(CPU_LOGMSG, measure_time());

        write_cpu_log();		/* output some CPU usage log-info (accounts for everything needed up to the current sync-point) */

        if((All.Ti_Current >= TIMEBASE) || (All.Time > All.TimeMax)) /* check whether we reached the final time */
        {
            if(ThisTask == 0) {printf("\nFinal time=%g reached. Simulation ends.\n", All.TimeMax);}
            gizmo_full_drift_to(All.Ti_Current); /* lazy-drift sync: restart + final snapshot need all-particle predicted state */
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
            rearrange_particle_sequence(); /* fold the last step's promoted grains into the gas block, so the restart carries their cells */
#endif
#ifdef KETJU_REGULARIZATION
            ketju_report_stats(1);
#endif
#ifdef TEST_KETJU_TREE_MOTION_AUDIT
            ketju_tree_audit_report();
#endif
#ifdef TEST_TREE_NODE_MOMENTUM_AUDIT
            tree_node_momentum_audit_report();
#endif
#ifdef TEST_TREE_NODE_BOX_AUDIT
            tree_node_box_audit_report();
#endif
            restart(0); /* write a restart file to allow continuation of the run for a larger value of TimeMax */
            if(All.Ti_lastoutput != All.Ti_Current) {savepositions(All.SnapshotFileCount++);} /* make a snapshot at the final time in case none has produced at this time; this will be overwritten if All.TimeMax is increased and the run is continued */
            break;
        }

        find_timesteps();		/* find-timesteps */
#ifdef KETJU_REGULARIZATION
        ketju_limit_timesteps(); /* chain particles to a shared timebin */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_limit_timesteps(); /* stars onto one bin */
#endif

        /* Controlled-stop check (Wave-CBE 2026-05-28). find_timesteps()
         * just ran gizmo_collect_controlled_stop() on every rank; if any
         * rank flagged a controlled-stop request earlier in the step
         * (currently only the STOP_WHEN_BELOW_MINTIMESTEP path in
         * get_timestep), all ranks now see the global code. Print +
         * break to main(), which runs gizmo_kokkos_finalize() +
         * MPI_Finalize() cleanly. NO restart written here: this is an
         * error condition (unphysical timestep), and writing a restart
         * at the error point would lock the user into the bad state +
         * clobber the prior good periodic restart. Recover from the
         * periodic restart files at run.cc:322 instead. */
        if(gizmo_controlled_stop_code() != 0) {
            if(ThisTask == 0) {
                const char *r = gizmo_controlled_stop_local_reason();
                printf("Controlled stop (code=%d): %s. Leaving run loop at "
                       "sync-point %lld, Time=%g. No restart written at the "
                       "error point -- recover from an earlier periodic "
                       "restart.\n",
                       gizmo_controlled_stop_code(),
                       r ? r : "(reason set on other rank only)",
                       (long long)All.NumCurrentTiStep, All.Time);
                fflush(stdout);
            }
            break;
        }

        {   /* the wake-ups in find_timesteps drifted the particles they woke to now: their positions and radii moved,
               which the neighbour indexes and the device leaf mirror must hear before anything walks (the Hermite pass below) */
            const int *woken = NULL;
            const int n_woken = particles_woken_last(&woken);
            gizmo_mark_kernel_radius_dirty_indices(woken, n_woken);
        }
        int TreeReconstructFlag_local = TreeReconstructFlag;
        /* Auto-rebuild guardrail.  force_add_element_to_tree
         * insertions stale the LET / pseudo-particle moments shipped on
         * the last full build.  When the global insertion count exceeds
         * 1% of TotNumPart, force a full rebuild on the next step.
         * Mass+CoM remain conserved so the bound is conservative; tighten
         * if a workload exposes drift in moment-sensitive diagnostics. */
        long long add_elem_calls_global = 0;
        MPI_Allreduce(&ForceAddElementToTree_CallsSinceBuild, &add_elem_calls_global,
                      1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(add_elem_calls_global > (long long)(0.01 * All.TotNumPart))
        {
            if(ThisTask == 0)
                printf("Tree insertion limit: %lld force_add_element_to_tree insertions since last build "
                       "(> 1%% of TotNumPart=%lld) -- forcing tree rebuild this step.\n",
                       add_elem_calls_global, (long long) All.TotNumPart);
            TreeReconstructFlag_local = 1;
        }
#ifdef HERMITE_INTEGRATION
        HermiteOnlyFlag = 1;
        gravity_tree();	/* re-compute gravitational accelerations for synchronous particles */
        HermiteOnlyFlag = 0;
#endif
        ESTEP_BEGIN(ESTEP_INT_KICK1);
        do_first_halfstep_kick();	/* half-step kick at beginning of timestep for synchronous particles */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_after_opening_kick(); /* the pair weights' opening shares; the records go */
#endif
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
        print_gas_conserved_totals();
#endif
        ESTEP_END(ESTEP_INT_KICK1);
        ESTEP_BEGIN(ESTEP_INT_NBODY);
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_integrate();        /* stars' mutual gravity over their step by RUMI++, chord velocities for the drift */
#endif
#ifdef KETJU_REGULARIZATION
        ketju_find_regions();    /* chain regions around massive stars/BHs */
        ketju_run_integration(); /* subtract tree pair force, run MSTAR, velocity trick; raises motion bounds */
        ketju_write_output();
#endif
        /* The kept neighbour index follows the kicked velocities before anything drifts on them. Every
           velocity change since the last kick -- the second half-kick and the end-of-step writers (winds,
           cooling back-reaction, sink drag) -- was to these same synchronous particles. */
        gpu_step_sidx_raise_motion(ActiveParticleList.data(), (int)ActiveParticleList.size());
        /* The steps just assigned froze new dilation factors, which set how fast these particles' kernel lengths
           now grow; the tree's nodes take that before anything drifts on it. */
        gravity_note_radius_growth_rates(ActiveParticleList.data(), (int)ActiveParticleList.size());
        {   /* and the particles a wake-up set moving differently (the gravity tree's bounds as well) */
            const int *woken = NULL;
            const int n_woken = particles_woken_last(&woken);
            gizmo_motion_bound_raise(woken, n_woken);
            gravity_note_radius_growth_rates(woken, n_woken);
        }
        /* Every bound raised this step reaches the other ranks' copies of the top-level tree here, before
           anything drifts on it: a copy drifted past this time under its old bound would stay too narrow for
           the interval it covered, and publishing afterwards could not widen it.  A raise made later in the
           next step reaches this rank's own tree and tile indexes at once, but the other ranks' copies only
           here: a loop later in that same step decides its exports against the older bound. */
        gravity_flush_pending_motion_bounds();
#ifdef TEST_KETJU_TREE_MOTION_AUDIT
        ketju_tree_audit_bounds();
#endif
        cpu_charge(CPU_KICKS, measure_time());

        ESTEP_END(ESTEP_INT_NBODY);
        ESTEP_BEGIN(ESTEP_INT_DRIFT);
        find_next_sync_point_and_drift();	/* find next synchronization point and drift particles to this time.
                                             * If needed, this function will also write an output file
                                             * at the desired time.
                                             */
        ESTEP_END(ESTEP_INT_DRIFT);
        cpu_charge(CPU_DRIFT, measure_time());
        {   /* new sync point: the gas SIDX is kept across the drift (every walk
             * reads it at the time of the search); the all-types SIDX is
             * released. domain_decomp boundary below triggers the full rebuild
             * via gpu_step_sidx_invalidate_full().
             *
             * Charged to its own bucket rather than left inside the enclosing
             * residual interval: its cost keys on the particle count, not on
             * how many particles are active, so a residual bucket hides it
             * exactly where it matters most. The span contains no
             * measure_time() chain call, so charging it as a child is
             * sufficient -- the enclosing chain call deducts it automatically. */
            const double t_sidx_start = my_second();
            const double child0_sidx = CPU_ChildCharged;
            gpu_step_sidx_invalidate();
            cpu_charge_child(CPU_SIDX_REFRESH,
                             cpu_minus_children(timediff(t_sidx_start, my_second()), child0_sidx));
        }
        output_log_messages();	/* write some info to log-files */
        cpu_charge(CPU_LOGMSG, measure_time());

        set_non_standard_physics_for_current_time();	/* update auxiliary physics for current time */
        cpu_charge(CPU_SNAPSHOT, measure_time());   /* dominated by external table reads */

        int reconstructed_tree = 0;
#if defined(SINGLE_STAR_SINK_DYNAMICS) || defined(GRAVITY_ACCURATE_FEWBODY_INTEGRATION) || defined(HERMITE_INTEGRATION)
        if(All.NumForcesSinceLastTreeBuild > All.TreeRebuild_ActiveFraction * All.TotNumPart) {TreeReconstructFlag_local = 1;}
#endif
        /* Rebuild the tree once this much of the system is active. GlobNumForceUpdate is already
           global, so folding this in here rather than testing it below costs nothing and keeps one
           flag, reduced once, as the single statement of whether a tree is wanted this step. */
        if(GlobNumForceUpdate > All.TreeRebuild_ActiveFraction * All.TotNumPart) {TreeReconstructFlag_local = 1;}
        /* Pick up a rebuild raised since the local copy was taken above. The drift/output in between
           can discard the tree (group finding on a snapshot does), and the reduce below overwrites
           the flag with that older copy, which would leave the reuse branch updating a tree that is
           no longer there. */
        if(TreeReconstructFlag) {TreeReconstructFlag_local = 1;}
        MPI_Allreduce(&TreeReconstructFlag_local, &TreeReconstructFlag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD); // if one process reconstructs the tree then everbody has to
        /* A particle drifted outside the domain extent needs the full decomposition, which re-measures it.
           Raised as 2 rather than 1 so the MAX reduction below also says whether this was the reason;
           every reader of the flag only tests it for nonzero. */
        if(DomainExtentOutgrownLocal) {DomainReconstructFlag = 2;}
        MPI_Allreduce(MPI_IN_PLACE, &DomainReconstructFlag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(DomainReconstructFlag == 2 && ThisTask == 0) {printf("Domain: a particle has drifted outside the extent the domain was built on; doing a full decomposition.\n"); fflush(stdout);}
        const int domain_cadence_reached = (GlobNumForceUpdate > All.DomainBuild_ActiveFraction * All.TotNumPart);
#ifdef RANDOMIZE_GRAVTREE
        /* The randomization is a change of the domain frame: it moves DomainCorner and DomainLen,
         * and DomainFac with them, and those are what turn a position into a Peano key and place
         * the top tree.  So a tree can only be built on a fresh random frame by a decomposition
         * that re-keys the particles onto it, which is what makes the decorrelation happen once
         * per scheduled rebuild, as the feature is for.  Two things therefore ask for a full
         * decomposition here: a request for a tree, and a domain step that would otherwise take
         * the lightweight repartition -- that path reuses the frame, yet it frees the tree and
         * asks for it to be rebuilt, which would stand a fresh tree on a stale frame.  The
         * in-call repair build in gravity_tree() is the one exception, and deliberately so: it
         * stays on the frame already in force.  Both flags are already reduced above, so every
         * rank derives the same answer.  The cost is that these runs give up reusing one
         * decomposition across several tree builds; the startup notice in begrun() says so. */
        if(TreeReconstructFlag || domain_cadence_reached) {DomainReconstructFlag = 1;}
#endif
        /* A decomposition always brings a new tree with it, but a new tree does not need a
         * decomposition: redistributing particles between tasks is a cost and balance question,
         * while how long a tree may be reused is an accuracy one.  The tree the rebuild below
         * produces stands on the decomposition already in place -- its extent, keys and top tree
         * are exactly the ones the reused tree was standing on, only the tree itself is fresher. */
        if(domain_cadence_reached || DomainReconstructFlag)
        {
            /* Under lazy-drift mode, move_particles only drifted ActiveParticleList;
             * non-active particles are still at their previous Ti_current. Domain
             * decomposition redistributes particles based on P[].Pos, and the
             * subsequent fresh SIDX build (post-invalidate_full) populates
             * compact_xyzh from P[].Pos — both require all-particles-at-time1.
             * Force a full eager drift before either decomp variant fires.
             * In eager mode this is a no-op (g_last_full_drift_Ti cache hit). */
            gizmo_full_drift_to(All.Ti_Current);
            domain_arm_step_prepay(1);   /* these also cost the step they are made for (domain.cc) */
#ifdef DOMAIN_LIGHTWEIGHT_REPARTITION
            /* Which of the two the step gets is a domain question.  This once keyed on
             * TreeReconstructFlag, so anything that merely wanted a fresh tree also suppressed the
             * lightweight repartition and bought the full decomposition; a tree request says
             * nothing about whether the top tree and the keys still describe the particles. */
            if(!DomainReconstructFlag) {domain_Decomposition_light(0, 1);}  /* lightweight repartition: reuse top tree, just rebalance */
            else
#endif
            {domain_Decomposition(0, 0, 1, 1);}  /* full decomposition needed */
            domain_arm_step_prepay(0);
            /* Cleared here rather than inside the decomposition, because the request is made to
               this loop: group finding raises it and then runs decompositions of its own, which
               would otherwise consume it and leave the tree storage it later frees unclaimed. */
            DomainReconstructFlag = 0;
            gravity_clear_pending_motion_bounds();
            reconstructed_tree = 1;
        }
        else if(TreeReconstructFlag)
        {
            /* Rebuild the tree, keeping the decomposition in place.  The build itself is left to
             * gravity_tree() below, which is where every build happens and which readies the
             * softenings the build reads.  The full drift is not required for the tree: it lets the
             * rebuilt tree be marked current for device-side gravity consumers, which otherwise
             * fall back to the host.  Domain steps do their own full drift before decomposing, and
             * get their active list from reconstruct_timebins(), so neither call belongs above. */
            gizmo_full_drift_to(All.Ti_Current);
            make_list_of_active_particles();
            gravity_clear_pending_motion_bounds();
            reconstructed_tree = 1;
        }
        else
        {
            /* update tree dynamically with kicks of last step so that it can be
             * reused. Charged to its own bucket: it only runs on reused-tree
             * steps, and on some of them its node drift covers the whole tree
             * whatever the number of active particles, so a residual bucket both
             * hides it and mixes it with unrelated per-step work. Same
             * child-charge argument as the spatial-index refresh above. */
            {
                const double t_tree_update_start = my_second();
                const double child0_tree_update = CPU_ChildCharged;
                force_update_tree();
                cpu_charge_child(CPU_FORCE_UPDATE_TREE,
                                 cpu_minus_children(timediff(t_tree_update_start, my_second()), child0_tree_update));
            }
            make_list_of_active_particles();	/* now we can set the new chain list of active particles */
        }

        if(reconstructed_tree) {
#ifdef GALSF_RESOLVEDISM_EVENT_LOGS
            single_star_sfr_windows_write(); /* sfr_rism.txt, tree-build steps only */
#endif
            /* Caches keyed on particle-slot identity are dropped by the
             * decomposition itself, not here: it re-indexes P[], and callers
             * outside this loop decompose too. See domain_particle_layout_changed. */
            /* Trigger a cpu.txt summary at the start of the NEXT iteration (when
             * write_cpu_log fires) — domain-decomp steps are inherently expensive,
             * a per-decomp summary is the most informative cheap-cadence sample. */
            gizmo_cpu_log_request_force_print();
        }

        /* Every rank arrives here together: the branch above is chosen from a globally summed
           active count and an all-reduced rebuild flag. A tree that could not be updated or
           rebuilt has already asked to stop, and walking it would hang rather than return, so
           drain the request here instead of carrying a broken tree into the force computation. */
        gizmo_exit_bad_stop_if_requested("run:after_tree_update");

#ifdef TEST_KETJU_TREE_MOTION_AUDIT
        if(!reconstructed_tree && !TreeMomentsStaleFlag) {ketju_tree_audit_nodes();} /* a refresh pending rewrites the nodes in this gravity call */
#endif
#ifdef TEST_TREE_NODE_MOMENTUM_AUDIT
#if (TEST_TREE_NODE_MOMENTUM_AUDIT > 1)
        if(!reconstructed_tree && (All.NumCurrentTiStep % 3 == 1)) {TreeMomentsStaleFlag = 1;} /* mode 2: a moment refresh every third step */
#endif
        if(!reconstructed_tree && !TreeMomentsStaleFlag) {tree_node_momentum_audit();} /* a build or refresh due rewrites the nodes in this gravity call */
#endif
#ifdef TEST_TREE_NODE_BOX_AUDIT
        if(!reconstructed_tree) {tree_node_box_audit();}
#endif
        ESTEP_BEGIN(ESTEP_INT_GRAV);
        compute_grav_accelerations();	/* compute gravitational accelerations for synchronous particles */
        ESTEP_END(ESTEP_INT_GRAV);
#ifdef TEST_KETJU_TREE_MOTION_AUDIT
        ketju_tree_audit_imports();
#endif

#ifdef DM_DISPERSION_LOOP_ACTIVE
/*
#ifdef PMGRID
        //if(All.Ti_Current == All.PM_Ti_endstep && get_random_number(1+All.Ti_Current) < 0.05) // compute the DM velocity dispersion around gas particles every 20 PM steps, should be sufficient ? not ideal for many applications, in fact, now only acts on active //
#else
        //if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) // only acts on top-level timebin -- only enable this if you are trying to radically reduce the number of operations of this mode //
#endif
*/
        {
            disp_density();
        }
#endif

        /* flag particles which will be feedback centers, so kernel lengths can be computed for them */
#ifdef GALSF_FB_MECHANICAL
        determine_where_SNe_occur(); // for mechanical FB models
        cpu_charge(CPU_SNIIHEATING, measure_time());
#endif
#ifdef GALSF_FB_THERMAL
        determine_where_addthermalFB_events_occur(); // (same, but for simple thermal feedback models)
        cpu_charge(CPU_SNIIHEATING, measure_time());
#endif

        LEDGER_STEP("pre_hydro_fb");
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_mark_closing_kick_expected(); /* this pass's records carry closing-kick shares */
#endif
#ifdef TRANSPORT_SUBCYCLE
        compute_transport_subcycle_count();
#endif
#if !(defined(GENERAL_RELATIVITY) && defined(GR_TEST_PARTICLE)) /* GR geodesic test particles: no hydro */
        ESTEP_BEGIN(ESTEP_INT_HYDRO);
        compute_hydro_densities_and_forces();	/* densities, gradients, & hydro-accels for synchronous particles */
        ESTEP_END(ESTEP_INT_HYDRO);
#endif
#ifdef DM_HEATING
        apply_dm_heating();  /* add continuous DM annihilation+decay heating into DtInternalEnergy (after hydro zeros it, before transport/cooling consumes it) */
        cpu_charge(CPU_COOLINGSFR, measure_time());
#endif

        ESTEP_BEGIN(ESTEP_INT_KICK2);
        do_second_halfstep_kick();	/* this does the half-step kick at the end of the timestep */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_after_closing_kick(); /* the pair weights' closing shares */
#endif
#ifdef TEST_PAIRFLUX_ADD_MASS_AND_WAKE
        test_pairflux_add_mass_and_wake();
#endif
        ESTEP_END(ESTEP_INT_KICK2);
        cpu_charge(CPU_KICKS, measure_time());

#if defined(GALSF) && defined(GALSF_FB_MECHANICAL)
        /* mechanical feedback after the closing kick: a step ending here closes with the forces of the gas it was taken in, not with a
           post-feedback pressure over half a step sized for the pre-feedback gas (which creates energy); the receivers' signal speed is
           raised at deposition, so the next step, which opens with this step's forces, is short */
        int mechanical_fb_this_step = (All.TotN_gas > 0);
#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
        mechanical_fb_this_step = mechanical_fb_this_step && (All.Dt_Since_LastFBCalc_Gyr >= All.Dt_Min_Between_FBCalc_Gyr); /* the cadence decision compute_stellar_feedback made this step */
#endif
        if(mechanical_fb_this_step)
        {
            LEDGER_STEP_BREAKDOWN("pre_feedback");
            ESTEP_BEGIN(ESTEP_FB_MECH);
#ifndef GALSF_FB_MECHANICAL_BEFORE_HYDRO_FORCES /* with it, deposited in the force call (compute_stellar_feedback) */
            LEDGER_FB(mechanical_fb_calc_toplevel());
#endif
#ifdef SNE_BROADCAST_TIMESTEP
            sne_causal_wake(); /* gas the SNe of this step can reach before its step ends is woken */
#endif
            ESTEP_END(ESTEP_FB_MECH);
            LEDGER_STEP_BREAKDOWN("post_feedback");
            gizmo_exit_bad_stop_if_requested("run:after_mechanical_fb"); cpu_charge(CPU_SNIIHEATING, measure_time());
        }
#ifdef RESOLVED_ISM_FB_AFTER_CLOSING_KICK
        if(All.TotN_gas > 0) {resolved_ism_fb_after_closing_kick();} /* the rest of the feedback, then the hydro pass again if a deposit asks */
#endif
#endif

        LEDGER_STEP("post_hydro_fb"); /* after the mechanical feedback, which runs after the closing kick */
        calculate_non_standard_physics();	/* source terms are here treated in a strang-split fashion (sinks, cooling, FoF, RT subcycle) */
#ifdef TEST_GAS_ENERGY_LEDGER_OUTPUT
        energy_ledger_report();
#endif
        ESTEP_REPORT(); /* energy step trace: window closure; E_tot at full syncs */

#ifdef HERMITE_INTEGRATION // we do a prediction step using the saved "old" pos, accel and jerk from the beginning of the timestep. Then we recompute accel and jerk and do the correction
        do_hermite_prediction();
        cpu_charge(CPU_KICKS, measure_time());
        HermiteOnlyFlag = 2;
        gravity_tree();	/* re-compute gravitational accelerations for synchronous particles */
        HermiteOnlyFlag = 0;
        do_hermite_correction();
        cpu_charge(CPU_KICKS, measure_time());
#endif
#ifdef KETJU_REGULARIZATION
        ketju_finish_step(); /* chain-external field for the next find_timesteps */
#endif
#ifdef TEST_RESTART_AT_STEP
        if((RestartFlag == 0 || RestartFlag == 2) && All.NumCurrentTiStep == (TEST_RESTART_AT_STEP)) {restart(0); endrun(0);} /* restart files part-way through the long steps */
#endif
        /* Check whether we need to interrupt the run */
        int stopflag = 0;
        if(ThisTask == 0)
        {
            static double t_last_stopcheck = -1;
            double t_now = MPI_Wtime();
            if((t_last_stopcheck < 0) || (t_now - t_last_stopcheck >= STOP_FILE_CHECK_MIN_WALL_SECONDS))
            {
                t_last_stopcheck = t_now;
                FILE *fd;
                char stopfname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
                snprintf(stopfname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sstop", All.OutputDir);
                if((fd = fopen(stopfname, "r")))	/* Is the stop-file present? If yes, interrupt the run. */
                {
                    fclose(fd);
                    stopflag = 1;
                    unlink(stopfname);
                }
            }

            if(CPUThisRun > 0.85 * All.TimeLimitCPU)	/* are we running out of CPU-time ? If yes, interrupt run. */
            {
                printf("reaching time-limit. stopping.\n");
                stopflag = 2;
            }
        }

        MPI_Bcast(&stopflag, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if(stopflag)
        {
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
            rearrange_particle_sequence(); /* fold this step's promoted grains into the gas block, so the restart carries their cells */
#endif
            restart(0);		/* write restart file */
            MPI_Barrier(MPI_COMM_WORLD);

            if(stopflag == 2 && ThisTask == 0)
            {
                FILE *fd;
                char contfname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
                snprintf(contfname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%scont", All.OutputDir);
                if((fd = fopen(contfname, "w")))
                    fclose(fd);

                if(All.ResubmitOn)
                    execute_resubmit_command();
            }
            return;
        }

        if(ThisTask == 0)
        {
            /* is it time to write one of the regularly space restart-files? */
            if((CPUThisRun - All.TimeLastRestartFile) >= All.CpuTimeBetRestartFile)
            {
                All.TimeLastRestartFile = CPUThisRun;
                stopflag = 3;
            }
            else
                stopflag = 0;
        }

        MPI_Bcast(&stopflag, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if(stopflag == 3)
        {
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
            rearrange_particle_sequence(); /* as above */
#endif
            restart(0);		/* write an occasional restart file */
            stopflag = 0;
            All.TimeLastRestartFile += report_time();
        }

        report_memory_usage(&HighMark_run, "RUN");

    }

}



void set_non_standard_physics_for_current_time(void)
{
#if defined(COOLING) && !defined(CHIMES)
    /* set UV background for the current time */
    IonizeParams();
#endif

#if defined(COOL_METAL_LINES_BY_SPECIES) && !defined(CHIMES) && !defined(SGCHEM)
    /* load the metal-line cooling tables appropriate for the UV background */
    if(All.ComovingIntegrationOn) {LoadMultiSpeciesTables();}
#endif

#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF)
    update_stellarnumber_and_timedistribofstarformation();
#endif
}



void calculate_non_standard_physics(void)
{
#ifdef PARTICLE_EXCISION
    apply_excision();
#endif


#if defined(TURB_DRIVING) && defined(TURB_DRIVING_SPECTRUMGRID)
    if(All.Time >= All.TimeNextTurbSpectrum) {powerspec_turb(All.FileNumberTurbSpectrum++); All.TimeNextTurbSpectrum += All.TimeBetTurbSpectrum;}
#endif


#ifdef SINK_PARTICLES /***** sink accretion and feedback *****/
    cpu_charge(CPU_MISC, measure_time());
#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
    if(All.Dt_Since_LastFBCalc_Gyr >= All.Dt_Min_Between_FBCalc_Gyr)
#endif
    {
        sink_accretion();
#ifdef SINK_WIND_SPAWN
        double Max_Unspawned_MassUnits_fromSink_global;
        MPI_Allreduce(&Max_Unspawned_MassUnits_fromSink, &Max_Unspawned_MassUnits_fromSink_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(Max_Unspawned_MassUnits_fromSink_global > 1)
        {
            spawn_sink_wind_feedback();
            rearrange_particle_sequence();
            Max_Unspawned_MassUnits_fromSink=Max_Unspawned_MassUnits_fromSink_global=0.;
        }
#if defined(GALSF_FB_MECHANICAL_SNE_SPAWN)
        {int i; for(i=0;i<NumPart;i++) {if(P[i].Type != 4) {continue;}
            double n_unspawned = P[i].unspawned_wind_mass / ((SINK_WIND_SPAWN)*target_mass_for_wind_spawning(i)); // number of spawned gas cells that can be made from the mass in the reservoir
            if(n_unspawned> Max_Unspawned_MassUnits_fromSink) {Max_Unspawned_MassUnits_fromSink = n_unspawned;} // track the maximum integer number of elements this sink could spawn
        }}
#endif
#endif
        gizmo_exit_bad_stop_if_requested("run:after_sinks"); cpu_charge(CPU_SINKS, measure_time());
    }
#endif


#if (defined(SINK_PARTICLES) || defined(GALSF_SUBGRID_WINDS)) && defined(FOF)
    if(All.Time >= All.TimeNextOnTheFlyFoF) {gizmo_full_drift_to(All.Ti_Current); fof_fof(-1); /* this will find new sink seed halos and/or assign host halo masses for the variable wind model */
        if(All.ComovingIntegrationOn) {All.TimeNextOnTheFlyFoF *= All.TimeBetOnTheFlyFoF;} else {All.TimeNextOnTheFlyFoF += All.TimeBetOnTheFlyFoF;}}
#endif
#ifdef SUBFIND_HBT
    hbt_run_cadence();
#endif
#ifdef RADTRANSFER
    /* Under TRANSPORT_SUBCYCLE, standalone RT chemistry (when not subcycled with cooling)
       runs here before the subcycle topology build, while rt_source_injection() runs after
       the subcycle loop and all current-step cooling/chemistry below so newly injected
       photons are transported by the next sync's sub-steps rather than one step early.
       Non-subcycle builds: unchanged. */
    cpu_charge(CPU_MISC, measure_time());
#if defined(RT_SOURCE_INJECTION) && !defined(TRANSPORT_SUBCYCLE)
    {
        int flag; flag=1;
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
        flag = Flag_FullStep; /* for continous injection, requires all sources and gas be active synchronously or else 2x-counts */
#endif
#if !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
        ESTEP_BEGIN(ESTEP_RT_INJECT);
        if(flag) {rt_source_injection();} /* source injection into neighbor gas particles (only on full timesteps, if using non-discrete scheme) */
        ESTEP_END(ESTEP_RT_INJECT);
#endif
    }
#endif
#if defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)))
#if !(defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING))
    rt_update_chemistry(); /* the ionization states, when no cooling chemistry evolves them (none, or grackle's tables). with subcycled cooling it runs in the sub-steps instead, below */
#ifdef OUTPUT_ADDITIONAL_RUNINFO
    if(Flag_FullStep) {rt_write_chemistry_stats();}
#endif
#endif
#endif
    gizmo_exit_bad_stop_if_requested("run:after_rt_nonflux"); cpu_charge(CPU_RTNONFLUXOPS, measure_time());
#endif // RADTRANSFER block

#ifdef GALSF_FB_PHOTOIONIZATION_PER_DIRECTION
    /* per-direction Stromgren photoionisation around single stars: after the closing kick, this step's feedback deposits and the sink
       pass, right before the cooling that reads its marks, so the fronts are solved in the gas the cooling then acts on */
    int photoionization_this_step = (All.TotN_gas > 0);
#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
    photoionization_this_step = photoionization_this_step && (All.Dt_Since_LastFBCalc_Gyr >= All.Dt_Min_Between_FBCalc_Gyr); /* the cadence decision compute_stellar_feedback made this step */
#endif
    if(photoionization_this_step)
    {
        cpu_charge(CPU_MISC, measure_time());
        ESTEP_BEGIN(ESTEP_PHOTOION);
        photoionization_per_direction();
        ESTEP_END(ESTEP_PHOTOION);
        gizmo_exit_bad_stop_if_requested("run:after_photoionization"); cpu_charge(CPU_HIIHEATING, measure_time());
    }
#endif

#ifdef TRANSPORT_SUBCYCLE
    /* Build the topology the subcycle consumes (active list + gas ghost pool +
       shared symmetric CSR) — AFTER sink accretion / wind spawning / rearrange
       and the RT block above, so nothing mutates the particle array or the
       ghost lifecycle between this build and the end of the loop. */
    transport_subcycle_prepare_topology();
    for(int transport_sub = 0; transport_sub < All.Transport_Subcycle_N; transport_sub += transport_subcycle_round_step()) {
    gizmo_exit_bad_stop_if_requested("run:transport_subcycle_substep");
    cpu_charge(CPU_TRANSPORT_SYNC, measure_time());   /* the stop poll is collective: what it holds is the wait for the slowest rank's previous sub-step */
    /* --- recompute transport fluxes every sub-step and apply kick --- */
    transport_subcycle_exchange_fluxes(transport_sub);
    transport_subcycle_kick(transport_sub);
#endif

#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    /* save DtInternalEnergy before cooling (it gets overwritten with CGS-converted value inside cooling).
       Restore the original code-units value before each sub-step so the CGS conversion isn't applied twice. */
    {
#ifndef COOLING_OPERATOR_SPLIT
        for(int idx : ActiveParticleList) {
            if(P[idx].Type == 0 && P[idx].Mass > 0)
                CellP[idx].Dt_Transport_Subcycle_Saved = CellP[idx].DtInternalEnergy;
        }
#endif
#if defined(RT_CHEM_PHOTOION) && defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)
        rt_update_chemistry(); /* grackle's tables do not evolve the ionization states: advance them with each sub-step's radiation, over that sub-step, before grackle cools with them */
#endif
        cooling_parent_routine();
#ifndef COOLING_OPERATOR_SPLIT
        for(int idx : ActiveParticleList) {
            if(P[idx].Type == 0 && P[idx].Mass > 0)
                CellP[idx].DtInternalEnergy = CellP[idx].Dt_Transport_Subcycle_Saved;
        }
#endif
    }
    gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr"); cpu_charge(CPU_COOLINGSFR, measure_time());
#endif

#ifdef TRANSPORT_SUBCYCLE
    } /* end transport subcycle loop */
    /* Free the subcycle topology built by transport_subcycle_prepare_topology()
       above (active list + shared CSR + gas ghost pool). */
    gizmo_sym_neighbor_list_free();
    ghost_exchange_cleanup();
    cpu_charge(CPU_TRANSPORT_TOPO, measure_time());
#if defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    /* zero DtInternalEnergy after the subcycle loop — the hydro work has been fully applied across all sub-steps */
    for(int idx : ActiveParticleList) {
        if(P[idx].Type == 0 && P[idx].Mass > 0 && CellP[idx].CoolingIsOperatorSplitThisTimestep==0)
            CellP[idx].DtInternalEnergy = 0;
    }
#endif
#if defined(RT_CHEM_PHOTOION) && defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0) && defined(TRANSPORT_SUBCYCLE_COOLING) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    if(Flag_FullStep) {rt_write_chemistry_stats();} /* after the sub-steps that advanced the ionization states */
#endif
#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING)
    cpu_charge(CPU_COOLINGSFR, measure_time());
#endif
#endif

#ifdef NUCLEAR_NETWORK
    nuclear_parent_routine(); // nuclear burning (operator-split, before cooling; fixup is done inside on compact arrays) //
    gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr"); cpu_charge(CPU_COOLINGSFR, measure_time());
#endif

#if defined(TEST_SKIP_COOLING_AND_CHEMISTRY_UPDATE) && (!defined(COOLING_OPERATOR_SPLIT) || defined(TRANSPORT_SUBCYCLE_COOLING))
#error "TEST_SKIP_COOLING_AND_CHEMISTRY_UPDATE needs COOLING_OPERATOR_SPLIT (else the hydro work is applied by the cooling) and no TRANSPORT_SUBCYCLE_COOLING"
#endif
#if defined(COOLING) && !defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(TEST_SKIP_COOLING_AND_CHEMISTRY_UPDATE)
    ESTEP_BEGIN(ESTEP_COOLING);
    LEDGER_BRACKET(LG_COOL, cooling_parent_routine());
    ESTEP_END(ESTEP_COOLING); // top-level cooling and chemistry subroutine //
    gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr"); cpu_charge(CPU_COOLINGSFR, measure_time()); // finish time calc for SFR+cooling
#endif
#ifdef COOL_DISK_BETA
    disk_betacool_parent_routine(); // simple beta-cooling for disk problems (mutually exclusive with COOLING) //
    gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr"); cpu_charge(CPU_COOLINGSFR, measure_time());
#endif
#ifdef CBE_INTEGRATOR_COLLISIONS
    cbe_collision_parent_routine(); // operator-split intra-cell CBE collision operators (relax basis DF toward local Maxwellian, etc.) //
    gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr"); cpu_charge(CPU_COOLINGSFR, measure_time());
#endif
#ifdef COOL_PLANET_HEATING
    planet_heating_parent_routine(); // radiogenic decay + accretional background heating for solid bodies //
    gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr"); cpu_charge(CPU_COOLINGSFR, measure_time());
#endif

#if defined(TRANSPORT_SUBCYCLE) && defined(RADTRANSFER) && defined(RT_SOURCE_INJECTION) && !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
    /* The sub-steps and current-step cooling/chemistry above have finished advancing the step that ends now:
       inject the sources' photons for the coming step here (after ghost_exchange_cleanup() and every
       current-step radiation consumer, and before star formation) so they are transported by the next sync's
       sub-steps, as the half-kick scheme does without subcycling. */
    cpu_charge(CPU_MISC, measure_time());
    {
        int flag = 1;
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
        flag = Flag_FullStep;
#endif
        if(flag) {rt_source_injection();}
    }
    gizmo_exit_bad_stop_if_requested("run:after_rt_source_injection"); cpu_charge(CPU_RTNONFLUXOPS, measure_time());
#endif


#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
    grain_promotion_parent_routine();
#endif
#ifdef GALSF /* star/sink particle formation */
    LEDGER_STEP("pre_star_formation");
    ESTEP_BEGIN(ESTEP_SF);
    LEDGER_BRACKET(LG_SF, star_formation_parent_routine());
    ESTEP_END(ESTEP_SF); // top-level star formation routine (because this involves common particle conversions, want to keep this at end of this subroutine) //
    LEDGER_STEP("post_star_formation");
    gizmo_exit_bad_stop_if_requested("run:after_cooling_sfr"); cpu_charge(CPU_COOLINGSFR, measure_time()); // finish time calc for SFR+cooling
#endif

#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    int i; for (int i : ActiveParticleList){if(P[i].Type == 5 && P[i].do_gas_search_this_timestep){P[i].dt_since_last_gas_search = 0;}}
#endif

}



void compute_statistics(void)
{
    if((All.Time - All.TimeLastStatistics) >= All.TimeBetStatistics)
    {
        /* Lazy-drift global-read sync: energy_statistics sums predicted state
         * (VelPred, InternalEnergyPred, Density) over ALL gas particles. Under
         * lazy drift, particles not recently touched as neighbors still carry
         * their previous-Ti_current predicted state — the global reduction
         * would mix particles at different times. Drift everyone to the
         * current sync time so the reduction is consistent. Under eager mode
         * the call is a fast no-op (g_last_full_drift_Ti cache hit). Gated
         * on TimeBetStatistics so this doesn't fire every step. */
        gizmo_full_drift_to(All.Ti_Current);
        energy_statistics();	/* compute and output energy statistics */
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
        eos_limits_emit(0);
#endif
#if defined(CBE_INTEGRATOR) && (defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO))
        /*  emit per-output-interval CBE diagnostic line and
         * reset the per-rank accumulators. Co-located with energy_statistics
         * cadence so the cbe_diagnostics.txt line number matches energy.txt. */
        cbe_step_diagnostics_emit();
        cbe_step_diagnostics_reset();
#endif
        All.TimeLastStatistics += All.TimeBetStatistics;
    }
}



void execute_resubmit_command(void)
{
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s", All.ResubmitCommand);
    system(buf);
}



/*! This function finds the next synchronization point of the system
 * (i.e. the earliest point of time any of the particles needs a force
 * computation), and drifts the system to this point of time.  If the
 * system drifts over the desired time of a snapshot file, the
 * function will drift to this moment, generate an output, and then
 * resume the drift.
 */
void find_next_sync_point_and_drift(void)
{
  int n, i, prev;
  integertime dt_bin, ti_next_for_bin, ti_next_kick, ti_next_kick_global;
  int highest_active_bin, highest_occupied_bin;
  double timeold;

  timeold = All.Time;

  All.NumCurrentTiStep++;	/* we are now moving to the next sync point */

  /* find the next kick time */
  for(n = 0, ti_next_kick = TIMEBASE, highest_occupied_bin = 0; n < TIMEBINS; n++)
    {
      if(TimeBinCount[n])
	{
	  if(n > 0)
	    {
	      highest_occupied_bin = n;
	      dt_bin = GET_INTEGERTIME_FROM_TIMEBIN(n);
	      ti_next_for_bin = (All.Ti_Current / dt_bin) * dt_bin + dt_bin;	/* next kick time for this timebin */
	    }
	  else
	    {
	      dt_bin = 0;
	      ti_next_for_bin = All.Ti_Current;
	    }

	  if(ti_next_for_bin < ti_next_kick)
	    ti_next_kick = ti_next_for_bin;
	}
    }

  MPI_Allreduce(&ti_next_kick, &ti_next_kick_global, 1, MPI_TYPE_TIME, MPI_MIN, MPI_COMM_WORLD);

  while(ti_next_kick_global >= All.Ti_nextoutput && All.Ti_nextoutput >= 0)
    {
        All.Ti_Current = All.Ti_nextoutput;

        if(All.ComovingIntegrationOn) {All.Time = All.TimeBegin * exp(All.Ti_Current * All.Timebase_interval);}
            else {All.Time = All.TimeBegin + All.Ti_Current * All.Timebase_interval;}

        set_cosmo_factors_for_current_time();

        move_particles(All.Ti_nextoutput);
        gizmo_exit_bad_stop_if_requested("run:after_drift"); cpu_charge(CPU_DRIFT, measure_time());

        /* Potential is computed by the unified gravity tree walk
         * (gravtree.cc with EVALPOTENTIAL).  COMPUTE_POTENTIAL_ENERGY and
         * OUTPUT_POTENTIAL now imply EVALPOTENTIAL via precompiler_logic.h, so
         * P[i].Potential is current after the most recent gravity walk and
         * stays drifted continuously under ADAPTIVE_TREEFORCE_UPDATE.  The
         * legacy compute_potential() (gravity/potential.cc) and
         * OUTPUT_RECOMPUTE_POTENTIAL flag are retired. */
        gizmo_full_drift_to(All.Ti_Current); /* lazy-drift sync: snapshot writes all-particle predicted state */
#ifdef KETJU_REGULARIZATION
        ketju_swap_output_velocities(); /* members ending their step here: write the MSTAR velocity */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_swap_output_state();  /* stars on a RUMI++ step: its state at the output, not the chord */
#endif
        savepositions(All.SnapshotFileCount++);	/* write snapshot file */
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_swap_output_state();
#endif
#ifdef KETJU_REGULARIZATION
        ketju_swap_output_velocities();
#endif
        All.Ti_nextoutput = find_next_outputtime(All.Ti_nextoutput + 1);
    }


  All.Previous_Ti_Current = All.Ti_Current;
  All.Ti_Current = ti_next_kick_global;

  if(All.ComovingIntegrationOn) {All.Time = All.TimeBegin * exp(All.Ti_Current * All.Timebase_interval);}
    else {All.Time = All.TimeBegin + All.Ti_Current * All.Timebase_interval;}

  set_cosmo_factors_for_current_time();
  gizmo_gpu_sync_all();
#ifdef BOX_SHEARING
    calc_shearing_box_pos_offset();
#endif

#ifdef GR_TABULATED_COSMOLOGY_G
  All.G = All.Gini * dGfak(All.Time);
#endif

  All.TimeStep = All.Time - timeold;

  /* mark the bins that will be active */
  for(n = 1, TimeBinActive[0] = 1, NumForceUpdate = TimeBinCount[0], highest_active_bin = 0; n < TIMEBINS; n++)
    {
      dt_bin = GET_INTEGERTIME_FROM_TIMEBIN(n);
      if((ti_next_kick_global % dt_bin) == 0)
	{
	  TimeBinActive[n] = 1;
	  NumForceUpdate += TimeBinCount[n];
	  if(TimeBinCount[n])
	    highest_active_bin = n;
	}
      else
	TimeBinActive[n] = 0;
    }

  /* Snapshot the count the coming step will actually integrate, before star formation,
   * sink swallows or merges can add to the live counter. Routing decisions that run
   * before make_list_of_active_particles rebuilds the list read this, not NumForceUpdate. */
  NumForceUpdateAtSyncPoint = NumForceUpdate;

  sumup_large_ints(1, &NumForceUpdate, &GlobNumForceUpdate);
  All.NumForcesSinceLastTreeBuild += GlobNumForceUpdate;
  {   /* one reduction for three bins: the highest active and highest occupied, and (negated, so the maximum is the minimum) the lowest occupied */
      int lowest_occupied_bin = TIMEBINS; for(n = 0; n < TIMEBINS; n++) {if(TimeBinCount[n] > 0) {lowest_occupied_bin = n; break;}}
#ifdef GALSF_FB_PHOTOIONIZATION_PER_DIRECTION
      /* any ionising source active on this step rides this reduction */
      int bins_loc[4] = {highest_active_bin, highest_occupied_bin, -lowest_occupied_bin, photoion_active_sources_local()}, bins_glob[4];
      MPI_Allreduce(bins_loc, bins_glob, 4, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      photoion_set_any_active(bins_glob[3]);
#else
      int bins_loc[3] = {highest_active_bin, highest_occupied_bin, -lowest_occupied_bin}, bins_glob[3];
      MPI_Allreduce(bins_loc, bins_glob, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
      All.HighestActiveTimeBin = bins_glob[0]; All.HighestOccupiedTimeBin = bins_glob[1]; LowestOccupiedTimeBinGlobal = -bins_glob[2];
  }

  if(GlobNumForceUpdate == All.TotNumPart)
    {
      Flag_FullStep = 1;
      if(All.HighestActiveTimeBin != All.HighestOccupiedTimeBin)
	{
	  if(ThisTask == 0) {printf("Something is wrong with the time bins (HighestActiveTimeBin=%d != HighestOccupiedTimeBin=%d)\n", All.HighestActiveTimeBin, All.HighestOccupiedTimeBin); fflush(stdout);}
	  endrun(90001001);
	  gizmo_exit_bad_stop_if_requested("run:timebins_inconsistent");  /* symmetric (post-Allreduce bins): all ranks poll together */
	}
    }
  else
    Flag_FullStep = 0;




  /* move the new set of active/synchronized particles. Note: We do not yet call make_list_of_active_particles(), since we
   * may still need to old list in the dynamic tree update */
  /* drift_particle modifies KernelRadius — batch-mark h-dirty for SIDX. */
  std::vector<int> _drift_marked;
  /* Collect the active particles first, then drift them.  drift_particle reads and
   * writes only its own particle's entries, so the two passes do exactly what the
   * single interleaved loop did, in the same order, and the drift is then free to
   * run in parallel.  The collection stays a walk over the occupied bins and their
   * active lists, which is what a step with a handful of active particles needs --
   * it must not become a sweep over every particle on the rank. */
  for(n = 0, prev = -1; n < TIMEBINS; n++)
    {if(TimeBinActive[n]) {for(i = FirstInTimeBin[n]; i >= 0; i = NextInTimeBin[i]) {_drift_marked.push_back(i);}}}
  const int n_drift = (int)_drift_marked.size();
  drift_particles_batch(_drift_marked.data(), n_drift, All.Ti_Current);
  if(!_drift_marked.empty()) {
      gizmo_mark_kernel_radius_dirty_indices(_drift_marked.data(), (int)_drift_marked.size());
  }
#ifdef KETJU_REGULARIZATION
  ketju_set_final_velocities(); /* MSTAR velocities after the drift (velocity trick) */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
  rumi_finish_drift();          /* stars ending their RUMI++ step: its position and velocity */
#endif

}


void make_list_of_active_particles(void)
{
    ActiveParticleList.clear();
    for(int n = 0; n < TIMEBINS; n++)
    {
        if(TimeBinActive[n])
        {
            for(int i = FirstInTimeBin[n]; i >= 0; i = NextInTimeBin[i])
            {
                if(P[i].Mass > 0) {ActiveParticleList.push_back(i);}
            }
        }
    }
}





/*! this function returns the next output time that is equal or larger to
 *  ti_curr
 */
integertime find_next_outputtime(integertime ti_curr)
{
  long long i, iter = 0;
  integertime ti, ti_next;
  double next, time;

  DumpFlag = 1;
  ti_next = -1;


  if(All.OutputListOn)
    {
      for(i = 0; i < All.OutputListLength; i++)
	{
	  time = All.OutputListTimes[i];

	  if(time >= All.TimeBegin && time <= All.TimeMax)
	    {
	      if(All.ComovingIntegrationOn) {ti = (integertime) (log(time / All.TimeBegin) / All.Timebase_interval);}
          else {ti = (integertime) ((time - All.TimeBegin) / All.Timebase_interval);}

	      if(ti >= ti_curr)
		{
		  if(ti_next == -1)
		    {
		      ti_next = ti;
		      DumpFlag = All.OutputListFlag[i];
		      if(i > All.SnapshotFileCount) {All.SnapshotFileCount = i;}
		    }

		  if(ti_next > ti)
		    {
		      ti_next = ti;
		      DumpFlag = All.OutputListFlag[i];
		      if(i > All.SnapshotFileCount) {All.SnapshotFileCount = i;}
		    }
		}
	    }
	}
    }
  else
    {
      if(All.ComovingIntegrationOn)
	{
	  if(All.TimeBetSnapshot <= 1.0)
	    {
	      printf("TimeBetSnapshot > 1.0 required for your simulation.\n");
	      endrun(13123);
	    }
	}
      else
	{
	  if(All.TimeBetSnapshot <= 0.0)
	    {
	      printf("TimeBetSnapshot > 0.0 required for your simulation.\n");
	      endrun(13123);
	    }
	}
      time = All.TimeOfFirstSnapshot;

      iter = 0;

      while(time < All.TimeBegin)
	{
	  if(All.ComovingIntegrationOn)
	    time *= All.TimeBetSnapshot;
	  else
	    time += All.TimeBetSnapshot;

	  iter++;

	  if(iter > 10000000000)
	    {
          printf("Can't determine next output time. iter=%lld time=%g All.TimeBegin=%g All.TimeBetSnapshot=%g All.TimeOfFirstSnapshot=%g \n",iter,time,All.TimeBegin,All.TimeBetSnapshot,All.TimeOfFirstSnapshot);
	      endrun(110);
	    }
	}
      while(time <= All.TimeMax)
	{
	  if(All.ComovingIntegrationOn) {ti = (integertime) (log(time / All.TimeBegin) / All.Timebase_interval);}
        else {ti = (integertime) ((time - All.TimeBegin) / All.Timebase_interval);}

	  if(ti >= ti_curr)
	    {
	      ti_next = ti;
	      break;
	    }

	  if(All.ComovingIntegrationOn)
	    time *= All.TimeBetSnapshot;
	  else
	    time += All.TimeBetSnapshot;

	  iter++;

	  if(iter > 10000000000)
	    {
          printf("Can't determine next output time. iter=%lld time=%g All.TimeBegin=%g All.TimeMax=%g All.TimeBetSnapshot=%g All.TimeOfFirstSnapshot=%g All.Timebase_interval=%g \n",iter,time,All.TimeBegin,All.TimeMax,All.TimeBetSnapshot,All.TimeOfFirstSnapshot,All.Timebase_interval);
	      endrun(111);
	    }
	}
    }


  if(ti_next == -1)
    {
      ti_next = 2 * TIMEBASE;	/* this will prevent any further output */
      if(ThisTask == 0) {printf("\nThere is no valid time for a further snapshot file.\n");}
    }
  else
    {
      if(All.ComovingIntegrationOn) {next = All.TimeBegin * exp(ti_next * All.Timebase_interval);}
      else {next = All.TimeBegin + ti_next * All.Timebase_interval;}

      if(ThisTask == 0) {printf("\nSetting next time for snapshot file to Time_next= %.16g  (DumpFlag=%d)\n", next, DumpFlag);}

    }

  return ti_next;
}




/*! This routine writes for every synchronisation point in the timeline information to two log-files:
 * In FdInfo, we just list the timesteps that have been done, while in
 * FdTimebins we inform about the distribution of particles over the timebins, and which timebins are active on this step.
 * code is stored.
 */
void output_log_messages(void)
{
  double z;
  int i, j;
  long long tot, tot_gas;
  long long tot_count[TIMEBINS];
  long long tot_count_gas[TIMEBINS];
  long long tot_cumulative[TIMEBINS];
  double weight, corr_weight;   /* 2^(bins below the highest occupied): beyond an int after 31 bins */
  double sum, avg_CPU_TimeBin[TIMEBINS], frac_CPU_TimeBin[TIMEBINS];

  sumup_large_ints(TIMEBINS, TimeBinCount, tot_count);
  sumup_large_ints(TIMEBINS, TimeBinCountGas, tot_count_gas);

#if defined(IO_SUPPRESS_TIMEBIN_STDOUT)
    if((ThisTask == 0) && (All.HighestActiveTimeBin>=(TIMEBINS-IO_SUPPRESS_TIMEBIN_STDOUT)))
#else
    if(ThisTask == 0)
#endif
    {
        if(All.ComovingIntegrationOn)
        {
            z = 1.0 / (All.Time) - 1;
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdInfo, "Sync-Point %lld, Time: %.16g, Redshift: %g, Nf = %d%09d, Systemstep: %g, Dloga: %g\n",
                    (long long) All.NumCurrentTiStep, All.Time, z, (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
            fflush(FdInfo);
            fprintf(FdTimebin, "Sync-Point %lld, Time: %.16g, Redshift: %g, Systemstep: %g, Dloga: %g\n", (long long) All.NumCurrentTiStep, All.Time, z, All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
#endif
            printf("\nSync-Point %lld, Time: %.16g, Redshift: %g, Systemstep: %g, Dloga: %g\n", (long long) All.NumCurrentTiStep, All.Time, z, All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
        }
        else
        {
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdInfo, "Sync-Point %lld, Time: %.16g, Nf = %d%09d, Systemstep: %g\n", (long long) All.NumCurrentTiStep,
                    All.Time, (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), All.TimeStep);
            fflush(FdInfo);
            fprintf(FdTimebin, "Sync-Point %lld, Time: %.16g, Systemstep: %g\n", (long long) All.NumCurrentTiStep, All.Time, All.TimeStep);
#endif
            printf("\nSync-Point %lld, Time: %.16g, Systemstep: %g\n", (long long) All.NumCurrentTiStep, All.Time, All.TimeStep);
        }

        for(i = 1, tot_cumulative[0] = tot_count[0]; i < TIMEBINS; i++) {tot_cumulative[i] = tot_count[i] + tot_cumulative[i - 1];}


      for(i = 0; i < TIMEBINS; i++)
	{
	  for(j = 0, sum = 0; j < All.CPU_TimeBinCountMeasurements[i]; j++) {sum += All.CPU_TimeBinMeasurements[i][j];}
	  if(All.CPU_TimeBinCountMeasurements[i]) {avg_CPU_TimeBin[i] = sum / All.CPU_TimeBinCountMeasurements[i];} else {avg_CPU_TimeBin[i] = 0;}
	}

      /* Each bin's share of the CPU time, weighting its average cost by how often it is active relative to the
         highest occupied bin.  Every occupied bin is weighted, including those below an empty one. */
      for(i = 0; i < TIMEBINS; i++) {frac_CPU_TimeBin[i] = 0;}
      for(i = All.HighestOccupiedTimeBin, weight = 1, sum = 0; i >= 0; i--, weight *= 2)
	{
	  if(tot_count[i] <= 0) {continue;}
	  corr_weight = (weight > 1) ? weight / 2 : weight;
	  frac_CPU_TimeBin[i] = corr_weight * avg_CPU_TimeBin[i];
	  sum += frac_CPU_TimeBin[i];
	}

      for(i = All.HighestOccupiedTimeBin; i >= 0; i--) {if(sum) {frac_CPU_TimeBin[i] /= sum;}}


        printf("Occupied timebins: non-cells     cells       dt                 cumulative A D    avg-time  cpu-frac\n");
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin,"Occupied timebins: non-cells     cells       dt                 cumulative A D    avg-time  cpu-frac\n");
#endif
        for(i = TIMEBINS - 1, tot = tot_gas = 0; i >= 0; i--)
            if(tot_count_gas[i] > 0 || tot_count[i] > 0)
            {
                printf(" %c  bin=%2d      %10llu  %10llu   %16.12f       %10llu %c %c  %10.2f    %5.1f%%\n", TimeBinActive[i] ? 'X' : ' ', i, tot_count[i] - tot_count_gas[i], tot_count_gas[i],
                       GET_INTEGERTIME_FROM_TIMEBIN(i) * All.Timebase_interval, tot_cumulative[i], (i == All.HighestActiveTimeBin) ? '<' : ' ',
                       (tot_cumulative[i] > All.DomainBuild_ActiveFraction * All.TotNumPart) ? '*' : ' ', avg_CPU_TimeBin[i], 100.0 * frac_CPU_TimeBin[i]);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
                fprintf(FdTimebin," %c  bin=%2d      %10llu  %10llu   %16.12f       %10llu %c %c  %10.2f    %5.1f%%\n", TimeBinActive[i] ? 'X' : ' ', i, tot_count[i] - tot_count_gas[i], tot_count_gas[i],
                        GET_INTEGERTIME_FROM_TIMEBIN(i) * All.Timebase_interval, tot_cumulative[i], (i == All.HighestActiveTimeBin) ? '<' : ' ',
                        (tot_cumulative[i] > All.DomainBuild_ActiveFraction * All.TotNumPart) ? '*' : ' ', avg_CPU_TimeBin[i], 100.0 * frac_CPU_TimeBin[i]);
#endif
                if(TimeBinActive[i])
                {
                    tot += tot_count[i];
                    tot_gas += tot_count_gas[i];
                }
            }
        printf("               ------------------------\n");
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin, "               ------------------------\n");
#endif
#ifdef PMGRID
        if(All.PM_Ti_endstep == All.Ti_Current)
        {
            printf("PM-Step. Total: %10llu  %10llu    Sum: %10llu\n\n", tot - tot_gas, tot_gas, tot);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdTimebin, "PM-Step. Total: %10llu  %10llu    Sum: %10llu\n", tot - tot_gas, tot_gas, tot);
#endif
        }
        else
#endif
        {
            printf("Total active:   %10llu  %10llu    Sum: %10llu\n\n", tot - tot_gas, tot_gas, tot);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdTimebin, "Total active:   %10llu  %10llu    Sum: %10llu\n", tot - tot_gas, tot_gas, tot);
#endif
        }
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin, "\n");
        fflush(FdTimebin);
#endif
    }

  output_extra_log_messages();
}




/* Force-print flag for cpu.txt: set by the run.cc step loop when domain
 * decomposition (any variant) just ran in the previous step iteration.
 * write_cpu_log consumes it (read-and-clear) so the cpu.txt summary fires
 * on those steps in addition to global timesteps. Single-int state, so the
 * out-of-band signaling avoids threading another argument through the call.
 * No effect when OUTPUT_ADDITIONAL_RUNINFO is set (cpu.txt always fires). */
static int g_cpu_log_force_print = 0;
extern "C" void gizmo_cpu_log_request_force_print(void) { g_cpu_log_force_print = 1; }
extern "C" int  gizmo_cpu_log_consume_force_print(void) { int v = g_cpu_log_force_print; g_cpu_log_force_print = 0; return v; }

#ifdef OUTPUT_TIMING_BREAKDOWN
/* Rank 0: per-task means of the breakdown of each bucket since this run started (gpu, wait, omp, launches,
 * fences, and the bucket's wall time as the last field).  Not in the restart files, unlike All.CPU_Sum. */
static double tb_sum[CPU_PARTS][TIMING_BREAKDOWN_FIELDS + 1];
#endif

void write_cpu_log(void)
{
  double max_CPU_Step[CPU_PARTS], avg_CPU_Step[CPU_PARTS], t0, t1, tsum; int i; t0=0; t1=0; tsum=0;
  cpu_charge(CPU_MISC, measure_time());
#ifdef OUTPUT_TIMING_BREAKDOWN
  static double tb_step_avg[CPU_PARTS][TIMING_BREAKDOWN_FIELDS];
  {
    double tb_step_local[CPU_PARTS][TIMING_BREAKDOWN_FIELDS];
    timing_breakdown_end_step(&tb_step_local[0][0]);
    MPI_Reduce(tb_step_local, tb_step_avg, CPU_PARTS * TIMING_BREAKDOWN_FIELDS, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  }
#endif

  for(i = 1, CPU_Step[0] = 0; i < CPU_PARTS; i++) {CPU_Step[0] += CPU_Step[i];}


  /* Ledger closure check. CPU_Step[0] is the SUM of the buckets, so it can never
   * reveal a gap on its own: compare it against the true elapsed wall since the
   * previous call. Any positive difference is wall time charged to no bucket --
   * the failure mode that follows from advancing the timing chain without
   * charging the interval it skipped. Reduced across ALL ranks, because the leak
   * need not be on rank 0. One my_second() and one double per log call. */
  {
    static double wall_prev = -1.0;
    const double wall_now = my_second();
    if(wall_prev > 0.0)
      {
        struct {double v; int r;} loss_loc, loss_max;
        const double elapsed = wall_now - wall_prev;
        loss_loc.v = elapsed - CPU_Step[0]; loss_loc.r = ThisTask;
        MPI_Reduce(&loss_loc, &loss_max, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
        if(ThisTask == 0 && loss_max.v > 1.0 && loss_max.v > 0.05 * elapsed)
          {
            printf("WARNING: timing ledger lost %.2f s (%.0f%% of the step) on task %d: "
                   "wall time was charged to no bucket. A routine in the step loop is "
                   "missing its cpu_charge(..., measure_time()), or a timing bracket "
                   "advanced the chain past an uncharged interval.\n",
                   loss_max.v, 100.0 * loss_max.v / elapsed, loss_max.r);
            fflush(stdout);
          }
      }
    wall_prev = wall_now;
  }

  MPI_Reduce(CPU_Step, max_CPU_Step, CPU_PARTS, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(CPU_Step, avg_CPU_Step, CPU_PARTS, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  loop_routes_write(); /* OUTPUT_LOOP_ROUTES: loop_routes.txt; nothing without the flag */

  if(ThisTask == 0)
    {
      for(i = 0; i < CPU_PARTS; i++) {avg_CPU_Step[i] /= NTask;}

#ifdef OUTPUT_ADDITIONAL_RUNINFO
      put_symbol(0.0, 1.0, '#');
      for(i = 1, tsum = 0.0; i < CPU_PARTS; i++)
      {
            if(max_CPU_Step[i] > 0)
            {
              t0 = tsum; t1 = t0 + avg_CPU_Step[i] * (avg_CPU_Step[i] / max_CPU_Step[i]);
              put_symbol(t0 / avg_CPU_Step[0], t1 / avg_CPU_Step[0], CPU_Symbol[i]);
              tsum += t1 - t0;

              t0 = tsum; t1 = t0 + avg_CPU_Step[i] * ((max_CPU_Step[i] - avg_CPU_Step[i]) / max_CPU_Step[i]);
              put_symbol(t0 / avg_CPU_Step[0], t1 / avg_CPU_Step[0], CPU_SymbolImbalance[i]);
              tsum += t1 - t0;
            }
      }
      put_symbol(tsum / max_CPU_Step[0], 1.0, '-');
      fprintf(FdBalance, "Step=%7lld  sec=%10.3f  Nf=%2d%09d  %s\n", (long long) All.NumCurrentTiStep, max_CPU_Step[0], (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), CPU_String); fflush(FdBalance);
#endif

      if(All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin] == NUMBER_OF_MEASUREMENTS_TO_RECORD)
	{
	  All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin]--;
	  memmove(&All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][0], &All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][1], (NUMBER_OF_MEASUREMENTS_TO_RECORD - 1) * sizeof(double));
	}

      All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin]++] = max_CPU_Step[0];
    }

    CPUThisRun += CPU_Step[0];

    for(i = 0; i < CPU_PARTS; i++) {CPU_Step[i] = 0;}
    if(ThisTask == 0)
    {
        for(i = 0; i < CPU_PARTS; i++) {All.CPU_Sum[i] += avg_CPU_Step[i];}
#ifdef OUTPUT_TIMING_BREAKDOWN
        for(i = 0; i < CPU_PARTS; i++)
        {
            for(int f = 0; f < TIMING_BREAKDOWN_FIELDS; f++) {tb_step_avg[i][f] /= NTask; tb_sum[i][f] += tb_step_avg[i][f];}
            tb_sum[i][TIMING_BREAKDOWN_FIELDS] += avg_CPU_Step[i];
        }
#endif
    }

#ifndef OUTPUT_ADDITIONAL_RUNINFO
    /* Default trigger: fire on global timesteps. Step-15 optimization addition:
     * also fire on steps where domain decomposition just ran (set via
     * gizmo_cpu_log_request_force_print() in the run.cc step loop) — those
     * are inherently expensive steps and a per-decomp summary gives much
     * better visibility for the long-running production case where
     * OUTPUT_ADDITIONAL_RUNINFO is off. */
    if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin || gizmo_cpu_log_consume_force_print())
#endif
  if(ThisTask == 0)
    {
      fprintf(FdCPU, "Step %lld, Time: %.16g, CPUs: %d\n",(long long) All.NumCurrentTiStep, All.Time, NTask);
      fprintf(FdCPU, "Nactive=%lld, Imbal(Max/Mean)=%g \n", (long long) GlobNumForceUpdate, (max_CPU_Step[0]/(MIN_REAL_NUMBER + avg_CPU_Step[0])-1.)*NTask+1.);
      /* One line per row: its label and the buckets it sums, in this order (so a row prints the same sum it
       * always has).  The total is CPU_ALL, the sum of every bucket. */
      static const struct {const char *label; int bucket[8];} rows[] = {
          {"total",         {CPU_ALL, -1}},
          {"tree+gravity",  {CPU_TREEWALK1, CPU_TREEWAIT2, CPU_TREEBUILD, CPU_TREEMISC, -1}},
          {"   treebuild",  {CPU_TREEBUILD, -1}},
          {"   treewalk",   {CPU_TREEWALK1, -1}},
          {"   treeimbal",  {CPU_TREEWAIT2, -1}},
          {"   treemisc",   {CPU_TREEMISC, -1}},
#ifdef PMGRID
          {"pm-gravity",    {CPU_MESH, -1}},
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
          {"ags-nongas",    {CPU_AGSDENSCOMPUTE, CPU_AGSDENSWAIT, CPU_AGSDENSCOMM, CPU_AGSDENSMISC, -1}},
          {"   agsdensity", {CPU_AGSDENSCOMPUTE, -1}},
          {"   agscomm",    {CPU_AGSDENSCOMM, -1}},
          {"   agsimbal",   {CPU_AGSDENSWAIT, -1}},
          {"   agsmisc",    {CPU_AGSDENSMISC, -1}},
#endif
#ifdef TURB_DIFF_DYNAMIC
          {"dyndiff",       {CPU_DYNDIFFCOMPUTE, CPU_DYNDIFFWAIT, CPU_DYNDIFFCOMM, CPU_DYNDIFFMISC, -1}},
          {"   compute",    {CPU_DYNDIFFCOMPUTE, -1}},
          {"   misc",       {CPU_DYNDIFFMISC, -1}},
          {"velsmooth",     {CPU_IMPROVDIFFCOMPUTE, CPU_IMPROVDIFFWAIT, CPU_IMPROVDIFFCOMM, CPU_IMPROVDIFFMISC, -1}},
          {"   compute",    {CPU_IMPROVDIFFCOMPUTE, -1}},
#endif
          {"hydro/fluids",  {CPU_DENSCOMPUTE, CPU_DENSWAIT, CPU_DENSMISC, CPU_HYDCOMPUTE, CPU_TREEHMAXUPDATE, -1}},
          {"   density",    {CPU_DENSCOMPUTE, -1}},
          {"   gradients",  {CPU_DENSWAIT, -1}},
          {"   hydro_frc",  {CPU_HYDCOMPUTE, -1}},
          {"   hmaxupdate", {CPU_TREEHMAXUPDATE, -1}},
          {"   misc_hydro", {CPU_DENSMISC, -1}},
#ifdef MHD_MODIFIED_GRADIENT
          {"mhd_mg_solve",  {CPU_MHD_MG, -1}},
#endif
          {"ghost import",  {CPU_GHOSTIMPORT, CPU_GHOSTIMPORT_SYMM, -1}},
          {"   gi_loops",   {CPU_GHOSTIMPORT, -1}},
          {"   gi_corridor",{CPU_GHOSTIMPORT_SYMM, -1}},
          {"ngb build",     {CPU_NGB_BUILD, -1}},
          {"pair kernel",   {CPU_PAIR_KERNEL, -1}},
          {"domain",        {CPU_DOMAIN, -1}},
          {"peano",         {CPU_PEANO, -1}},
#ifdef FOF
          {"fof/subfind",   {CPU_FOF, -1}},
#endif
          {"drift/splitmg", {CPU_DRIFT, -1}},
          {"kicks",         {CPU_KICKS, -1}},
#ifdef STARS_INTEGRATED_BY_RUMI
          {"rumi",          {CPU_RUMI, -1}},
#endif
          {"log/stats",     {CPU_LOGMSG, -1}},
          {"find_timestep", {CPU_FIND_TIMESTEPS, -1}},
          {"io/snapshots",  {CPU_SNAPSHOT, -1}},
#ifdef COOLING
          {"cooling+chem",  {CPU_COOLINGSFR, -1}},
#endif
#ifdef CHIMES
          {" coolchmimbal", {CPU_COOLSFRIMBAL, -1}},
#endif
#ifdef SINK_PARTICLES
          {"sinks",         {CPU_SINKS, CPU_SINK_ENV, CPU_SINK_FEEDSWK, -1}},
          {"   sink_env",   {CPU_SINK_ENV, -1}},
          {"   sink_swk",   {CPU_SINK_FEEDSWK, -1}},
#endif
#ifdef GRAIN_FLUID
          {"grains",        {CPU_DRAGFORCE, -1}},
#endif
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
          {"mechanical",    {CPU_SNIIHEATING, -1}},
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
          {"hII_fb_loop",   {CPU_HIIHEATING, -1}},
#endif
#if defined(GALSF_FB_FIRE_RT_LOCALRP)
          {"localwindkik",  {CPU_LOCALWIND, -1}},
#endif
#if defined(RADTRANSFER)
          {"rt_nonfluxops", {CPU_RTNONFLUXOPS, -1}},
#endif
#ifdef TRANSPORT_SUBCYCLE
          {"transport sub", {CPU_TRANSPORT_TOPO, CPU_TRANSPORT_GHOST, CPU_TRANSPORT_FLUX1, CPU_TRANSPORT_FLUXN, CPU_TRANSPORT_SYNC, CPU_TRANSPORT_KICK, -1}},
          {"   tsub_topo",  {CPU_TRANSPORT_TOPO, -1}},
          {"   tsub_ghost", {CPU_TRANSPORT_GHOST, -1}},
          {"   tsub_flux1", {CPU_TRANSPORT_FLUX1, -1}},
          {"   tsub_fluxn", {CPU_TRANSPORT_FLUXN, -1}},
          {"   tsub_sync",  {CPU_TRANSPORT_SYNC, -1}},
          {"   tsub_kick",  {CPU_TRANSPORT_KICK, -1}},
#endif
          {"sidx refresh",  {CPU_SIDX_REFRESH, -1}},
          {"tree update",   {CPU_FORCE_UPDATE_TREE, -1}},
          {"misc",          {CPU_MISC, -1}},
      };
#ifdef OUTPUT_TIMING_BREAKDOWN
      {
        double step_total[TIMING_BREAKDOWN_FIELDS] = {0};
        for(i = 1; i < CPU_PARTS; i++) {for(int f = 0; f < TIMING_BREAKDOWN_FIELDS; f++) {step_total[f] += tb_step_avg[i][f];}}
        fprintf(FdCPU, "this step, mean per task: wall %.3f s, gpu_kern %.3f s, gpu_wait %.3f s, host_omp %.3f s, launches %.0f, fences %.0f\n",
                avg_CPU_Step[0], step_total[TIMING_BREAKDOWN_GPU], step_total[TIMING_BREAKDOWN_WAIT], step_total[TIMING_BREAKDOWN_OMP],
                step_total[TIMING_BREAKDOWN_LAUNCHES], step_total[TIMING_BREAKDOWN_FENCES]);
        fprintf(FdCPU, "%-14s%10s  %6s %9s %9s %9s %9s %10s %9s   (since this run started)\n",
                "", "wall", "", "gpu_kern", "gpu_wait", "host_omp", "host_1thr", "launches", "fences");
      }
#endif
      for(size_t r = 0; r < sizeof(rows) / sizeof(rows[0]); r++)
      {
          double wall = 0;
          for(int k = 0; rows[r].bucket[k] >= 0; k++) {wall += All.CPU_Sum[rows[r].bucket[k]];}
          fprintf(FdCPU, "%-14s%10.2f  %5.1f%%", rows[r].label, wall, (rows[r].bucket[0] == CPU_ALL) ? 100.0 : wall / All.CPU_Sum[CPU_ALL] * 100);
#ifdef OUTPUT_TIMING_BREAKDOWN
          double sum[TIMING_BREAKDOWN_FIELDS + 1] = {0};
          for(int k = 0; rows[r].bucket[k] >= 0; k++)
          {
              const int b0 = rows[r].bucket[k], b1 = (b0 == CPU_ALL) ? CPU_PARTS : b0 + 1;   /* CPU_ALL: every bucket */
              for(int b = (b0 == CPU_ALL) ? 1 : b0; b < b1; b++) {for(int f = 0; f <= TIMING_BREAKDOWN_FIELDS; f++) {sum[f] += tb_sum[b][f];}}
          }
          fprintf(FdCPU, " %9.2f %9.2f %9.2f %9.2f %10.0f %9.0f", sum[TIMING_BREAKDOWN_GPU], sum[TIMING_BREAKDOWN_WAIT], sum[TIMING_BREAKDOWN_OMP],
                  sum[TIMING_BREAKDOWN_FIELDS] - sum[TIMING_BREAKDOWN_WAIT] - sum[TIMING_BREAKDOWN_OMP], sum[TIMING_BREAKDOWN_LAUNCHES], sum[TIMING_BREAKDOWN_FENCES]);
#endif
          fprintf(FdCPU, "\n");
      }

    fprintf(FdCPU, "\n");
    fflush(FdCPU);
    }
}


void put_symbol(double t0, double t1, char c)
{
    int i, j;
    i = (int) (t0 * CPU_STRING_LEN + 0.5);
    j = (int) (t1 * CPU_STRING_LEN);
    if(i < 0) {i = 0;}
    if(j < 0) {j = 0;}
    if(i >= CPU_STRING_LEN) {i = CPU_STRING_LEN;}
    if(j >= CPU_STRING_LEN) {j = CPU_STRING_LEN;}
    while(i <= j) {CPU_String[i++] = c;}
    CPU_String[CPU_STRING_LEN] = 0;
}




/*! This routine first calls a computation of various global
 * quantities of the particle distribution, and then writes some
 * statistics about the energies in the various particle components to
 * the file FdEnergy.
 */
void energy_statistics(void)
{
#ifdef OUTPUT_ADDITIONAL_RUNINFO
  compute_global_quantities_of_system();

  if(ThisTask == 0)
    {
      fprintf(FdEnergy,
	      "%.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g",
	      All.Time, SysState.EnergyInt, SysState.EnergyPot, SysState.EnergyKin, SysState.EnergyIntComp[0],
	      SysState.EnergyPotComp[0], SysState.EnergyKinComp[0], SysState.EnergyIntComp[1],
	      SysState.EnergyPotComp[1], SysState.EnergyKinComp[1], SysState.EnergyIntComp[2],
	      SysState.EnergyPotComp[2], SysState.EnergyKinComp[2], SysState.EnergyIntComp[3],
	      SysState.EnergyPotComp[3], SysState.EnergyKinComp[3], SysState.EnergyIntComp[4],
	      SysState.EnergyPotComp[4], SysState.EnergyKinComp[4], SysState.EnergyIntComp[5],
	      SysState.EnergyPotComp[5], SysState.EnergyKinComp[5], SysState.MassComp[0],
	      SysState.MassComp[1], SysState.MassComp[2], SysState.MassComp[3], SysState.MassComp[4],
	      SysState.MassComp[5]);

      fprintf(FdEnergy," \n");
      fflush(FdEnergy);
    }
#endif
}



void output_extra_log_messages(void)
{
#if defined(TURB_DRIVING) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    log_turb_temp();
#endif

#if defined(GR_TABULATED_COSMOLOGY) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    if((ThisTask == 0) && (All.ComovingIntegrationOn == 1))
    {
        double hubble_a;

        hubble_a = hubble_function(All.Time);
        fprintf(FdDE, "%lld %.16g %e ", (long long) All.NumCurrentTiStep, All.Time, hubble_a);
#ifndef GR_TABULATED_COSMOLOGY_W
        fprintf(FdDE, "%e ", All.DarkEnergyConstantW);
#else
        fprintf(FdDE, "%e %e ", get_wa(All.Time), DarkEnergy_a(All.Time));
#endif
#ifdef GR_TABULATED_COSMOLOGY_G
        fprintf(FdDE, "%e %e", dHfak(All.Time), dGfak(All.Time));
#endif
        fprintf(FdDE, "\n");
        fflush(FdDE);
    }
#endif
}
