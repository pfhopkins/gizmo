#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"

/*! \file hydro_toplevel.c
 *  \brief This contains the "primary" hydro loop, where the hydro fluxes are computed.
 */
/*
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */


/* some very useful notes on the hydro variables in comoving integrations:

 v_code = a * v_peculiar/physical (canonical momentum)
 r_code = r_physical / a (comoving coordinates)
 m_code = m_physical
 rho_code = rho_physical * a^3 (from length/mass scaling)
 InternalEnergy_code = InternalEnergy_physical
 Pressure_code = InternalEnergy_code * rho_code * (gamma-1) = Pressure_physical * a^3
 B_code = a*a * B_physical (comoving magnetic fields)
 Phi_code = B_code*v_code = a^3 * Phi_physical (damping field for Dedner divergence cleaning)
    (note: spec egy of phi field is: phi*phi/(2*mu0*rho*ch*ch); compare Bfield is B*B/(mu0*rho);
    so [phi]~[B]*[ch], where ch is the signal velocity used in the damping equation);
 -- Time derivatives (rate of change from hydro forces) here are all
        assumed to end up in *physical* units ---
 HydroAccel, dMomentum are assumed to end up in *physical* units
    (note, this is different from GADGET's convention, where
     HydroAccel is in units of (Pcode/rhocode)/rcode)
 DtInternalEnergy and dInternalEnergy are assumed to end up in *physical* units
 DtMass and dMass are assumed to end up in *physical* units

 -----------------------------------------

 // All.cf_atime = a = 1/(1+z), the cosmological scale factor //
 All.cf_atime = All.Time;
 // All.cf_a2inv is just handy //
 All.cf_a2inv = 1 / (All.Time * All.Time);
 // All.cf_a3inv * Density_code = Density_physical //
 All.cf_a3inv = 1 / (All.Time * All.Time * All.Time);
 // time units: proper time dt_phys = 1/hubble_function(a) * dz/(1+z) = dlna / hubble_function(a)
 code time unit in comoving is dlna, so dt_phys = dt_code / All.cf_hubble_a   //
 All.cf_hubble_a = hubble_function(All.Time); // hubble_function(a) = H(a) = H(z) //
 // dt_code * v_code/r_code = All.cf_hubble_a2 * dt_phys * v_phys/r_phys //
 All.cf_hubble_a2 = All.Time * All.Time * hubble_function(All.Time);

 -----------------------------------------
 A REMINDER ABOUT GIZMO/GADGET VELOCITY UNITS:: (from Volker)

 The IC file should contain the *peculiar* velocity divided by sqrt(a),
 not the *physical* velocity. Let "x" denote comoving
 coordinates and "r=a*x" physical coordinates. Then I call

 comoving velocity: dx/dt
 physical velocity: dr/dt = H(a)*r + a*dx/dt
 peculiar velocity: v = a * dx/dt

 The physical velocity is hence the peculiar velocity plus the Hubble flow.

 The internal velocity variable is not given by dx/d(ln a). Rather, it is given by
 the canonical momentum p = a^2 * dx/dt.
 The IC-file and snapshot files of gadget/GIZMO don't
 contain the variable "p" directly because of historical reasons.
 Instead, they contain the velocity variable
 u = v/sqrt(a) = sqrt(a) * dx/dt = p / a^(3/2), which is just what the
 manual says. (The conversion between u and p is done on the fly when
 reading or writing snapshot files.)

 Also note that d(ln a)/dt is equal to the
 Hubble rate, i.e.: d(ln a)/dt = H(a) = H_0 * sqrt(omega_m/a^3 + omega_v
 + (1 - omega_m - omega_v)/a^2).

 Best wishes,
 Volker

 -----------------------------------------
*/


/* --------------------------------------------------------------------------------- */
/* define the kernel structure -- purely for handy purposes to clean up notation */
/* Shared struct definitions for hydro force (used by both CPU and GPU paths) */
#include "hydro_structs.h"
#ifndef HYDRO_SPH
#include "reimann.h"
#endif


/* GPU dispatcher consumes hydro_data_in/out directly from hydro_structs.h.
   The legacy export-buffer scaffolding (particle2in_hydra, hydro_force_evaluate,
   and the old code_block_xchange headers) was retired. */

/* --------------------------------------------------------------------------------- */
/* out2particle_hydra retired in hydro corridor commit 8 (HydroForceSpec).
 * The body migrated to hydro/hydro_force_loop.cc::HydroForceSpec::
 * apply_active_writeback, called by the runner per active after the
 * neighbor-loop reduces all per-pair contributions into AccumData. */
/* --------------------------------------------------------------------------------- */


/* --------------------------------------------------------------------------------- */
/* --------------------------------------------------------------------------------- */
/* This will perform final operations and corrections on the output from the
    hydro routines, AFTER the neighbors have all been checked and summed */
/* --------------------------------------------------------------------------------- */
/* --------------------------------------------------------------------------------- */
void hydro_final_operations_and_cleanup(void)
{
    if(!hydro_force_final_gpu()) {hydro_force_final_host();}

    
#ifdef TURB_DRIVING
    add_turb_accel(); // update turbulent driving fields and TurbAccel fields at same time as update HydroAccel, here. With TURB_DRIVING_UPDATE_FORCE_ON_TURBUPDATE a cell's TurbAccel is only recomputed after the driving phases change, as set by TurbDrive_TimeBetweenTurbUpdates; to avoid large errors that must be set by-hand to be << lambda_min / V where V is the typical turbulent velocity and lambda_min is the smallest driven wavelength.
#endif

}




/* this function exists to loop over the hydro variables and do any needed 'pre-processing' before they enter the primary hydro force loop */
void hydro_force_initial_operations_preloop(void)
{
    if(!hydro_force_preloop_gpu()) {hydro_force_preloop_host();}
}





/* --------------------------------------------------------------------------------- */
/* hydro_force() retired from this file in hydro corridor commit 8 (closes the
 * corridor — HydroForceSpec). The new toplevel + the host out2particle_hydra
 * scatter both live in hydro/hydro_force_loop.cc. Dispatch goes through
 * run_neighbor_loop<HydroForceSpec>(args). */
/* --------------------------------------------------------------------------------- */
