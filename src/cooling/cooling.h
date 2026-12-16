#pragma once

#ifndef INLINE_FUNC
#ifdef INLINE
#define INLINE_FUNC inline
#else
#define INLINE_FUNC
#endif
#endif

/*!
 * This file contains the definitions for the cooling.c routines
 */

/*!
 * This file was originally part of the GADGET3 code developed by Volker Springel.
 * The code has been modified by Phil Hopkins and Mike Grudic for GIZMO. Essentially everything has been re-written at this point.
 */

/* Reader of the state the cooling solver saved on the cell -- no tables, no solve.
   One form, callable from anywhere. */
struct PhysicsTablesView;
/* defined inline in eos/eos_functions.h; declared here for host callers that do not include it */
GIZMO_GPU_FUNCTION double ThermalProperties(double u, double rho, int target, double *mu_guess, double *ne_guess, double *nH0_guess, double *nHp_guess, struct particle_data *pp, struct gas_cell_data *cell);
GIZMO_GPU_FUNCTION double return_uvb_shieldfac(int target, double gamma_12, double nHcgs, double logT, struct gas_cell_data *cell);
GIZMO_GPU_FUNCTION double return_local_gammamultiplier(int target, struct gas_cell_data *cell);
GIZMO_GPU_FUNCTION double evaluate_Compton_heating_cooling_rate(int target, double T, double nHcgs, double n_elec, double shielding_factor_for_exgalbg, struct gas_cell_data *cell);
GIZMO_GPU_FUNCTION double get_background_radiation_temperature_for_emission_corrections(int target, struct gas_cell_data *cell);
void   InitCool(void);
#ifdef COOL_GRACKLE
void   InitGrackle(void);
double CallGrackle(double u_old, double rho, double dt, double ne_guess, int target, int mode);
#endif
#ifndef CHIMES
int    InitCoolMemory(void);
void   IonizeParams(void);
void   IonizeParamsFunction(void);
void   IonizeParamsTable(void);
//double INLINE_FUNC LogTemp(double u, double ne);
void   MakeCoolingTable(void);
void   ReadIonizeParams(const char *fname);
void   SetZeroIonization(void);
#endif

#ifdef COOLING
struct CoolingRankTotals {
    double cool_act_cells_cum;
    double cool_total_s_cum;
    double cool_gpu_s_cum; // Wall time in the GPU path, including completion waits.
    double cool_host_s_cum;
    double pre_cool_s_cum;
    /* Cumulative per-rank counts, reduced only with the report above (no collective per call). */
    double cool_list_s_cum;   // host active-list filter
    double n_gpu_calls;       // calls whose rows (or easy rows) the device solved, native in place included
    double n_host_calls;      // calls the host solved entirely
    double n_split_calls;     // calls whose predicted-stiff rows the host solved beside the device
    double n_stiff_host;      // rows solved on the host because their last solve was stiff
    double n_stiff_now;       // rows whose solve this call exceeded COOL_STIFF_WORK_THRESHOLD
    double n_stiff_hit;       // ... of which had been predicted stiff (their previous solve exceeded it too)
    double max_cell_work;     // largest single-cell solve work seen
};

extern "C" void cooling_set_step_start(double step_start);
extern "C" void cooling_get_rank_totals(CoolingRankTotals *totals);
#endif
