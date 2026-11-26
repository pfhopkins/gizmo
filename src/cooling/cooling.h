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

/* What one cell's cooling call books on the host after the cooling kernel, folded in slot order (cooling.cc): energy-trace
   channels, ledger rows, solver counts, a failure code. Device code cannot reach the host accumulators; the slot keeps the
   booking exact and its order fixed. */
#ifndef COOLING_REPORT_MAX_BOOKINGS
#define COOLING_REPORT_MAX_BOOKINGS 6   /* per kind, one slot per channel of a cell call: energy trace at most 6 (input floor, three
                                           solve-identity channels, output floor, gas-radiation exchange summed over the bins), ledger
                                           at most 5 (photoionisation heating, chemistry heating or cooling, two CR-fluid rows, CR losses) */
struct CoolingSlotReport {
    int n_estep, n_ledger, overflow;                                     /* overflow: more bookings than slots (a bug) */
    int estep_ch[COOLING_REPORT_MAX_BOOKINGS];   double estep_val[COOLING_REPORT_MAX_BOOKINGS];
    int ledger_row[COOLING_REPORT_MAX_BOOKINGS]; double ledger_val[COOLING_REPORT_MAX_BOOKINGS];
    unsigned long long id;                                               /* the cell */
    int rc;                                                              /* SGChem solver failure code, 0 = none */
    long failure_retries, tnochem_finishes, dust_bisections;             /* SGChem D-59 retries and TNOCHEM finishes, D-61 bisections */
    long equilib_warnings;                                               /* SGChem network 17: comp_equilib warnings of the cell call */
    int equilib_first_kind, equilib_first_id; double equilib_first_num, equilib_first_denom;   /* the first of them */
    int cr_capped; double cr_capped_de, cr_capped_ecr;                   /* CR ionisation heating capped at the CR energy */
    int check_dgr_ran, check_dgr_fail; double check_dgr_T, check_dgr_Tstored;   /* TEST_SINGLE_STARS_PRINT_INVARIANT_CHECKS */
};
#endif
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
#ifdef SGCHEM
void   get_uvb_rates(double *gJH0, double *gJHe0, double *gJHep, double *epsH0, double *epsHe0, double *epsHep); /* UV background rates of the current redshift (from TREECOOL) */
#endif
#endif
