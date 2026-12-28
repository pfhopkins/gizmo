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
#if defined(CHIMES) || defined(COOL_GRACKLE) || defined(SGCHEM_ACTS_ON_GAS)
#define COOLING_SOLVE_IN_HOST_LIBRARY
#endif

#if defined(COOLING) && defined(RT_IMPLICIT_SCHUR_CORE)
bool   rt_cooling_step_scratch_cells_dev(int n_cells, struct particle_data *d_P_sub,
                                         struct gas_cell_data *d_C_sub, const double *d_dt_phys,
                                         int *d_fail_flag, bool allow_nonfatal_probe = false);
#endif

#if defined(ML_NEURAL_POTENTIAL) && defined(COOLING)
bool   ml_cooling_eval_exact_batch(int n_cells, const int *p_idx,
                                   const double *u_in, const double *rho_in,
                                   const double *dt_in, const double *ne_in,
                                   double *u_out, double *ne_out,
                                   double *net_cool_rate_out, double *dlnL_dlnT_out,
                                   const double *du_hydro_in = nullptr,
                                   uint8_t *probe_valid_out = nullptr,
                                   double *hi_out = nullptr);
void   ml_cooling_refresh_cells(int n_cells, const int *p_idx);
bool   ml_cooling_step_scratch_cells(int n_cells, struct particle_data *P_sub,
                                     struct gas_cell_data *C_sub, const double *dt_phys);
double ml_cooling_uvb_gJH0(void);
void   ml_cooling_update_fmol_accepted_dev(const void *exec_opaque, int n_active,
                                           const int *d_map, const uint8_t *d_ood,
                                           const double *d_pre_tnh = nullptr);
void   ml_cooling_update_fmol_accepted_host(int n_active, const int *h_indices,
                                            const uint8_t *is_ood,
                                            const double *h_pre_tnh = nullptr);
void   ml_cooling_publish_detail_rates_accepted_dev(const void *exec_opaque, int n_active,
                                                    const int *d_map, const uint8_t *d_ood);
void   ml_cooling_publish_detail_rates_accepted_host(int n_active, const int *h_indices,
                                                     const uint8_t *is_ood);
#endif
