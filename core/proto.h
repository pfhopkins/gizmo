#ifndef ALLVARS_H
#include "../declarations/allvars.h"
#endif
#include "../gravity/forcetree.h"
#include "../domain/domain.h"
#ifdef COOLING
#include "../cooling/cooling.h"
#endif
#ifdef JACO
#include "../cooling/microphysics_func_jac.h"
void call_jaco(struct particle_data *p, struct gas_cell_data *c);
void gizmo_to_jaco(int i, SolveVars *sv, Params *pr, struct particle_data *pp, struct gas_cell_data *cell);
void jaco_to_gizmo(int i, const SolveVars *sv, const Params *pr, struct particle_data *pp, struct gas_cell_data *cell);
int jaco_solve(SolveVars *sv, const Params *pr, double tol);
double jaco_eos_pressure(const SolveVars *sv, const Params *pr);
double jaco_T_to_u(double T, const SolveVars *sv, const Params *pr, double *cv_out);
double jaco_u_to_T(double u, const SolveVars *sv, const Params *pr);
#endif
#ifdef SINK_PARTICLES
#include "../sinks/sink.h"
#endif

/*! declarations of functions throughout the code */
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * (adding/removing routines as necessary)
 * by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */


void write_header_attributes_in_hdf5(hid_t handle, const long long *npart_this_file);
void read_header_attributes_in_hdf5(char *fname);
void write_parameters_attributes_in_hdf5(hid_t handle);
void write_units_attributes_in_hdf5(hid_t handle);
void write_constants_attributes_in_hdf5(hid_t handle);

void output_compile_time_options(void);
const char *compile_time_config_literal(void);              /* the Config.sh lines, one per line */
const char *compile_time_effective_options(void);           /* every option defined in the build, NAME or NAME=value, one per line */
unsigned long long compile_time_effective_options_fnv1a64(void);
const char *compile_time_compiler_version(void);

void report_pinning(void);
void pin_to_core_set(void);
void get_core_set(void);

void init_turb(void);
void set_turb_ampl(void);
int new_turbforce_needed_this_timestep(void);
int turb_force_evaluation_needed_this_timestep(void);
void add_turb_accel(void);
void turb_driving_reduce_pending_energies(void);
void write_turb_driving_state_hdf5(hid_t file);
void read_turb_driving_state_hdf5(const char *fname);
void log_turb_temp(void);
uint64_t particle_event_rng_key(int i);
double particle_random_number(int i, uint64_t site_salt, uint64_t event, uint64_t draw_index);
double get_random_number_keyed(unsigned long long key);
double mpi_report_comittable_memory(long long BaseMem, int verbose);
long long report_comittable_memory(long long *MemTotal,
                                   long long *Committed_AS,
                                   long long *SwapTotal,
                                   long long *SwapFree);

void merge_and_split_particles(void);
/* Elements splitting could not create for want of storage since the last domain boundary, and the clear that
   ends that window. The domain boundary's capacity decision reads the first and calls the second. */
int gizmo_get_unmet_split_demand(void);
void gizmo_reset_unmet_split_demand(void);
int does_particle_need_to_be_merged(int i);
int does_particle_need_to_be_split(int i);
double target_mass_renormalization_factor_for_mergesplit(int i, int split_key);
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
int check_if_sufficient_mergesplit_time_has_passed(int i);
int is_particle_a_special_zoom_target(int i);
#endif
int merge_particles_ij(int i, int j);
int split_particle_i(int i, int n_particles_split, double r_near);
void do_first_halfstep_kick(void);
void do_second_halfstep_kick(void);
double matrix_invert_ndims(Mat3<double>& T, Mat3<double>& Tinv);
double matrix_invert_ndims(double T[3][3], double Tinv[3][3]);
#ifdef HERMITE_INTEGRATION
int eligible_for_hermite(int i);
void do_hermite_prediction(void);
void do_hermite_correction(int final_pass);
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
void rumi_init(void);
void rumi_finalize(void);
void rumi_limit_timesteps(void);
void rumi_integrate(void);
void rumi_finish_drift(void);
void rumi_swap_output_state(void);
void rumi_nonmember_star_gravity(void);
void rumi_save_state(void);
void rumi_load_state(void);
const char *rumi_lib_id_string(void);
void rumi_note_total_energy(double E0);
#endif
#ifdef KETJU_REGULARIZATION
void ketju_limit_timesteps(void);
void ketju_find_regions(void);
void ketju_run_integration(void);
void ketju_set_final_velocities(void);
void ketju_finish_step(void);
int ketju_is_particle_in_region(int i);
void ketju_mark_regions_stale(void);
void ketju_swap_output_velocities(void);
void ketju_open_output_file(void);
void ketju_close_output_file(void);
void ketju_write_output(void);
void ketju_note_total_energy(double E, double E0);
#endif
#ifdef ADAPTIVE_TREEFORCE_UPDATE
int needs_new_treeforce(int i);
#endif
void find_timesteps(void);
#ifdef GALSF
void compute_stellar_feedback(void);
#endif
void compute_hydro_densities_and_forces(void);
void compute_grav_accelerations(void);
void calc_memory_checksum(void *base, size_t bytes);

void get_disk_forces(double RR, double zz, double *f_R, double *f_z);
double get_disk_mass(double time);
void growing_disk_init(void);

double get_turb_pot(double x, double y, double z);
void calculate_and_assign_nonideal_mhd_coefficients(int i, struct particle_data *pp, struct gas_cell_data *cell);
void calculate_and_assign_conduction_and_viscosity_coefficients(int i, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef TURB_DIFFUSION
void calculate_and_assign_turbulent_diffusion_coefficients(int i, struct particle_data *pp = P, struct gas_cell_data *cell = CellP);
#endif

void   sub_turb_move_perturbers(double t0, double t1);
void   sub_turb_add_forces(void);
void   sub_turb_read_table(void);
void   sub_turb_parent_halo_accel(double dx, double dy, double dz, double *acc);
double sub_turb_enclosed_mass(double r, double msub, double vmax, double radvmax, double c);

void interpolate_fluxes_opacities_gasgrains(void);
#if defined(RT_OPACITY_FROM_EXPLICIT_GRAINS)
double return_grain_extinction_efficiency_Q(int i, int k_freq);
#endif
int powerspec_turb_find_nearest_evaluate(int target, int mode, int *nexport, int *nsend_local);
void powerspec_turb_calc_dispersion(void);
double powerspec_turb_obtain_fields(void);
void powerspec_turb_save(char *fname, double *disp);
void powerspec_turb_collect(void);
void powerspec_turb(int filenr);
void compute_additional_forces_for_all_particles(void);


void set_cosmo_factors_for_current_time(void);
void drift_extra_physics(int i, integertime tstart, integertime tend, double dt_entr);

void set_non_standard_physics_for_current_time(void);
void calculate_non_standard_physics(void);
void compute_statistics(void);
void execute_resubmit_command(void);
void make_list_of_active_particles(void);
void output_extra_log_messages(void);


/* Per-rank share of a balanced particle assignment, rounded UP. Plain TotNumPart/NTask throws
   away the remainder before PartAllocFactor is applied, which is invisible at large N and is the
   whole budget at small N (3 particles on 4 ranks truncates to 0, and nothing fits in 0). Every
   place that derives the per-rank assignment cap calls this. */
static inline long long balanced_particles_per_rank(long long total, int ntask)
{
    if(ntask <= 0) {return total;}
    return total / (long long) ntask + ((total % (long long) ntask) != 0);   /* not (total+ntask-1)/ntask, which can overflow */
}

static inline double WRAP_POSITION_UNIFORM_BOX(double x)
{
    while(x >= All.BoxSize) {x -= All.BoxSize;}
    while(x < 0) {x += All.BoxSize;}
    return x;
}

static inline double DMAX(double a, double b) { return (a > b) ? a : b; }
static inline double DMIN(double a, double b) { return (a < b) ? a : b; }
static inline int IMAX(int a, int b) { return (a > b) ? a : b; }
static inline int IMIN(int a, int b) { return (a < b) ? a : b; }
static inline double MINMOD(double a, double b) {return (a>0) ? ((b<0) ? 0 : DMIN(a,b)) : ((b>=0) ? 0 : DMAX(a,b));}
/* special version of MINMOD below: a is always the "preferred" choice, b the stability-required one. here we allow overshoot, just not opposite signage */
static inline double MINMOD_G(double a, double b) {return a;}

static inline double c_light_code_reduced(int k_freq, struct particle_data *pp, struct gas_cell_data *cell) {
#if defined(RT_FLUXLIMITER)
    return C_LIGHT_CODE;
#else
    return RT_SPEEDOFLIGHT_REDUCTION * C_LIGHT_CODE;
#endif
}
static inline double rsol_correction_factor_for_velocity_terms(int k_freq, struct particle_data *pp, struct gas_cell_data *cell) {return RT_SPEEDOFLIGHT_REDUCTION;}

double ForceSoftening_KernelRadius(int p);
#ifdef KETJU_TYPE4_STARS
void tree_pair_softening(int p, double *soft, double *zeta);
void ketju_snapshot_tree_softening(void);
#endif
double sigmoid_sqrt(double x);
/* velocity_gradient_norm is now a member function of gas_cell_data — use cell[i].velocity_gradient_norm() */
/* Free-function compat shims for modules synced verbatim from gizmo-cpp (the dust chemistry
   module calls these as globals; here they are member functions): */
static inline double Get_Particle_Size(int i) {return P[i].Get_Particle_Size();}
static inline double velocity_gradient_norm(int i) {return CellP[i].velocity_gradient_norm();}

#ifdef BOX_SHEARING
void calc_shearing_box_pos_offset(void);
#endif


int ngb_treefind_variable_threads_targeted(MyDouble searchcenter[3], MyFloat rkern, int target, int *startnode,
                                           int mode, int *exportflag, int *exportnodecount, int *exportindex,
                                           int *ngblist, int TARGET_BITMASK);
inline int ngb_treefind_variable_threads_targeted(const Vec3<MyDouble>& searchcenter, MyFloat rkern, int target, int *startnode, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int TARGET_BITMASK) { return ngb_treefind_variable_threads_targeted(const_cast<MyDouble*>(searchcenter.data), rkern, target, startnode, mode, exportflag, exportnodecount, exportindex, ngblist, TARGET_BITMASK); }

int ngb_treefind_pairs_threads_targeted(MyDouble searchcenter[3], MyFloat rkern, int target, int *startnode,
                                           int mode, int *exportflag, int *exportnodecount, int *exportindex,
                                           int *ngblist, int TARGET_BITMASK);
inline int ngb_treefind_pairs_threads_targeted(const Vec3<MyDouble>& searchcenter, MyFloat rkern, int target, int *startnode, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int TARGET_BITMASK) { return ngb_treefind_pairs_threads_targeted(const_cast<MyDouble*>(searchcenter.data), rkern, target, startnode, mode, exportflag, exportnodecount, exportindex, ngblist, TARGET_BITMASK); }



void do_distortion_tensor_kick(int i, double dt_gravkick);
void set_predicted_quantities_for_extra_physics(int i);
void do_kick_for_extra_physics(int i, integertime tstart, integertime tend, double dt_entr);

void set_eos_pressure(int i, struct particle_data *pp = P, struct gas_cell_data *cell = CellP);
#if defined(EOS_GAMMA_PROBE) && defined(EOS_GENERAL)
void eos_gamma_probe_report(void);
#endif
double return_user_desired_target_density(int i);
double return_user_desired_target_pressure(int i);
#ifdef EOS_TILLOTSON
void tillotson_eos_init(void);
#endif
#ifdef EOS_ANEOS
#include "../eos/aneos.h"
#endif
/* the positivity catch on a specific internal energy update u_old -> u_new: the energy halves when the update would take it
   below half; and where the material has a lowest valid energy u_floor > 0, the result is never below that (0: no bound) */
static inline double internal_energy_positivity_catch(double u_old, double u_new, double u_floor)
{
    double u = (u_new < 0.5*u_old) ? 0.5*u_old : u_new;
    return (u_floor > 0 && u < u_floor) ? u_floor : u;
}
/* the lowest specific internal energy [code units] at which a cell's material has a valid equation of state at density rho
   [code units]: for an ANEOS table material, the energy at the table's lowest valid temperature there; 0 (no bound) otherwise */
static inline double lowest_valid_internal_energy(int composition_type, double rho)
{
#ifdef EOS_ANEOS
    return aneos_min_specific_energy(composition_type, rho * UNIT_DENSITY_IN_CGS) / UNIT_SPECEGY_IN_CGS;
#else
    (void)composition_type; (void)rho; return 0;
#endif
}

#ifdef SPECIAL_POINT_WEIGHTED_MOTION
double weight_function_for_weighted_motion_smoothing(double r, int mode);
#endif

#ifdef EOS_SUBSTELLAR_ISM
void hydrogen_molecule_partitionfunc(double temp, double result[3]);
void hydrogen_molecule_zrot_mixture(double temp, double result[3]);
void hydrogen_molecule_zvib(double temp, double result[3]);
double hydrogen_molecule_energy(double temp);
double hydrogen_molecule_gamma(double temp);
#endif

void read_fof(int num);
int fof_compare_ID_list_ID(const void *a, const void *b);

void myfree_msg(void *p, char *msg);
void kspace_neutrinos_init(void);

#ifdef OUTPUT_TWOPOINT_ENABLED
void twopoint(void);
void twopoint_save(void);
int twopoint_ngb_treefind_variable(MyDouble searchcenter[3], MyFloat rsearch, int target, int *startnode, int mode, int *nexport, int *nsend_local);
int twopoint_count_local(int target, int mode, int *nexport, int *nsend_local);
#endif

void powerspec(int flag, int *typeflag);
double PowerSpec_Efstathiou(double k);
void powerspec_save(void);
void foldonitself(int *typelist);
void dump_potential(void);

int snIaheating_evaluate(int target, int mode, int *nexport, int *nSend_local);
void snIa_heating(void);
void voronoi_setup_exchange(void);

double get_neutrino_powerspec(double k, double ascale);
double get_powerspec(double k, double ascale);
void init_transfer_functions(void);


int MPI_Check_Sendrecv(void *sendbuf, int sendcount, MPI_Datatype sendtype,
                       int dest, int sendtag, void *recvbufreal, int recvcount,
                       MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm, MPI_Status * status);

void mpi_sparse_counts(const int *send_count, int *recv_count, const long long flags_in[4], long long flags_out[4]);
void mpi_exchange_with_partners(int ngrp_lo, int ngrp_hi, int tag, char *sbuf, const int *scount, const int *soff, size_t ssize,
                                char *rbuf, const int *rcount, const int *roff, size_t rsize);
int MPI_Sizelimited_Sendrecv(void *sendbuf0, size_t sendcount, MPI_Datatype sendtype,
                             int dest, int sendtag, void *recvbuf0, size_t recvcount,
                             MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm,
                             MPI_Status *status);

int mpi_calculate_offsets(int *send_count, int *send_offset, int *recv_count, int *recv_offset, int send_identical);
void sort_based_on_field(void *data, int field_offset, int n_items, int item_size, void **data2ptr);
void mpi_distribute_items_to_tasks(void *data, int task_offset, int *n_items, int *max_n, int item_size);
int getNodeCount(void);
void gizmo_node_comm_init(void);
void gizmo_node_comm_finalize(void);

void parallel_sort_special_P_GrNr_ID(void);
void calculate_power_spectra(int num, long long *ntot_type_all);


int pmforce_is_particle_high_res(int type, Vec3<double>& Pos);
#ifdef PM_EXACT_SELF_POTENTIAL_DIAG
double pm_exact_self_potential(double mass, double dx, double dy, double dz);
#endif
#if defined(PMGRID)
/* a particle's own long-range mesh potential in P.Potential (comoving, with G); energy reports remove it from 1/2 sum m Phi.
   Periodic mesh with the energy diagnostics on: the exact CIC value; else -G m / (sqrt(pi) r_s), the continuum r -> 0 limit */
static inline double pm_self_potential(int i)
{
#ifdef PM_EXACT_SELF_POTENTIAL_DIAG
    return P[i].PM_SelfPotential; /* exact CIC mesh value at the last PM evaluation (pm_periodic.cc) */
#else
    double rs = All.Asmth[0];
#ifdef PM_PLACEHIGHRESREGION
    if(pmforce_is_particle_high_res(P[i].Type, P[i].Pos)) {rs = All.Asmth[1];}
#endif
    return -All.G * P[i].Mass / (sqrt(M_PI) * rs);
#endif
}
#endif

void compare_partitions(void);
void assign_unique_ids(void);
int permut_data_compare(const void *a, const void *b);
void  generate_permutation_in_active_list(void);

void conduction(void);
void conduction_matrix_multiply(double *in, double *out);
double conduction_vector_multiply(double *a, double *b);
int conduction_evaluate(int target, int mode, double *in, double *out, double *sum,
			int *nexport, int *nsend_local);


void fof_get_group_center(double *cm, int gr);
void fof_get_group_velocity(double *cmvel, int gr);
int fof_find_dmparticles_evaluate(int target, int mode, int *nexport, int *nsend_local);
void fof_compute_group_properties(int gr, int start, int len);

#ifdef TURB_DIFF_DYNAMIC
double INLINE_FUNC Get_Particle_Size_for_turb(int i);
#endif
void parallel_sort(void *base, size_t nmemb, size_t size, int (*compar) (const void *, const void *));
void parallel_sort_comm(void *base, size_t nmemb, size_t size, int (*compar) (const void *, const void *), MPI_Comm comm);
int compare_IDs(const void *a, const void *b);
void test_id_uniqueness(void);
int compare_densities_for_sort(const void *a, const void *b);
int io_compare_P_ID(const void *a, const void *b);
int io_compare_P_GrNr_SubNr(const void *a, const void *b);
void drift_particle(int i, integertime time1);
double drift_divv_factor(int i, double dt_drift);
double particle_motion_speed_bound(int i);
void put_symbol(double t0, double t1, char c);
void write_cpu_log(void);
int get_timestep_bin(integertime ti_step);
const char* svn_version(void);
void find_particles_and_save_them(int num);
void lineofsight_output(void);
void sum_over_processors_and_normalize(void);
void absorb_along_lines_of_sight(void);
void output_lines_of_sight(int num);
integertime find_next_lineofsighttime(integertime time0);
integertime find_next_gridoutputtime(integertime ti_curr);
void add_along_lines_of_sight(void);
void do_the_kick(int i, integertime tstart, integertime tend, integertime tcurrent, int mode);
#ifdef MERGE_INACTIVE_PARENT_COMPLETES_STEP_WITH_OWN_RATES
extern int KickTreatsParticleAsActive;
#endif
void x86_fix(void) ;

void *mymalloc_fullinfo(const char *varname, size_t n, const char *func, const char *file, int linenr);
void *mymalloc_movable_fullinfo(void *ptr, const char *varname, size_t n, const char *func, const char *file, int line);

void *myrealloc_fullinfo(void *p, size_t n, const char *func, const char *file, int line);
void *myrealloc_movable_fullinfo(void *p, size_t n, const char *func, const char *file, int line);

void myfree_fullinfo(void *p, const char *func, const char *file, int line);
void myfree_movable_fullinfo(void *p, const char *func, const char *file, int line);

int mymalloc_movable_can_resize(void *p, size_t n, const char **why);
size_t mymalloc_rounded_size(size_t n);
size_t mymalloc_block_size(void *p);

void mymalloc_init(void);
void dump_memory_table(void);
void report_detailed_memory_usage_of_largest_task(size_t *OldHighMarkBytes, const char *label, const char *func, const char *file, int line);

double get_shear_viscosity(int i);

void kinetic_feedback_mhm(void);
int kin_compare_key(const void *a, const void *b);
void kinetic_evaluate(int target, int mode);

int fof_find_dmparticles_evaluate(int target, int mode, int *nexport, int *nsend_local);

/* Get_Particle_Size is now a member function of particle_data — use P[i].Get_Particle_Size() or pp[i].Get_Particle_Size() */
double INLINE_FUNC Get_Particle_Expected_Area(double h);
double Get_Gas_Ionized_Fraction(int i, struct particle_data *pp = P, struct gas_cell_data *cell = CellP);
double CR_calculate_adiabatic_gasCR_exchange_term(int i, double dt_entr, double gamma_minus_eCR_tmp, int mode, struct particle_data *pp, struct gas_cell_data *cell);
double INLINE_FUNC Get_CosmicRayEnergyDensity_cgs(int i, struct particle_data *pp, struct gas_cell_data *cell);
double CR_gas_heating(int target, double n_elec, double nH0, double nHcgs, struct particle_data *pp, struct gas_cell_data *cell);
double Get_CosmicRayIonizationRate_cgs(int i, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef GHOSDT_G0_CR
double ghosdt_hu21_sigma_sfr_ratio(void); /* Sigma_SFR / Sigma_SFR,0 (Hu+21) from FactorG0 and the x-y box area */
#endif
#ifdef GALSF_RESOLVEDISM_CR_SIGMA_SFR
void cr_update_sigma_sfr(void);   /* rebuilds the 500 pc/100 pc annular Sigma_SFR every 1 Myr */
double cr_xi_H_sigma_sfr(int target); /* xi_H from the cell's annulus, before N_H attenuation */
#endif
#ifdef GALSF_RESOLVEDISM_TALLBOX
#define HU_TALLBOX_FIELD_DEFINED
void hu_tallbox_field(double zc, double *az, double *tzz, double *phi);
double analytic_external_potential(int i); /* Hu+21 tallbox potential of particle i, Phi(midplane) = 0 */
#endif
#ifdef COSMIC_RAY_FLUID
void CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients(int i, struct particle_data *pp, struct gas_cell_data *cell);
double Get_CosmicRayGradientLength(int i, int k_CRegy, struct particle_data *pp, struct gas_cell_data *cell);
double CosmicRay_Update_DriftKick(int i, double dt_entr, int mode, struct particle_data *pp, struct gas_cell_data *cell);
double CR_cooling_and_gas_heating(int target, double n_elec, double nH_cgs, double dtime_cgs, int mode);
double CR_energy_spectrum_injection_fraction(int k_CRegy, int source_type, double shock_vel, int return_index_in_bin, int target, struct particle_data *pp, struct gas_cell_data *cell);
double return_cosmic_ray_anisotropic_closure_function_threechi(int target, int k_CRegy, struct gas_cell_data *cell);
void inject_cosmic_rays(double CR_energy_to_inject, double injection_velocity, int source_type, int target, double *dir, struct gas_cell_data *cell, int mode);
void cosmic_ray_inject_from_resolved_shocks(int i, double dt_entr, int mode, struct gas_cell_data *cell);
double return_CRbin_M1speed(int k_CRegy);
double INLINE_FUNC cosmicrayfluid_rsol_corrfac(int k);
double INLINE_FUNC Get_Gas_CosmicRayPressure(int i, int k_CRegy, struct gas_cell_data *cell);
double evaluate_cr_transport_reductionfactor(int target, int k_CRegy, int mode, struct gas_cell_data *cell);
double Get_AlfvenMachNumber_Local(int i, double vA_idealMHD_codeunits, int use_shear_corrected_vturb_flag, struct gas_cell_data *cell);
double diffusion_coefficient_constant(int target, int k_CRegy, struct gas_cell_data *cell);
double diffusion_coefficient_extrinsic_turbulence(int mode, int target, int k_CRegy, double M_A, double L_scale, double b_muG, double vA_noion, double rho_cgs, double temperature, double cs_thermal, double nh0, double nHe0, double f_ion);
double diffusion_coefficient_self_confinement(int mode, int target, int k_CRegy, double M_A, double L_scale, double b_muG, double vA_noion, double rho_cgs, double temperature, double cs_thermal, double nh0, double nHe0, double f_ion);
double return_CRbin_CR_energies_in_GeV(int target, int k_CRegy);
double return_CRbin_CR_charge_in_e(int target, int k_CRegy);
int return_CRbin_CR_species_ID(int k_CRegy);
double return_CRbin_kinetic_energy_in_GeV(int target, int k_CRegy);
double return_CRbin_gamma_factor(int target, int k_CRegy);
double gamma_eos_of_crs_in_bin(int k_CRegy);
double return_CRbin_beta_factor(int target, int k_CRegy);
void CR_cooling_and_losses(int target, double n_elec, double nHcgs, double dtime_cgs, struct particle_data *pp, struct gas_cell_data *cell);
double return_CRbin_CRmass_in_mp(int target, int k_CRegy);
double return_CRbin_CR_rigidity_in_GV(int target, int k_CRegy);
double CR_get_streaming_loss_rate_coefficient(int target, int k_CRegy, struct gas_cell_data *cell);
double Get_Gas_ion_Alfven_speed_i(int i, struct gas_cell_data *cell);
double return_CRbin_nuplusminus_asymmetry(int i, int k_CRegy, struct gas_cell_data *cell);
#if defined(CRFLUID_EVOLVE_SPECTRUM)
void CR_spectrum_define_bins(void);
void CR_initialize_multibin_quantities(void);
void CR_cooling_and_losses_multibin(int target, double n_elec, double nHcgs, double dtime_cgs, int mode_driftkick, struct particle_data *pp, struct gas_cell_data *cell);
double CR_return_slope_from_number_and_energy_in_bin(double energy_in_code_units, double number_effective_in_code_units, double bin_centered_energy_in_GeV, int k_bin);
double CR_return_new_bin_edge_from_rate(double rate_dt_dimless, double x_m_bin, double x_p_bin, int loss_mode, int NR_key, double additional_variable_dummy);
double CR_coulomb_energy_integrand(double x, double tau, double slope);
double CR_reaccel_energy_integrand(double x, double tau, double slope, double delta_slope, int NR_key);
double CR_compton_energy_integrand(double x, double tau, double slope);
int CR_check_if_bin_is_nonrelativistic(int k_bin);
double CR_return_true_number_in_bin(int target, int k_bin, struct gas_cell_data *cell);
double CR_return_effective_number_in_bin_in_codeunits(int target, int k_bin, struct gas_cell_data *cell);
double CR_return_spectral_slope_target(int target, int k_bin, struct gas_cell_data *cell);
double CR_get_number_in_bin_from_slope(int target, int k_bin, double energy, double slope);
double CR_return_mean_energy_in_bin_in_GeV(int target, int k_bin, struct gas_cell_data *cell);
double CR_return_mean_rigidity_in_bin_in_GV(int target, int k_bin, struct gas_cell_data *cell);
int compare_CR_rigidity_for_sort(const void *a, const void *b);
double return_CRbin_kinetic_energy_in_GeV_binvalsNRR(int k_CRegy);
#endif
#endif
#ifdef EOS_ELASTIC
void elastic_body_update_driftkick(int i, double dt_entr, int mode);
#endif
#if defined(EOS_ELASTIC) || defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
double get_negative_pressure_tensilecorrfac(double r, double h_i, double h_j);
#endif
/* Get_Gas_effective_soundspeed_i is now cell[i].effective_soundspeed() */
/* Get_Gas_Fast_MHD_wavespeed_i is now cell[i].fast_MHD_wavespeed() */
double Get_Gas_Mean_Molecular_Weight_mu(double T_guess, double rho, double *xH0, double *ne_guess, double urad_from_uvb_in_G0, int target, struct particle_data *pp, struct gas_cell_data *cell);
void update_explicit_molecular_fraction(int i, double dtime_cgs, struct particle_data *pp, struct gas_cell_data *cell);
double molecfrac_rootfind_function(double fH2, double x00, double x01, double x_b_0, double x_c, double y_a, double G_LW_dt_unshielded);
double return_dust_to_metals_ratio_vs_solar(int i, double T_dust_manual_override, struct particle_data *pp, struct gas_cell_data *cell);
double INLINE_FUNC yhelium(int target, struct particle_data *pp);
double Get_Gas_Molecular_Mass_Fraction(int i, double temperature, double neutral_fraction, double free_electron_ratio, double urad_from_uvb_in_G0, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef MAGNETIC
double Get_DtB_FaceArea_Limiter(int i, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
double Get_Gas_CleaningSpeed(int i);
double Get_Gas_Psi_Conservative(int i);
extern double PsiDampEnergyCumul;
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
#define MHD_ENERGY_LEDGER_N 9
extern double MHDEnergyLedger[MHD_ENERGY_LEDGER_N];
#endif
#ifdef DIVBCLEANING_DEDNER
double INLINE_FUNC Get_Gas_PhiField(int i_particle_id);
double INLINE_FUNC Get_Gas_PhiField_DampingTimeInv(int i_particle_id);
#endif
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
double INLINE_FUNC Get_Particle_Size_AGS(int i);
double get_particle_volume_ags(int j);
#endif

double INLINE_FUNC hubble_function(double a);
#ifdef GR_TABULATED_COSMOLOGY
double DarkEnergy_a(double);
double DarkEnergy_t(double);
#ifdef GR_TABULATED_COSMOLOGY_W
void fwa_init(void);
double INLINE_FUNC fwa(double);
double INLINE_FUNC get_wa(double);
#ifdef GR_TABULATED_COSMOLOGY_G
double INLINE_FUNC dHfak(double a);
double INLINE_FUNC dGfak(double a);
#endif
#endif
#endif

#ifdef GR_TABULATED_COSMOLOGY_H
double INLINE_FUNC hubble_function_external(double a);
#endif

void sink_accretion(void);
#include "../sinks/sink_ledger.h"
#ifdef SINK_WIND_SPAWN
void get_random_orthonormal_basis(int i, uint64_t site_salt, uint64_t event, Vec3<double>& nx, Vec3<double>& ny, Vec3<double>& nz);
void set_spawn_orthonormal_basis(int i, int mode, Vec3<double>& jx, Vec3<double>& jy, Vec3<double>& jz);
void get_wind_spawn_direction(int i, int num_spawned_this_call, int mode, Vec3<double>& ny, Vec3<double>& nz, Vec3<double>& veldir, Vec3<double>& dpdir);
double get_spawned_cell_launch_speed(int i, struct particle_data *pp);
#ifdef MAGNETIC
void get_wind_spawn_magnetic_field(int j, int mode, Vec3<double>& ny, Vec3<double>& nz, Vec3<double>& dpdir, double d_r);
#endif
int sink_spawn_particle_wind_shell( int i, int dummy_cell_i_to_clone, int num_already_spawned );
void spawn_sink_wind_feedback(void);
#endif
int sink_evaluate(int target, int mode, int *nexport, int *nsend_local);
int sink_evaluate_swallow(int target, int mode, int *nexport, int *nsend_local);

int  sink_compare_key(const void *a, const void *b);

void fof_fof(int num);
void fof_import_ghosts(void);
void fof_course_binning(void);
void fof_find_groups(void);
void fof_check_cell(int p, int i, int j, int k);
void fof_find_minids(void);
int fof_link_accross(void);
void fof_exchange_id_lists(void);
int fof_grid_compare(const void *a, const void *b);
void fof_compile_catalogue(void);
void fof_save_groups(int num);
void fof_save_local_catalogue(int num);
void fof_find_nearest_dmparticle(void);
int fof_find_nearest_dmparticle_evaluate(int target, int mode, int *nexport, int *nsend_local);

int fof_compare_key(const void *a, const void *b);
void fof_link_special(void);
void fof_link_specialpair(int p, int s);
void fof_make_sink_particles(void);

int io_compare_P_GrNr_ID(const void *a, const void *b);
void write_file(char *fname, int readTask, int lastTask);
void distribute_file(int nfiles, int firstfile, int firsttask, int lasttask, int *filenr, int *primary_taskID, int *last);
int get_values_per_blockelement(enum iofields blocknr);
int get_datatype_in_block(enum iofields blocknr);
void get_dataset_name(enum iofields blocknr, char *buf);
int blockpresent(enum iofields blocknr);
void fill_write_buffer(enum iofields blocknr, int *pindex, int pc, int type);
void empty_read_buffer(enum iofields blocknr, int offset, int pc, int type);
long long get_particles_in_block(enum iofields blocknr, int *typelist, const long long *npart_file);
int binary_snapshot_file_fits(const long long *counts, int filenr);
int get_bytes_per_blockelement(enum iofields blocknr, int mode);
void read_file(char *fname, int readTask, int lastTask);
void get_Tab_IO_Label(enum iofields blocknr, char *label);

#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
double evaluate_starstar_merger_for_starcluster_particle_pair(int i, int j);
int evaluate_starstar_merger_for_starcluster_eligibility(int i);
#endif


void long_range_init_regionsize(void);
int find_files(char *fname);
int metals_compare_key(const void *a, const void *b);
void enrichment_evaluate(int target, int mode);
void pm_init_nonperiodic_allocate(void);
void  pm_init_nonperiodic_free(void);
int grav_tree_compare_key(const void *a, const void *b);
int dens_compare_key(const void *a, const void *b);
int hydro_compare_key(const void *a, const void *b);
int data_index_compare(const void *a, const void *b);
int peano_compare_key(const void *a, const void *b);
void mysort_dataindex(void *b, size_t n, size_t s, int (*cmp) (const void *, const void *));
void mysort_domain(void *b, size_t n, size_t s);
void mysort_idlist(void *b, size_t n, size_t s, int (*cmp) (const void *, const void *));
void mysort_pmperiodic(void *b, size_t n, size_t s, int (*cmp) (const void *, const void *));
void mysort_pmnonperiodic(void *b, size_t n, size_t s, int (*cmp) (const void *, const void *));
void mysort_peano(void *b, size_t n, size_t s, int (*cmp) (const void *, const void *));
void check_wind_creation(void);
void treat_outflowing_particles(void);
void set_injection_accel(void);

int density_isactive(int n);
int GasGrad_isactive(int i, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef NGB_PAIR_CACHE
void ngb_pair_cache_begin_record(void);
void ngb_pair_cache_begin_replay(void);
void ngb_pair_cache_free(void);
#endif

#ifdef HYDRO_VOLUME_CORRECTIONS
void cellcorrections_calc(void);
void cellcorrections_final_operations_and_cleanup(void);
#endif

size_t sizemax(size_t a, size_t b);
size_t comm_buffer_bytes(void);

void reconstruct_timebins(void);
void init_peano_map(void);
peano1D domain_double_to_int(double d);
peanokey domain_peano_key(int i, peanokey *morton); /* the ONLY place a position becomes a key; see domain.cc */
peanokey peano_hilbert_key(peano1D x, peano1D y, peano1D z, int bits);
peanokey peano_and_morton_key(peano1D x, peano1D y, peano1D z, int bits, peanokey *morton);
peanokey morton_key(peano1D x, peano1D y, peano1D z, int bits);

void catch_abort(int sig);
void catch_fatal(int sig);
void terminate_processes(void);
void enable_core_dumps_and_fpu_exceptions(void);
void write_pid_file(void);
void pm_init_periodic_allocate(void);
void pm_init_periodic_free(void);
void move_particles(integertime time1);
void find_next_sync_point_and_drift(void);
void find_dt_displacement_constraint(double hfac);
#ifdef WAKEUP
void process_wake_ups(void);
#endif
void wakeup_list_note(int i);
#ifdef SNE_BROADCAST_TIMESTEP
double sne_broadcast_velocity(int i, double n_sn);
void sne_broadcast_record(Vec3<MyDouble> pos, double v);
void sne_causal_wake(void);
#endif
void wakeup_list_invalidate(void);
void set_units_sfr(void);
void gravity_forcetest(void);
void allocate_commbuffers(void);
void allocate_memory(void);
/* Grow the persistent blocks sized by the particle capacity to new_maxpart / new_maxpartgas and publish the
   new All.MaxPart / All.MaxPartGas. The ONLY route by which those may change once storage exists. Capacity
   only rises, and because it is also the gravity tree's node-index base this may only run with no tree
   standing. It is rank-local and does no communication, so the caller must pass the same arguments on every
   rank; All.MaxPart is rank-identical and must stay so. Asking for the capacity in force returns at once.
   Returns 0 on success, or nonzero after leaving the capacity untouched and saying why on stdout: 7720 the
   request is below what is already here, 7721 above the run's ceiling, 7722 a tree is standing, 7723 a
   non-movable arena block blocks the grow, 7724 the memory-manager budget has no room. */
int resize_particle_storage(int new_maxpart, int new_maxpartgas);
/* Whether that call would go through on this rank, asked with no side effect so the collective decision can
   be gated on every rank's answer before any rank commits -- a grow cannot be undone. */
int resize_particle_storage_is_possible(int new_maxpart, int new_maxpartgas);
void set_particle_capacity_ceiling(void);
void begrun(void);
void check_omega(void);
void compute_accelerations(void);
void compute_global_quantities_of_system(void);
void compute_potential(void);
void construct_timetree(void);
void star_formation_parent_routine(void);
#if defined(TURB_DRIVING)
void do_turb_driving_step_first_half(void);
void do_turb_driving_step_second_half(void);
double st_return_dt_between_updates(void);
double st_return_mode_correlation_time(void);
double st_return_rms_acceleration(void);
double st_turbdrive_get_gaussian_random_variable(void);
void st_turbdrive_init_ouseq(void);
void st_turbdrive_calc_phases(void);
double st_return_driving_scale(void);
#endif
double evaluate_NH_from_GradRho(MyFloat gradrho[3], double rkern, double rho, double numngb_ndim, double include_h, int target, struct particle_data *pp = P);
inline double evaluate_NH_from_GradRho(const Vec3<MyFloat>& gradrho, double rkern, double rho, double numngb_ndim, double include_h, int target, struct particle_data *pp = P) { return evaluate_NH_from_GradRho(const_cast<MyFloat*>(gradrho.data), rkern, rho, numngb_ndim, include_h, target, pp); }
double evaluate_time_since_t_initial_in_Gyr(double t_initial);
double time_since_code_time_in_physical(double t_code);

#if defined(FOF) && defined(SUBFIND_HBT)
int hbt_next_catalogue_only_number(double scheduled);
int hbt_stars_on_true_state(void);
#endif
#ifdef GALSF
#ifdef SINGLE_STAR_SINK_DYNAMICS
void init_fresh_sink_ids(void);
#endif
int is_particle_single_star_eligible(long i);
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
int sf_channel_for_cell(int i);
#endif
void set_particle_formation_time(long i, double t_code);
#ifdef INPUT_READ_STELLA_STARS
void resolvedism_init_ic_star(int i);
#endif
double particle_time_since_formation_in_physical(long i);
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
double protostellar_time_in_current_stage_in_physical(long i);
#endif
double evaluate_stellar_age_Gyr(long i);
double evaluate_light_to_mass_ratio(double stellar_age_in_gyr, int i);
double calculate_relative_light_to_mass_ratio_from_imf(double stellar_age_in_gyr, int i, int mode);
double calculate_individual_stellar_luminosity(double mdot, double mass, long i);
double return_probability_of_this_forming_sink_from_seed_model(int i);

void particle2in_addFB_fromstars(struct addFB_evaluate_data_in_ *in, int i, int fb_loop_iteration);
double mechanical_fb_calculate_eventrates(int i, double dt);
double Z_for_stellar_evol(int i);
#ifdef METALS
void get_jet_yields(double *yields, int i);
#endif
#if defined(GALSF_FB_MECHANICAL) && defined(GALSF_FB_FIRE_STELLAREVOLUTION)
double mechanical_fb_calculate_eventrates_SNe(int i, double dt);
void mechanical_fb_calculate_eventrates_Winds(int i, double dt);
void mechanical_fb_calculate_eventrates_Rprocess(int i, double dt);
void mechanical_fb_calculate_eventrates_Agetracers(int i, double dt);
void particle2in_addFB_SNe(struct addFB_evaluate_data_in_ *in, int i);
void particle2in_addFB_winds(struct addFB_evaluate_data_in_ *in, int i);
void particle2in_addFB_Rprocess(struct addFB_evaluate_data_in_ *in, int i);
void particle2in_addFB_ageTracer(struct addFB_evaluate_data_in_ *in, int i);
#ifdef METALS
void get_wind_yields(double *yields, int i);
void get_SNe_yields(double *yields,int i,double t_gyr,int SNeIaFlag, double *Msne);
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
#ifdef GALSF_FB_FIRE_AGE_TRACERS_CUSTOM
int read_agetracerlist(char *fname);
#endif
int get_age_tracer_bin(double age);
double get_age_tracer_bin_start_time(int k);
#endif
#endif
#endif


#if defined(GALSF_ISMDUSTCHEM_MODEL)
void Initialize_ISMDustChem_Global_Variables();
void Initialize_ISMDustChem_Particle_Variables(int i);
void update_dust_processes(int i, double dtime_gyr);
void ISMDustChem_get_SNe_dust_yields(double *yields, int i, double t_gyr, int SNeIaFlag, double Msne);
void ISMDustChem_get_wind_dust_yields(double *yields, int i);
double specific_Z_AGB_dust(int spec_indx, double star_age, int z_bound);
double cumulative_AGB_dust_returns(int dust_type, double star_age, double z);
void update_dense_molecular_fields(int i, double temp, double rho, double nh0, double ne);
void update_dust_accretion(int i, double dtime_gyr, double temp, double rho);
void update_dust_sputtering(int i, double dtime_gyr, double temp, double rho);
double Lambda_Dust_HighTemperature_Gas_ISM(int target, double T, double n_elec);
double return_ismdustchem_species_of_interest_for_diffusion_and_yields(int i, int k, double mass);
double ISMDustChem_Return_Mass_Where_Dust_Shocked(double rho_cell_in_code_units, double Esne51_into_cell, double mass_preshock_in_code_units, double Z_cell);
void update_ISMDustChem_after_mechanical_injection(int j, double mass_shocked, double m0, double mf, double *Z_injected);
void ISMDustChem_update_iron_inclusions(int i);
void ISMDustChem_get_elem_yields_from_species_yields(double *dust_yields, double *species_yields);
void ISMDustChem_get_species_key_elem(int spec_indx, double *dust_metallicity, int *key_elem, double *key_num_atoms, double *key_mass);
void ISMDustChem_get_species_properties(int spec_indx, double *dust_atomic_weight, double *bulk_dens);
void ISMDustChemEvo_renormalize_dust_fields(int i);
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
void Initialize_ISMDustChemEvo_Particle_Variables(int i);
double get_ISMDustChemEvo_bin_mass(int i, int j, int k);
void update_ISMDustChemEvo_bin_number_and_slope(int i, int j, int k, double number_in_bin, double mass_in_bin);
void check_for_slope_limiting(int k, double bulk_dens, double *number_in_bin, double *slope_in_bin, double mass_in_bin);
void ISMDustChemEvo_get_SNe_dust_grain_size_yields(double *yields, int i, int SNeIaFlag, double Msne);
void ISMDustChemEvo_get_wind_dust_grain_size_yields(double *yields, double Msne);
void ISMDustChemEvo_update_bins_given_grain_size_change(int i, int j, double *bin_da, double mass_limit);
void update_dust_shattering_and_coagulation(int i, double dtime_gyr, double temp, double rho);
void update_dust_photodestruction(int i, double dtime_gyr);
void ISMDustChemEvo_precompute_poly_coeffs(void);
double ISMDustChemEvo_fast_shat_coag_poly(int i, int spec_indx, int bin_i, int bin_j);
double ISMDustChemEvo_explicit_shat_coag_poly(double ail, double aiu, double aic, double ajl, double aju, double ajc, double Ni, double si, double Nj, double sj);
void ISMDustChemEvo_update_bins_given_mass_change(int i, int j, double *bin_dM, double bulk_dens);
void ISMDustChemEvo_get_new_bin_N_and_slope_given_mass_change(double *bin_dM, double *bin_M, double *bin_N, double *bin_slope, double *new_bin_N, double *new_bin_slope, double bulk_dens);
void ISMDustChem_SNe_sputtering_step(int spec_indx, double *init_bin_N, double *init_bin_slope, double *init_bin_M, double *final_bin_N, double *final_bin_slope, double *final_bin_M, double bulk_dens);
void ISMDustChem_SNe_shattering_step(int spec_indx, double *init_bin_N, double *init_bin_slope, double *init_bin_M, double *final_bin_N, double *final_bin_slope, double *final_bin_M, double bulk_dens);
// Below functions only for debugging
void ISMDustChemEvo_check_bins_after_update(int i, int update_process, double mass);
void ISMDustChemEvo_check_yields_before_update(double *bin_nums, double *bin_slopes, double *bin_masses, int yields_process, int species_num, double total_mass);
#endif
#endif

#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL) || defined(GALSF_RESOLVEDISM_DUST)
double return_resolvedism_species_for_diffusion(int i, int k);
#endif

/* resolvedism_total_Z_from_EA removed: total Z = P[i].Metallicity[0] directly under 28-slot FIRE-pattern layout */
#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
void resolvedism_mass_balance_log(const char *tag);
#define MCBAL_LOG(tag) resolvedism_mass_balance_log(tag)
#else
#define MCBAL_LOG(tag) do {} while(0)
#endif

#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF)
void update_stellarnumber_and_timedistribofstarformation(void);
#endif

#ifdef SINGLE_STAR_FB_JETS
double single_star_jet_velocity(int n);
double single_star_jet_mdot(int n);
#endif
#ifdef SINGLE_STAR_DIRECT_GRAVITY
void star_direct_gravity_build_table(void);
void star_direct_gravity_compute(void);
void star_direct_gravity_free_table(void);
#endif
#ifdef SINGLE_STAR_FB_TIMESTEPLIMIT
double single_star_feedback_velocity_fortimestep(int n);
#endif
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
void singlestar_subgrid_protostellar_evolution_update_track(int n, double dm, double dt, int allow_stage_change = 1);
#if (SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION == 2)
double ps_polytropic_index(int stage, double mdot, double mass);
double ps_rhoc(double m, double n_ad, double r);
double ps_Pc(double m, double n_ad, double r);
double ps_Tc(double rhoc, double Pc);
double ps_beta(double m, double n_ad, double rhoc, double Pc);
double ps_betac(double rhoc, double Pc, double Tc);
double ps_dlogbeta_dlogm(double m, double r, double n_ad, double beta, double rhoc, double Pc);
double ps_dlogbetaperbetac_dlogm(double m, double r, double n_ad, double beta, double rhoc, double Pc, double Tc);
double ps_lum_I(double mdot);
double ps_lum_MS(double m);
double ps_radius_MS_in_solar(double m);
double ps_lum_Hayashi_BB(double m, double r);
#endif
double stellar_lifetime_in_Gyr(int n);
double single_star_relic_SN_mass(int n);
#if defined(SINGLE_STAR_FB_WINDS)
double single_star_wind_mdot(int n, int set_mode);
double single_star_wind_velocity(int n);
double single_star_escape_speed(int n);
double singlestar_WR_lifetime_Gyr(int n);
#endif
#if defined(SINGLE_STAR_FB_SNE)
double single_star_SN_velocity(int n);
void single_star_SN_init_directions(void);
#endif
#ifdef SINGLE_STAR_MERGE_AWAY_CLOSE_BINARIES
int is_star_eligible_for_binary_merge_away(int j);
#endif
#endif

#ifdef GRAIN_FLUID
void apply_grain_dragforce(void);
#endif

#ifdef RT_INFRARED
double get_min_allowed_dustIRrad_temperature(void);
double get_rt_ir_lambdadust_effective(double T, double rho, double *nH0_guess, double *ne_guess, int target, int update_Tdust);
double dust_dE_cooling(int i, double Tgas, double Tdust, double *Tdust_fixedpoint_1, double *Tdust_fixedpoint_2, struct particle_data *pp, struct gas_cell_data *cell);
double rt_ir_lambdadust(int i, double Tgas, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef COOLING
double rt_ir_gas_exchange_rate(int i, double T_gas, double w, struct particle_data *pp, struct gas_cell_data *cell);
extern thread_local double Lambda_IR_gas_exchange_last; /* the exchange term of the most recent CoolingRate call for a cell (lambda-type) */
#endif
#endif

#if defined(GALSF_FB_FIRE_RT_HIIHEATING) || (defined(RT_CHEM_PHOTOION) && defined(GALSF))
double particle_ionizing_luminosity_in_cgs(long i);
#endif

#ifdef GALSF_FB_FIRE_RT_HIIHEATING
void HII_heating_singledomain(void);
int do_the_local_ionization(int target, double dt, int source);
#endif

#ifdef GALSF_FB_FIRE_RT_LONGRANGE
void selfshield_local_incident_uv_flux(void);
#endif

#ifdef GALSF_FB_MECHANICAL
void determine_where_SNe_occur(void);
int addFB_evaluate_active_check(int i, int fb_loop_iteration);
void mechanical_fb_calc(int fb_loop_iteration);
void mechanical_fb_calc_toplevel(void);
void verify_and_assign_local_mechfb_integrals(void);
#endif

#ifdef GALSF_FB_THERMAL
void determine_where_addthermalFB_events_occur(void);
void thermal_fb_calc(void);
#endif

#ifdef COOL_METAL_LINES_BY_SPECIES
/*double GetMetalLambda(double, double);*/
double getSpCoolTableVal(long i,long j,long k,long tblK);
#ifndef CHIMES
double GetCoolingRateWSpecies(double nHcgs, double logT, double *Z);
double GetLambdaSpecies(long k_index, long index_x0y0, long index_x0y1, long index_x1y0, long index_x1y1, double dx, double dy, double dz, double mdz);
void LoadMultiSpeciesTables(void);
void ReadMultiSpeciesTables(int iT);
char *GetMultiSpeciesFilename(int i, int hk);
#endif
#endif

double sink_fb_angleweight(double sink_lum_input, Vec3<double>& sink_angle, double dx, double dy, double dz);
double sink_fb_angleweight_localcoupling(int j, double cos_theta, double r, double H_kernel);

#if defined(GALSF_SUBGRID_WINDS)
void assign_wind_kick_from_sf_routine(int i, double sm, double dtime, double* pvtau_return);
#endif

#if defined(GALSF_FB_FIRE_RT_LOCALRP)
void radiation_pressure_winds_consolidated(void);
#endif

#if defined(SINK_PARTICLES)
int sink_evaluate_PREPASS(int target, int mode, int *nexport, int *nSend_local);
#endif

#ifdef GALSF_SUBGRID_WINDS
#if (GALSF_SUBGRID_WIND_SCALING==2)
void disp_setup_smoothinglengths(void);
void disp_density(void);
#endif
#endif


#ifdef COSMIC_RAY_SUBGRID_LEBRON
double cr_get_source_injection_rate(int i, struct particle_data *pp, struct gas_cell_data *cell);
double cr_get_source_shieldfac(int i, struct particle_data *pp, struct gas_cell_data *cell);
#endif


#ifdef CHIMES
double chimes_convert_u_to_temp(double u, double rho, int target, struct particle_data *pp, struct gas_cell_data *cell);
void chimes_update_gas_vars(int target, struct particle_data *pp, struct gas_cell_data *cell);
void chimes_gizmo_exit(void);
#ifdef COOL_METAL_LINES_BY_SPECIES
void chimes_update_element_abundances(int i, struct particle_data *pp, struct gas_cell_data *cell);
#endif
#ifdef CHIMES_TURB_DIFF_IONS
void chimes_update_turbulent_abundances(int i, int mode, struct particle_data *pp, struct gas_cell_data *cell);
#endif
#ifdef CHIMES_METAL_DEPLETION
void chimes_init_depletion_data(void);
double chimes_jenkins_linear_fit(double nH, double T, double Ax, double Bx, double zx);
void chimes_compute_depletions(double nH, double T, int thread_id);
#endif
#else
#endif
void cooling_parent_routine(void);
#ifdef SGCHEM
void sgchem_init(void);
double do_sgchem_step(int target, double dt, double dl, int mode);
double sgchem_cool_cell(int target, double u_old, double dt);
double sgchem_startup_electrons(int target, double *x_HII, double *x_HI);
#if (CHEMISTRYNETWORK == 5) && !defined(SGCHEM_FORTRAN)
#define SGCHEM_EUV_H2 /* net 5 (C++) consumes ionising photons on H2: RT absorption must count them */
#endif
void sgchem_h2_euv_init(void);
double sgchem_h2_euv_ratio(double E_mean_eV, double e_hi_eV);
#if defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)
double sgchem_m1_h2_absorbers(int i);
#endif
#ifdef RT_CHEM_PHOTOION_HE
#define RT_H0_BAND_TOP_EV 24.6 /* M1 H0 band upper edge (rt_chem.cc nu_vec) */
#else
#define RT_H0_BAND_TOP_EV 500.
#endif
extern double CumulCoolingEnergyLoss; /* cumulative cooling energy loss [code energy units] */
extern double CumulMHDNumEnergy; /* sum of d(E_th+E_kin+E_B)/dt x dt of the hydro step: its net energy creation [code energy units] */
extern double CumulKickFloorEnergy; /* thermal energy added by the kick u-limiter and temperature floor [code energy units] */
extern double SGChemPIHeatErg, SGChemPIHeatCells; /* subgrid-PI floor heating in the current cooling pass [erg], cells */
extern double CumulPIHeatErg;                         /* cumulative subgrid-PI heating on this rank [erg] */
extern double PIHeatPendingErg, PIHeatPendingCells;   /* PI heating not yet written to FeedbackBudget */
#ifdef COSMIC_RAY_FLUID
extern double CumulCRLossEnergy;                      /* CR energy removed by the loss operator on this rank [code energy units] */
extern double CumulCRClipEnergy;                      /* CR energy added by the transport-step cap and zero floor on this rank [code energy units] */
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && defined(GALSF_RESOLVEDISM)
extern double CumulCRShockEnergy;                     /* CR energy injected at shocks on this rank [code energy units] */
#endif
#endif
#endif
#ifdef GALSF_RESOLVEDISM_FB
extern double CumulFeedbackEnergy;   /* cumulative feedback energy [erg] */
extern double CumulFeedbackCoupled;  /* cumulative measured coupled feedback energy [erg] */
#ifdef COSMIC_RAY_FLUID
extern double CumulCRInjectedErg;    /* CR energy measured at the feedback deposit [erg] */
double resolvedism_cr_energy_local(void);
#endif
double resolvedism_mech_energy_local(void); /* local gas thermal + kinetic energy [erg] */
extern double CumulSFEnergyRemoved;  /* gas thermal+kinetic energy removed by star formation on this rank [erg] */
extern double CumulFeedbackMass;     /* cumulative mass returned to gas [Msun] */
extern double CumulStarMassFormed;   /* cumulative stellar mass formed [Msun] */
extern double CumulFeedbackMetals;   /* cumulative metals returned to gas [Msun] */
extern long double CumulMetalYieldToGas, CumulMetalEjectedFromStars; /* metal ledger on this rank [code mass]; long double: ~1e-8 terms cancel to a much smaller total */
#if defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
extern double CumulElemToGas[NUM_METAL_SPECIES], CumulElemFromStars[NUM_METAL_SPECIES]; /* element ledger on this rank, per Metallicity slot: deposited, removed from stars [code mass] */
#endif
extern long double CumulOriginToGas[N_METAL_ORIGIN_SLOTS], CumulOriginFromGas[N_METAL_ORIGIN_SLOTS]; /* metal-origin ledger on this rank, per channel [code mass]; long double as the metal ledger: many small terms */
extern int CumulSNe, CumulAGB, CumulIa; /* cumulative event counts */
#endif
#if defined(GALSF_RESOLVEDISM_SAMPLE_IMF) || defined(GALSF_RESOLVEDISM_STOCHASTIC_IMF) || defined(GALSF_RESOLVEDISM_G0_VARIABLE)
double get_lifetime(double mass, double Z);
double get_logL_pe(double mass);
double get_logS_ly(double mass);
int get_index(double search);
#endif

/* Always-on mass-balance leak locator: log per-checkpoint M_bary + M_Z delta
 * to mass_balance_steps.txt; bracket suspect operations with MBARY_STEP("tag"). */
void mbary_step_checkpoint(const char *tag);
void mbary_book_outflow(int i); /* mass and composition of particle i leaving through an outflow boundary */
void mbary_book_removed(int i); /* mass and composition of particle i removed by the code (disrupted-star residue), booked as gone */
#define MBARY_STEP(tag) mbary_step_checkpoint(tag)

/* Energy step trace (core/energy_step_trace.cc): rank-local stage brackets, booked sources/sinks, one reduce per window */
enum {ESTEP_MERGE_SPLIT, ESTEP_FB_WIND_AGB, ESTEP_FB_SN_IA, ESTEP_FB_POST, ESTEP_FB_RADP, ESTEP_DIFF_UNPACK, ESTEP_PHOTOION, ESTEP_COOLING,
      ESTEP_DUST, ESTEP_SF_SPAWN, ESTEP_IMF_ACCRETE, ESTEP_RT_INJECT,
      ESTEP_INT_GRAV, ESTEP_INT_HYDRO, ESTEP_INT_KICK1, ESTEP_INT_KICK2, ESTEP_INT_DRIFT, ESTEP_NSTAGE};
enum {EBK_FB_WIND, EBK_FB_AGB, EBK_FB_SN, EBK_FB_IA, EBK_FB_FAILED, EBK_COOL_RAD, EBK_COOL_PI, EBK_COOL_FLOOR, EBK_SF_TH_LOCKED,
      EBK_SF_MAG_LOCKED, EBK_IMF_TH_LOCKED, EBK_IMF_MAG_LOCKED, EBK_IMF_KIN,
      EBK_MERGE_HEAT_NOT_RETURNED, EBK_SN_CELL_TH, EBK_SN_CELL_MAG, EBK_MERGE_MAG_LOST, EBK_KICK_FLOOR, EBK_OUTFLOW, EBK_INFO_HYDRO_NET, EBK_INFO_SN_RELKIN_HEAT,
      EBK_COOL_CR_LOSS, EBK_CR_CLIP, EBK_INFO_CR_SHOCK,
      EBK_RT_EMIT, EBK_RT_ABS, EBK_RT_TOIR, EBK_COOL_RAD_EXCHANGE, EBK_KETJU_CHAIN_POT, EBK_KETJU_COLLISION, EBK_KETJU_EXPAND,
      EBK_MERGE_PARENT_KICK, EBK_MERGE_PARENT_KICK_TO_INT, EBK_OUTFLOW_POT, EBK_N};
#ifdef OUTPUT_ENERGY_STEP_TRACE
extern double EstepBooked[EBK_N];
void estep_begin(int stage);
void estep_end(int stage);
void energy_step_trace_report(void);
double estep_cell_energy(int i);
double estep_cell_mag_energy(int i);
#define ESTEP_NCOMP 5
int estep_drift_target(void);
void estep_drift_components(int i, double e[ESTEP_NCOMP]);
void estep_drift_add(int stage, int i, const double before[ESTEP_NCOMP]);
double estep_cell_pot_energy(int i);
#define ESTEP_BEGIN(s) estep_begin(s)
#define ESTEP_END(s) estep_end(s)
#define ESTEP_BOOK(ch, x) do {double estep_x_ = (x); _Pragma("omp atomic") EstepBooked[ch] += estep_x_;} while(0)
#define ESTEP_REPORT() energy_step_trace_report()
#else
#define ESTEP_BEGIN(s)
#define ESTEP_END(s)
#define ESTEP_BOOK(ch, x)
#define ESTEP_REPORT()
#endif

/* Diff-unpack breakdown: pair-flux total vs clamp-correction contributions to dM_Z. */
void diff_unpack_breakdown_log(double dMZ_pair_loc, double dMZ_clamp_loc);

#ifdef GALSF_RESOLVEDISM_FB
void resolvedism_determine_SNe(void);
void resolvedism_inject_fb_energy(void);
void resolvedism_fb_thermal_calc(int loop_iteration);
void resolvedism_fb_momentum_calc(int fb_loop_iteration);
#ifdef GALSF_RESOLVEDISM_RADPRESSURE
int resolvedism_radp_source_star(int i);
#endif
extern MyIDType FB_SerialEventID; /* per-event FB serialization token (resolvedism_fb.cc); 0 = unrestricted */
extern MyIDType FB_SerialEventChild; extern long long FB_SerialEventGen; /* with the ID: siblings share the parent cell's ID */
#ifdef GALSF_RESOLVEDISM_RADPRESSURE_TREERAD
void resolvedism_radpressure_treerad(void); /* LEBRON-style per-cell direct radp from tree per-pixel fluxes (Uli 2026-07-08) */
#endif
#endif
#ifdef GALSF_RESOLVEDISM_PHOTOION
void resolvedism_photoionize(void);
double resolvedism_photoion_recomb_bill(double alpha_B, double rho_cgs, double M_cgs); /* recombinations per second billed for a cell [cgs] */
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
void assign_stellar_masses(void);
extern int IMF_AccretionModeParam, IMF_CellsConvertedThisCall;
double draw_one_mass_from_kroupa_IMF(unsigned long long *rng);
void finalize_sampled_star(int i, double M_drawn);
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
void recompute_resolvedism_fuv_luminosities(void);
#endif
#endif
#if defined(GALSF_RESOLVEDISM_SAMPLE_IMF) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && (defined(RADTRANSFER) || defined(TREE_RAY_PI))
void resolvedism_update_ion_photon_energy(void);
extern double Resolvedism_Eion_eff_eV;
#endif
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
void resolvedism_load_stellar_tables(void);
void resolvedism_free_stellar_tables(void);
#endif
#ifdef GALSF_RESOLVEDISM_DUST
void resolvedism_dust_evolve(void);
void resolvedism_dust_seed_cell(int i);
void resolvedism_dust_clamp_cell(int i);
void resolvedism_dust_condensation(int sne_flag, double *metal_yields, double *dust_yields);
double resolvedism_dust_sn_destruction_frac(double rho_code, double E_sne_code, double mass_code);
#ifdef GALSF_RESOLVEDISM_DUST_SELFTEST
void resolvedism_dust_selftest(void);
#endif
#endif
void count_hot_phase(void);
void delete_node(int i);
void density(void);
void density_decouple(void);
void determine_interior(void);
int dissolvegas(void);
void do_box_wrapping(void);
#ifdef RANDOMIZE_GRAVTREE_PERIODIC
void domain_apply_random_shift(void);
#endif
double enclosed_mass(double R);
void energy_statistics(void);
void ensure_neighbours(void);

void output_log_messages(void);
void ewald_corr(double dx, double dy, double dz, double *fper);
void ewald_force(int ii, int jj, int kk, double x[3], double force[3]);
void ewald_force_ni(int iii, int jjj, int kkk, double x[3], double force[3]);
void ewald_init(void);
#ifdef GRAVITY_PERIODIC_XY
void ewald_xy_update(void);
void ewald_xy_corr(const double dr[3], double acc[3], double *pot);
void ewald_xy_exact(double dx, double dy, double dz, double s, double Lx, double Ly, double out[4]);
#endif
double ewald_psi(double x[3]);
double ewald_pot_corr(double dx, double dy, double dz);
int find_ancestor(int i);
integertime find_next_outputtime(integertime time);
void find_next_time(void);
integertime find_next_time_walk(int node);
void free_memory(void);
void advance_and_find_timesteps(void);
integertime get_timestep(int p, double *a, int flag);
double return_timestep_dilation_factor(int i, int mode, struct particle_data *pp = P);
double timestep_dilation_factor(int i, int mode, struct particle_data *pp = P);
double unit_integertime_in_physical(int i, struct particle_data *pp = P);
double get_physical_timestep_from_timebin(int bin, int i, struct particle_data *pp = P);
double get_particle_timestep_in_physical(int i, struct particle_data *pp = P);
double get_particle_feedback_timestep_in_physical(int i, struct particle_data *pp = P);

void determine_PMinterior(void);
void gravity_tree(void);
void hydro_force(void);
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
void pairflux_begin_hydro_pass(void);
void pairflux_end_hydro_pass(void);
long long pairflux_restart_count(void);
void *pairflux_restart_buffer(long long n_read);
size_t pairflux_record_size(void);
void pairflux_note_rearrange(void);
void pairflux_note_kick_floor(double de);
void pairflux_mark_closing_kick_expected(void);
void pairflux_record_add(int r, int r_active, int crossbin, int e_task, int e_index, long long S_e, long long ti_e, Vec3<double> mom, double egy, Vec3<double> B, Vec3<double> Bded);
void pairflux_after_closing_kick(void);
void pairflux_after_opening_kick(void);
void pairflux_wake_kick_correction(int i, double dt_wake, int to_pred);
#endif
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
void print_gas_conserved_totals(void);
void test_kick_energy_split_add(int gas, double hydro, double floor_e, double total);
void test_impulse_energy_add(double de);
void test_count_mhd_limiters(int phicorr_renormalised, int closure_not_one);
void test_powell_work_add(Vec3<double> dmom, double degy);
#endif
#ifdef TEST_PAIRFLUX_ADD_MASS_AND_WAKE
void test_pairflux_add_mass_and_wake(void);
#endif
void init(void);
void do_the_cooling_for_particle(int i, struct particle_data *pp, struct gas_cell_data *cell);
double GetCoolingTime(double u_old, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
double GetNetCoolingRate(double u_old, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
double get_equilibrium_dust_temperature_estimate(int i, double shielding_factor_for_exgalbg, double T, struct particle_data *pp, struct gas_cell_data *cell);
double gas_dust_heating_coeff(int i, double T, double Tdust, struct particle_data *pp, struct gas_cell_data *cell);
double rt_eqm_dust_temp(int i, double T, double dust_absorption_rate, struct particle_data *pp, struct gas_cell_data *cell);
double dust_dEdt(int i, double T, double Tdust, double dust_absorption_rate, double fdustmet_init, struct particle_data *pp, struct gas_cell_data *cell);
double return_electron_fraction_from_heavy_ions(int target, double temperature, double density_cgs, double n_elec_HHe, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat return_electron_fraction_from_Cplus(int target, MyFloat temp, MyFloat x_elec, MyFloat shieldfac, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat return_electron_fraction_from_Oplus(int target, MyFloat nHp, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat return_electron_fraction_from_molecular_ions(int target, MyFloat temp, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat return_electron_fraction_from_alkali(int i, MyFloat temp, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat get_FUV_G0(int i, MyFloat shieldfac, int mode, struct particle_data *pp, struct gas_cell_data *cell);
/* electron-source terms that do not depend on the electron fraction being iterated in find_abundances_and_rates:
   evaluated once per call (simple_chem_prepare) and read back inside the fixed-point loop */
struct simple_chem_consts {
    MyFloat ne_prefac, G0_sqrtT;                       /* grain_charge_psi: ne = ne_prefac*x_e; psi = G0_sqrtT/ne + 50 */
    MyFloat kgr_prefac, kgr_C1, kgr_C2, kgr_C3_powT, kgr_psi_exp; /* alpha_recomb_grain for C+ with its T-only factors folded in */
    MyFloat ion_rate_C, k_rr_dr, k_cplus_H2_nH2, nHcgs, ZC_fac; /* f_Cplus pieces */
    MyFloat xe_alkali, xe_molions;                     /* T-only electron sources */
};
void simple_chem_prepare(int i, MyFloat temp, MyFloat shieldfac, struct simple_chem_consts *c, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat return_electron_fraction_from_Cplus_hoisted(int i, MyFloat x_elec, const struct simple_chem_consts *c);
#ifdef COOLING_ITERATION_COUNTERS
#define COOL_ITER_NCOUNTERS 8
extern long long CoolIterCount[COOL_ITER_NCOUNTERS]; /* 0 cells cooled, 1 CoolingRateFromU evals, 2 convert_u_to_temp calls, 3 its iterations, 4 find_abundances calls, 5 n_e iterations, 6 rt_ir_lambdadust calls, 7 dust_dE_cooling evals */
#define COOL_ITER_COUNT(k) {_Pragma("omp atomic") CoolIterCount[k]++;}
#else
#define COOL_ITER_COUNT(k) {}
#endif
MyFloat f_Cplus(int i, MyFloat temp, MyFloat x_elec, MyFloat shieldfac, struct particle_data *pp, struct gas_cell_data *cell); 
MyFloat f_Oplus(MyFloat nHp);
MyFloat f_CO(int i, MyFloat temp, MyFloat x_elec, MyFloat shieldfac, MyFloat nHp, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat alpha_recomb_grain(int i, MyFloat temp, MyFloat x_slec, MyFloat shieldfac, const char *ion_name, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat grain_charge_psi(int i, MyFloat temp, MyFloat x_elec, MyFloat shieldfac, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat total_ionization_rate_C(int i, MyFloat shieldfac, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat cosmic_ray_ionization_rate_C(int i, struct particle_data *pp, struct gas_cell_data *cell);
MyFloat photoionization_rate_C(int i, MyFloat shieldfac, struct particle_data *pp, struct gas_cell_data *cell);
int ion_name_to_index(const char *ion_name, struct gas_cell_data *cell);
double get_starformation_rate(int i, int mode);
void update_internalenergy_for_galsf_effective_eos(int i, double tcool, double tsfr, double cloudmass_fraction, double rateOfSF);
void init_clouds(void);
void integrate_sfr(void);
void insert_node(int i);
int mark_targets(void);
size_t my_fwrite(void *ptr, size_t size, size_t nmemb, FILE * stream);
size_t my_fread(void *ptr, size_t size, size_t nmemb, FILE * stream);
void mpi_printf(const char *fmt, ...);
void open_outputfiles(void);
#if defined(SINGLE_STAR_FB_SNE) && defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
void open_sn_details_log(void);
#endif
void write_outputfiles_header(void);
void peano_hilbert_order(void);
double pot_integrand(double xx);
void predict(double time);
void predict_collisionless_only(double time);
void prepare_decouple(void);
void read_ic(char *fname);
int read_outputlist(char *fname);
void read_parameter_file(char *fname);
void rearrange_particle_sequence(int tree_rebuilt_before_next_walk = 0);
void swap_treewalk_pointers(int i, int j);
void force_validate_tree_links(const char *tag);
void tree_edit_note_local(int root);
void tree_edit_note_slot(int i);
void tree_edit_note_global(void);
void force_tree_check_walkable(const char *tag);
int domain_any_local_particle_escaped(void);
int domain_particle_outside_extent(int i);
int domain_extent_outgrown(void);
#ifdef TREE_INTEGRITY_AUDITS
void force_tree_full_audit(int audit_moments, const char *tag);
#endif
void remove_particle_from_tree(int i);
void reorder_gas(void);
void reorder_particles(void);
void restart(int modus);
void run(void);
void savepositions(int num);
void savepositions_ioformat1(int num);
double my_second(void);
void set_softenings(void);
void set_units(void);
void setup_smoothinglengths(void);
void apply_special_boundary_conditions(int i, double mass_for_dp, int mode, integertime ti_target);

void minimum_large_ints(int n, long long *src, long long *res);
void sumup_large_ints(int n, int *src, long long *res);
void sumup_longs(int n, long long *src, long long *res);

void statistics(void);
double timediff(double t0, double t1);
void veldisp(void);
void veldisp_ensure_neighbours(int mode);
int binarySearch(const double * arr, const double x, const int l, const int r, const int total);

double get_gravkick_factor(integertime time0, integertime time1, int i, int mode);
double drift_integ(double a, void *param);
double gravkick_integ(double a, void *param);
double growthfactor_integ(double a, void *param);
void init_drift_table(void);
double get_drift_factor(integertime time0, integertime time1, int i, int mode);
double measure_time(void);
double report_time(void);

/* on some DEC Alphas, the correct prototype for pow() is missing,
   even when math.h is included ! */

double pow(double, double);


void long_range_init(void);
void long_range_force(void);
void pm_init_periodic(void);
void pmforce_periodic(int mode, int *typelist);
void pm_init_regionsize(void);
void pm_init_nonperiodic(void);
int pmforce_nonperiodic(int grnr);

int pmpotential_nonperiodic(int grnr);
void pmpotential_periodic(void);

void readjust_timebase(double TimeMax_old, double TimeMax_new);

double enclosed_mass(double R);
void pm_setup_nonperiodic_kernel(void);


#if defined(RADTRANSFER) || defined(RT_USE_GRAVTREE)
#ifdef CHIMES_STELLAR_FLUXES
double chimes_G0_luminosity(double stellar_age, double stellar_mass);
double chimes_ion_luminosity(double stellar_age, double stellar_mass);
int rt_get_source_luminosity_chimes(int i, int mode, double *lum, double *chimes_lum_G0, double *chimes_lum_ion, struct particle_data *pp, struct gas_cell_data *cell);
#endif
int rt_get_source_luminosity(int i, int mode, double *lum, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef RT_LTE_GREY
double rt_lte_gas_temperature(double u, double rho);
double rt_lte_kappa(int which, double rho, double T);
double rt_lte_exchange(int i, double E, double dt, int mode, struct gas_cell_data *cell);
void rt_lte_ledger_report(void);
#endif
int rt_get_donation_target_bin(int bin);
int rt_get_lum_band_stellarpopulation(int i, int mode, double *lum, struct particle_data *pp, struct gas_cell_data *cell);
int rt_get_lum_band_agn(int i, int mode, double *lum, struct particle_data *pp, struct gas_cell_data *cell);
int rt_get_lum_band_singlestar(int i, int mode, double *lum, struct particle_data *pp, struct gas_cell_data *cell);
#if (defined(GALSF_RESOLVEDISM_STELLAR_TABLES) || defined(GALSF_RESOLVEDISM_G0_VARIABLE)) && (defined(RADTRANSFER) || defined(RT_USE_GRAVTREE))
int rt_get_lum_band_resolvedism(int i, int mode, double *lum, struct particle_data *pp, struct gas_cell_data *cell);
#endif
void rt_define_effective_frequencies_in_bands(void);
double blackbody_lum_frac(double E_lower, double E_upper, double T_eff);
double stellar_lum_in_band(int i, double E_lower, double E_upper, struct particle_data *pp, struct gas_cell_data *cell);
double rt_irband_egydensity_in_band(int i, double E_lower, double E_upper, struct gas_cell_data *cell);
double rt_kappa(int j, int k_freq, struct particle_data *pp, struct gas_cell_data *cell);
int check_if_absorbed_photons_can_be_reemitted_into_same_band(int kfreq);
double rt_absorb_frac_albedo(int j, int k_freq, struct particle_data *pp, struct gas_cell_data *cell);
double rt_absorption_rate(int i, int k_freq, struct particle_data *pp, struct gas_cell_data *cell);
double rt_diffusion_coefficient(int i, int k_freq, struct gas_cell_data *cell);
void rt_eddington_update_calculation(int j, struct gas_cell_data *cell);
#ifdef RT_CONSERVATIVE_EXCHANGE
void rt_exchange_bookings_begin(void); /* exchanges booked for a neighbour during a flux pass are applied after it, in a fixed order */
void rt_exchange_book(int j, const Vec3<MyDouble>& key, const double *dE);
void rt_exchange_book(int j, const MyDouble *key, const double *dE);
void rt_exchange_apply_bookings(void);
#endif
void rt_update_driftkick(int i, double dt_entr, int mode, struct particle_data *pp, struct gas_cell_data *cell);
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
void rt_diag_ir_double_count_report(void);
enum {RT_DIAG_ABSORBED, RT_DIAG_DONATED_IN, RT_DIAG_IR_GAS_SHARE, RT_DIAG_COOLING_TO_BAND, RT_DIAG_INJECTED, RT_DIAG_KICK_SOURCE, RT_DIAG_NCHAN, RT_DIAG_COOL_GAS, RT_DIAG_COOL_OFFERED};
void rt_diag_add(int channel, int k, double de);
/* scalar tallies written to rt_cool_diag.txt; names in rt_diag_sc_names (rt_utilities.cc), same order */
enum {RT_DIAG_SC_DEU, RT_DIAG_SC_Q, RT_DIAG_SC_DTIE, RT_DIAG_SC_DTIE_CODE, RT_DIAG_SC_THICK, RT_DIAG_SC_MOL, RT_DIAG_SC_MOL_HEAT,
      RT_DIAG_SC_DUST, RT_DIAG_SC_METAL, RT_DIAG_SC_HHE, RT_DIAG_SC_COMPTON, RT_DIAG_SC_CR, RT_DIAG_SC_PE, RT_DIAG_SC_ION_HEAT,
      RT_DIAG_SC_HEAT, RT_DIAG_SC_LAMBDA, RT_DIAG_SC_ROUTED_GAS, RT_DIAG_SC_UNROUTED, RT_DIAG_SC_OFFER_NUV, RT_DIAG_SC_OFFER_IR,
      RT_DIAG_SC_RET_NUV, RT_DIAG_SC_RET_IR, RT_DIAG_SC_CLIP_MAX_10UM, RT_DIAG_SC_CLIP_MAX_DEU, RT_DIAG_SC_CLIP_MAX_ZERO,
      RT_DIAG_SC_CLIP_MIN_099E, RT_DIAG_SC_CLIP_MIN_DEU, RT_DIAG_SC_CLIP_MIN_ZERO, RT_DIAG_SC_DEU_WORK, RT_DIAG_SC_DEU_RADABS,
      RT_DIAG_SC_N_TOUSE_POS, RT_DIAG_SC_N_COOL, RT_DIAG_SC_DC_ABS_IR, RT_DIAG_SC_DC_ABS_NONIR, RT_DIAG_SC_DC_EMIT, RT_DIAG_SC_DC_COUPLE,
      RT_DIAG_SC_DK_REEMIT, RT_DIAG_SC_DK_EMIT_IMPLIED, RT_DIAG_SC_DK_COUPLE_IMPLIED, RT_DIAG_SC_M_COOL, RT_DIAG_SC_MT_GAS,
      RT_DIAG_SC_MT_DUST_COOL, RT_DIAG_SC_MT_RAD, RT_DIAG_SC_M_KICK, RT_DIAG_SC_MT_DUST_KICK, RT_DIAG_SC_MT_GAS_KICK, RT_DIAG_SC_KICK_DU,
      RT_DIAG_SC_KICK_DERAD, RT_DIAG_SC_DTIE_DISCARD, RT_DIAG_SC_DEPOSIT_K1, RT_DIAG_SC_DEPOSIT_K2, RT_DIAG_SC_IR_EXCHANGE, RT_DIAG_NSC};
void rt_diag_sc(int idx, double v);
extern int rt_diag_kick_mode; /* do_the_kick's mode: 0 = opening half-kick, 1 = closing */
/* terms of the most recent CoolingRate call for a cell, erg cm^3 s^-1 (lambda-type: positive = gas cooling); after DoCooling
   this is the converged-u call. dc_*: the dust balance of rt_ir_lambdadust at its final Tdust, in band energy units */
struct rt_diag_cool_terms {double mol, dust, metal, hhe, compton, neb, pelec, h_ion, h_cr, heat, lambda, q_pre, q_post, dtie, fcorr,
    dc_abs_ir, dc_abs_nonir, dc_emit, dc_couple;};
extern thread_local struct rt_diag_cool_terms rt_diag_cr;
#endif
#endif
#ifdef RT_SOURCE_INJECTION
void rt_source_injection(void);
#endif
MyFloat dust_planck_mean_opacity(MyFloat Trad, MyFloat Tdust);
double dust_opacity_zone_clip(double Tdust, double Ttarget);

#ifdef TRANSPORT_SUBCYCLE
void transport_subcycle_build_cache(void);
void transport_subcycle_pack_state(void);
void transport_subcycle_unpack_state(void);
void transport_subcycle_exchange_fluxes(void);
void transport_subcycle_kick(void);
void transport_subcycle_halo_exchange(void);
void transport_subcycle_free_cache(void);
#endif

#ifdef RADTRANSFER
void rt_set_simple_inits(int RestartFlag);
#if defined(RT_EVOLVE_INTENSITIES)
void rt_init_intensity_directions(void);
#endif
void rt_get_lum_gas(int target, double *je, struct particle_data *pp, struct gas_cell_data *cell);
#ifdef RT_OPEN_BOX_BOUNDARY
void rt_open_boundary_tally(int k, double de_out, double de_in);
void rt_open_boundary_report(void);
#endif
#ifdef RT_ISRF_BACKGROUND
void rt_apply_boundary_conditions(int i, struct particle_data *pp, struct gas_cell_data *cell);
void get_background_isrf_urad(int i, double *urad);
double background_isrf_cmb_Teff(void);
#endif
double slab_averaging_function(double x);

#ifdef RT_DIFFUSION_CG
void rt_diffusion_cg_solve(void);
#endif

#ifdef RT_CHEM_PHOTOION
/* rt_return_photon_number_density is now cell[i].rt_photon_number_density(k) */
double rt_photoion_chem_return_temperature(int i, double internal_energy);
void rt_update_chemistry(void);
void rt_get_sigma(void);
void rt_write_chemistry_stats(void);
#endif

#endif
double rt_kappa_adaptive_IR_band(int i, double T_dust, double Trad, int do_emission_absorption_scattering_opacity, int dust_or_gas_opacity_only_flag, struct particle_data *pp, struct gas_cell_data *cell);


void find_block(char *label,FILE *fd);


#if defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)
#ifdef PMGRID
void pmtidaltensor_periodic_diff(void);
int pmtidaltensor_nonperiodic_diff(int grnr);
void pmtidaltensor_periodic_fourier(int component);
int pmtidaltensor_nonperiodic_fourier(int component, int grnr);
#endif
#endif

int ags_gravity_kernel_shared_BITFLAG(short int particle_type_primary);
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
void ags_setup_smoothinglengths(void);
void ags_density(void);
int ags_density_isactive(int i);
double ags_return_maxsoft(int i);
double ags_return_minsoft(int i);
void AGSForce_calc(void);
#endif

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
void advect_mesh_point(int i, double dt);
double calculate_face_area_for_cartesian_mesh(const Vec3<double>& dp, double rinv, double l_side, Vec3<double>& Face_Area_Vec);
#endif



void hydro_gradient_calc(void);
int GasGrad_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int gradient_iteration);
void construct_gradient(Vec3<MyDouble>& grad, int i);
#ifdef MHD_MODIFIED_GRADIENT
void mg_gradient_correction_calc(void);
#endif
inline void construct_gradient(double *grad, int i) { Vec3<MyDouble> v{grad[0],grad[1],grad[2]}; construct_gradient(v,i); grad[0]=v[0]; grad[1]=v[1]; grad[2]=v[2]; }
void local_slopelimiter(double *grad, double valmax, double valmin, double alim, double h, double shoot_tol, int pos_preserve, double d_max, double val_cen);
inline void local_slopelimiter(Vec3<double>& grad, double valmax, double valmin, double alim, double h, double shoot_tol, int pos_preserve, double d_max, double val_cen) { local_slopelimiter(grad.data, valmax, valmin, alim, h, shoot_tol, pos_preserve, d_max, val_cen); }
/* for gradients stored in float (PRECISION_DIET): widen, operate in double, narrow on store. The exact-match
   double overloads above win otherwise, so default builds never enter these. */
template<typename T> inline void construct_gradient(Vec3<T>& grad, int i) { Vec3<MyDouble> v; v = grad; construct_gradient(v, i); grad = v; }
template<typename T> inline void local_slopelimiter(Vec3<T>& grad, double valmax, double valmin, double alim, double h, double shoot_tol, int pos_preserve, double d_max, double val_cen)
    { Vec3<double> v; v = grad; local_slopelimiter(v.data, valmax, valmin, alim, h, shoot_tol, pos_preserve, d_max, val_cen); grad = v; }

#ifdef TURB_DIFF_DYNAMIC
void dynamic_diff_vel_calc(void);
void dynamic_diff_calc(void);
int DynamicDiff_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int dynamic_iteration);
void *DynamicDiff_evaluate_primary(void *p, int dynamic_iteration);
void *DynamicDiff_evaluate_secondary(void *p, int dynamic_iteration);
#endif

#ifdef PARTICLE_EXCISION
void apply_excision();
#endif

#ifdef DM_SIDM
double prob_of_interaction(double mass, double r, double h_si, Vec3<double>&  dV, double dt);
double g_geo(double r);
void calculate_interact_kick(Vec3<double>& dV, Vec3<double>& kick, double m, uint64_t rng_key, uint64_t rng_counter_base);
void init_geofactor_table(void);
double geofactor_integ(double x, void * params);
double geofactor_angle_integ(double u, void * params);
void init_self_interactions();
#ifdef GRAIN_COLLISIONS
double return_grain_cross_section_per_unit_mass(int i);
double prob_of_grain_interaction(double cx_per_unitmass, double mass, double r, double h_si, Vec3<double>& dV, double dt, int j_ngb);
#endif
#endif

#if (SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM_SPECIALBOUNDARIES >= 4)
void special_rt_feedback_injection(void);
#endif

#ifdef CBE_INTEGRATOR
void do_cbe_initialization(void);
void do_cbe_drift_kick(int i, double dt);
double do_cbe_flux_computation(double moments[CBE_INTEGRATOR_NMOMENTS], double vface_dot_A, double vface[3], double Area[3],
                               double moments_ngb[CBE_INTEGRATOR_NMOMENTS], double fluxes[CBE_INTEGRATOR_NMOMENTS]);
void do_postgravity_cbe_calcs(int i);
#endif

#if defined(AGS_FACE_CALCULATION_IS_ACTIVE)
double do_cbe_nvt_inversion_for_faces(int i);
#endif

#ifdef DM_FUZZY
void do_dm_fuzzy_initialization(void);
void do_dm_fuzzy_drift_kick(int pindex, double dt_entr, int mode);
void DMGrad_gradient_calc(void);
void do_dm_fuzzy_flux_computation(double HLLwt, double dt, double prev_a, Vec3<double>& dv,
                                  double GradRho_L[3], double GradRho_R[3],
                                  double GradRho2_L[3][3], double GradRho2_R[3][3],
                                  double rho_L, double rho_R, double dv_Right_minus_Left,
                                  Vec3<double>& Area, Vec3<double>& fluxes, double AGS_Numerical_QuantumPotential_L, double AGS_Numerical_QuantumPotential_R, double *dt_egy_Numerical_QuantumPotential);
void do_dm_fuzzy_flux_computation_old(double HLLwt, double dt, double m0, double prev_a, Vec3<double>& dp, Vec3<double>& dv,
                                  double GradRho_L[3], double GradRho_R[3],
                                  double GradRho2_L[3][3], double GradRho2_R[3][3],
                                  double rho_L, double rho_R, double dv_Right_minus_Left,
                                  Vec3<double>& Area, Vec3<double>& fluxes, double AGS_Numerical_QuantumPotential, double *dt_egy_Numerical_QuantumPotential);
void dm_fuzzy_reconstruct_and_slopelimit_sub(double *u_R_f, double *u_L_f, double q_R, const Vec3<double>& dq_R_0, double q_L, const Vec3<double>& dq_L_0, const Vec3<double>& dx);
void dm_fuzzy_reconstruct_and_slopelimit(double *u_R, double du_R[3], double *u_L, double du_L[3],
                                         double q_R, Vec3<double> dq_R, const Mat3<double>& d2q_R,
                                         double q_L, Vec3<double> dq_L, const Mat3<double>& d2q_L,
                                         const Vec3<double>& dx);
#endif



#ifdef ENERGY_BUDGET_DIAGNOSTIC
/* Total gas energy at full synchronization; see energy_budget_sync_report() in run.cc. The
   per-phase breakdown this once accompanied lives on branch diag/energy-budget-phases. */
void energy_budget_sync_report(void);
#define EB_SYNC_REPORT() energy_budget_sync_report()
void energy_budget_wakeup_placement_report(void);
#if defined(GALSF_FB_MECHANICAL) && !defined(GALSF_USE_SNE_ONELOOP_SCHEME)
double energy_budget_mechfb_injected_local(void); /* gas energy deposited by mechanical feedback on this rank, cumulative */
#endif
#ifdef EVALPOTENTIAL
/* Kinetic+gravitational energy over all types at full synchronization -- the conserved quantity
   for a collisionless self-gravitating run, which the gas-only report above cannot see. */
void energy_budget_gravity_report(void);
#define EB_GRAV_REPORT() energy_budget_gravity_report()
#else
#define EB_GRAV_REPORT()
#endif
#else
#define EB_SYNC_REPORT()
#define EB_GRAV_REPORT()
#endif

#ifdef METALS
/*! hydrogen mass fraction of particle i for the compiled metallicity layout */
#define HAVE_PARTICLE_HYDROGEN_MASSFRAC
static inline double particle_hydrogen_massfrac(int i)
{
#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
    return P[i].Metallicity[MET_OF(ELEM_H)];
#elif (NUM_LIVE_SPECIES_FOR_COOLTABLES >= 10)
    return 1. - P[i].Metallicity[0] - P[i].Metallicity[1];
#else
    return HYDROGEN_MASSFRAC;
#endif
}
#endif

#if defined(STELLA_WRITE_STAR_BIRTH_RECORDS) || defined(STELLA_ORIGIN_LABELS_THROUGH_STARS)
#include "../galaxy_sf/baryon_cycle.h"
#endif
