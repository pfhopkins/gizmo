/* KETJU function declarations; included at the end of core/proto.h */
#ifndef KETJU_PROTO_H
#define KETJU_PROTO_H
int ketju_register_params(char (*tag)[50], void **addr, int *id, int nt, int maxtags, int type_real, int type_int);
int ketju_param_default(const char *tag);
void ketju_check_params(void);
void ketju_init_particle(int i);
void kj_mstar_startup(void); /* at start-up on every task: the MSTAR commit in the run log; stops for an install without MPI */
void kj_mstar_release_device_state(void); /* before Kokkos ends */
void let_foreign_leaf_id_release(void); /* let_pack.cc */
void ketju_find_regions(void); /* the stars to be integrated together in the steps that start now */
void ketju_run_integration(void); /* end of do_first_halfstep_kick: the regions are integrated over their step */
void ketju_refresh_partner_copies(void); /* before the gravity call: the members of other tasks where the integration put them */
void let_ketju_refresh_foreign_leaf(MyIDType id, MyIDType child, const double pos[3], const double vel[3], double mass); /* let_pack.cc */
void ketju_record_tree_mass(void); /* end of compute_grav_accelerations: the masses the force used */
void ketju_set_end_velocities(void); /* start of do_second_halfstep_kick: members whose step ends take their end velocity */
void ketju_output_states(int before); /* around the write of a snapshot: members show their state at its time (1 before, 0 after) */
unsigned long long ketju_restart_io(void (*io)(void *, size_t, int), int modus); /* the saved start states of running regions */
size_t ketju_restart_bytes(void);
void ketju_halve_integer_times(void); /* the integer times of those states, when a restart with a larger TimeMax halves the timeline */
void ketju_save_rollback_state(void);
void ketju_restore_rollback_state(void);
#ifdef KETJU_TEST_MSTAR_PAIR
void ketju_test_mstar_pair(void);
#endif
#endif
