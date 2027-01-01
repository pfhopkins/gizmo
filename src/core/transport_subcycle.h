/* transport_subcycle.h - data structures and declarations for transport subcycling
 *
 * When TRANSPORT_SUBCYCLE is enabled, RT and/or CR transport can take multiple smaller
 * sub-steps per hydro step. Each sub-step does a full MPI-aware flux exchange
 * (code_block_xchange pattern) to correctly handle cross-domain interactions.
 *
 * Written by Mike Grudic for GIZMO.
 */

#ifndef TRANSPORT_SUBCYCLE_H
#define TRANSPORT_SUBCYCLE_H

#ifdef TRANSPORT_SUBCYCLE

/* function declarations */
void transport_subcycle_exchange_fluxes(int transport_sub);  /* recompute the RT + CR transport rates for sub-step transport_sub */
void transport_subcycle_kick(int transport_sub);
void transport_subcycle_prepare_topology(void); /* build active list + ghost pool + shared CSR just before the subcycle loop (run.cc) */
void transport_subcycle_invalidate_kept_topology(void); /* collective fast-miss after rank-uniform particle-sequence mutation (run.cc) */
void transport_subcycle_setup_poll(const char *poll_site); /* collective stop poll fused with sub-step cache admission vote (run.cc) */
extern "C" void tsub_hbm_mirror_invalidate(void);
extern "C" void tsub_hbm_mirror_mark_dirty(int index);
extern "C" void tsub_hbm_mirror_mark_dirty_list(const int *indices, int count);
extern "C" int  tsub_hbm_mirror_is_valid(void);
bool transport_subcycle_require_host_rows(void);
bool transport_subcycle_rows_sorted_on_device(void);
int64_t transport_subcycle_prefix_pairs(int n_rows);
int transport_subcycle_level_row_bounds(int *bounds_out, int max_bounds, int n_rows_limit);
int transport_subcycle_round_step(void);        /* the sub-step loop advances by this (> 1 only with per-cell levels, where the skipped sub-steps update no cell on any rank) */

/* the number of sub-steps of length <= tdt that a step dt_hydro needs, at most n_cap (1 if tdt is unset or >= dt_hydro) */
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif
static KOKKOS_INLINE_FUNCTION int transport_subcycle_need(double dt_hydro, double tdt, int n_cap)
{
    if(!(tdt > 0) || tdt >= dt_hydro) {return 1;}
    const double need = ceil(dt_hydro / tdt);
    return (need < (double)n_cap) ? (int)need : n_cap;
}

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
/* Integer half-life EMA update for CellP[].LastSubcycleWork (0..254 = smoothed n_eff - 1, 0xFF = unset).
 * Moves by half the absolute gap rounded up toward obs so every constant integer target is reached exactly. */
static KOKKOS_INLINE_FUNCTION unsigned char transport_subcycle_ema_update(unsigned char prev, int obs)
{
    const int c = (obs <= 0) ? 0 : (obs > 254 ? 254 : obs);
    if(prev == (unsigned char) 0xFF) {return (unsigned char) c;}
    const int p = (int) prev;
    if(c == p) {return prev;}
    if(c > p)  {return (unsigned char)(p + ((c - p + 1) >> 1));}
    return (unsigned char)(p - ((p - c + 1) >> 1));
}
#endif
#ifdef TRANSPORT_SUBCYCLE_REFRESHES_GRADIENTS
struct transport_grad_pair_weight;
void hydro_transport_gradients_refresh(int n_rows, int transport_sub,
                                       struct transport_grad_pair_weight *grad_weights,
                                       int64_t grad_weight_pairs,
                                       int run_on_host = 0);   /* the transported-field gradients of the first n_rows rows of the sub-steps' active gas, from the current values (hydro/gradients_loop.cc) */
bool transport_gradients_evaluate_gpu_slice(
    struct particle_data *P_host, struct gas_cell_data *CellP_host,
    int num_total, int num_active_full, int64_t csr_total_pairs,
    int n_slice, const int *d_row_map,
    int transport_sub, struct transport_grad_pair_weight *grad_weights, int64_t grad_weight_pairs);
int transport_substep_cr_inplace_get_export_split(int n_rows, const int *expected_active_d,
                                                  const int **exp_rows_out,
                                                  int *n_exp_out, const int **int_rows_out,
                                                  int *n_int_out);
void hydro_transport_gradients_release(void);   /* free its row scratch after the last sub-step */
#endif

#endif // TRANSPORT_SUBCYCLE
#endif // TRANSPORT_SUBCYCLE_H
