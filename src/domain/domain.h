#pragma once
#ifndef ALLVARS_H
#include "../declarations/allvars.h"
#endif


void domain_findSplit_work_balanced(int ncpu, int ndomain);
void domain_findSplit_load_balanced(int ncpu, int ndomain);
int domain_sort_loadorigin(const void *a, const void *b);
int domain_sort_segments(const void *a, const void *b);
void domain_assign_load_or_work_balanced(int mode, int multipledomains);
void domain_allocate(void);
int domain_check_memory_bound(int multipledomains);
int domain_initial_particle_capacity(void);
int domain_compare_key(const void *a, const void *b);
int domain_compare_key(const void *a, const void *b);
int domain_compare_toplist(const void *a, const void *b);
int domain_countToGo(size_t nlimit, bool precounted_togo = false, int *post_capacity_checked_out = nullptr);
void domain_Decomposition(int UseAllTimeBins, int SaveKeys, int do_particle_mergesplit_key, int allow_peano_order_cadence,
                          bool prefer_host_rearrange = false, bool preserve_work_history = false);
void domain_Decomposition_light(int UseAllTimeBins, int do_particle_mergesplit_key, bool preserve_work_history = false);
int  domain_light_last_skipped_migration(void);
void domain_light_clear_skipped_migration(void);
int domain_decompose(void);
int domain_segments_per_rank_for_particles(long long total_particles, int *lowered_by_leaf_request);
int domain_determineTopTree(void);
void domain_findExtent(void);
#ifdef RANDOMIZE_GRAVTREE_PERIODIC
void domain_apply_random_shift(void);
#endif
void domain_exchange(void);
void domain_findSplit(int cpustart, int ncpu, int first, int last);
void domain_findSplit_balanced(int cpustart, int ncpu, int first, int last);
void domain_free(void);
void domain_shiftSplit(void);
void domain_sumCost(void);
void domain_sumCost_ex(int skip_walk_toptree);
void domain_update_adaptive_weights(void);
#if (DOMAIN_TIMEBINS == 1)
void domain_init_timebin_costs(void);
#endif
int domain_topsplit(int node, peanokey startkey);
int domain_topsplit_local(int node, peanokey startkey, int mode);
int domain_topsplit_special(void);
int domain_compare_key(const void *a, const void *b);
int domain_check_for_local_refine(int i, double countlimit, double costlimit);
void domain_free_trick(int segments_per_rank_while_parked);
void domain_allocate_trick(void);
int domain_recursively_combine_topTree(int start, int ncpu);
void domain_walktoptree(int no);
void mysort_domain(void *b, size_t n, size_t s);
