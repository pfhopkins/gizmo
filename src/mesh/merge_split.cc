#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include <sys/resource.h>
#include <unistd.h>
#include <signal.h>
#include <unordered_set>
#include <unordered_map>
#include "../system/eigen_symmetric.h"

#include "../declarations/allvars.h"
#include "../declarations/multifluid_helpers.h"
#include "../core/proto.h"
#include "../galaxy_sf/single_star_record.h"
#include "../declarations/gpu_rng.h"
#include "merge_split_functions.h"
#include "ghost_writeback.h"   /* ghost_get_num_local/num_ghosts */
#include "../core/wakeup_sidecar.h"
#include "../mesh/kernel.h"
#if defined(GALSF_ISMDUSTCHEM_MODEL)
/* update_ISMDustChemEvo_bin_number_and_slope + get_ISMDustChemEvo_bin_mass are
 * KOKKOS_INLINE_FUNCTION in this header (Chunk 1, 2026-05-26); no plain proto. */
#include "../solids/ism_dust_chemistry_functions.h"
#endif
#include "../mesh/gpu_neighbor_list.h" /* gizmo_mark_kernel_radius_dirty_* */
#include "../mesh/mode_b_local_walker.h" /* ModeBHostTreeView / MutableView for TreeRearrangeBatch */
#include "../mesh/ghost_exchange_functions.h" /* gx_pair_accept_wrap_and_test: the canonical pair accept */
#include "../system/gpu_particles_arena.h"
#include "../domain/gpu_domain.h"
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
#include "../sidm/cbe_integrator_functions.h"
#endif
#ifdef CBE_INTEGRATOR_RADIATION
#include "../radiation/rt_functions.h"
#endif

#include <vector>
#include <algorithm>
#include <set>
#include <array>
#include "../mesh/gpu_neighbor_list.h"
#include "../core/predict_functions.h" /* box_wrap_position_to_primary_image */

static Vec3<double> merged_position(int i, int j);
#include "../mesh/ghost_writeback.h"
#include "../gravity/gpu_pseudo_update.h" /* gpu_set_soa_nextnode / gpu_set_soa_sibling: keep SoA node thread coherent with the rearrange pointer fixups */
#include "../gravity/forcetree.h"         /* force_tree_swap_attachment_slots: the standing tree's attachment record */
#include "../gravity/let_data.h"          /* let_note_particle_slots_rearranged: invalidate cached LET bucket heads on slot move */
#include "../gravity/gpu_peano_walk.h"
#include "../gravity/gpu_gravity_tree.h"  /* gpu_gravity_tree_ensure_host_aos: the rearrange scan reads the local node links */
#include "../gravity/gpu_topology_build.h" /* gpu_topology_forget_nominal_lens: slot swaps invalidate standing refit snapshot */
#include "../mesh/source_reach_map.h"     /* its per-slot record follows the particles */
#ifdef GENERAL_RELATIVITY
#include "../gr/gr_kick_functions.h" /* gr_primitives_of_cell (the GR merge works on the conserved variables) */
#endif

/*! This file contains the operations needed for merging/splitting gas particles/cells on-the-fly in the simulations.
    If more complicated routines, etc. are to be added to determine when (and how) splitting/merging occurs, they should also be
    added here. The split routine should also be the template for spawning new gas particles (collisionless particles are spawned
    much more easily; for those, see the star formation routines). */
/*
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */


#ifdef SINK_WIND_SPAWN
#define MASS_THRESHOLD_FOR_WINDPROMO(i) (DMAX(5.*target_mass_for_wind_spawning(i),0.25*All.MaxMassForParticleSplit))
#ifndef SINK_SPAWN_MERGE_MAX_THERMAL_CONTRAST
#define SINK_SPAWN_MERGE_MAX_THERMAL_CONTRAST (1.0)
#endif
#ifndef MERGE_SPLIT_MAX_KINETIC_DISSIPATION_FRACTION
#define MERGE_SPLIT_MAX_KINETIC_DISSIPATION_FRACTION (0.5)
#endif
#if defined(GALSF_FB_MECHANICAL_SNE_SPAWN)
[[maybe_unused]] static bool is_type4_spawned_ejecta(int i)
{
    return P[i].Type == 0 && P[i].ID == All.SpawnedWindCellID && CellP[i].SpawnedEjectaOrigin == 1;
}
#endif
#if defined(SINK_SPAWN_MERGE_WHEN_AMBIENT) || (defined(GALSF_FB_MECHANICAL_SNE_SPAWN) && !defined(SINK_SPAWN_MERGE_ANY_NEIGHBOR) && !defined(SINK_SPAWN_NO_MERGE))
#define BUILD_SPAWN_AMBIENT_RETIREMENT
static bool apply_spawn_ambient_retirement(int i)
{
#ifdef SINK_SPAWN_MERGE_WHEN_AMBIENT
    return P[i].Type == 0 && P[i].ID == All.SpawnedWindCellID;
#else
    return is_type4_spawned_ejecta(i);
#endif
}
#endif
#if defined(MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION) || (defined(GALSF_FB_MECHANICAL_SNE_SPAWN) && !defined(MERGE_SPLIT_ALLOW_KINETIC_DISSIPATION) && !defined(SINK_SPAWN_NO_MERGE))
#define BUILD_SPAWN_KINETIC_RETIREMENT
static bool apply_spawn_kinetic_retirement(int i)
{
#ifdef MERGE_SPLIT_LIMIT_KINETIC_DISSIPATION
    return P[i].Type == 0 && P[i].ID == All.SpawnedWindCellID;
#else
    return is_type4_spawned_ejecta(i);
#endif
}
#endif
#ifdef BUILD_SPAWN_KINETIC_RETIREMENT
/*! Fraction of the energy involved in a candidate merger which is kinetic, KE_com/(KE_com+E_light).
    A merge conserves momentum but not energy: it thermalizes KE_com = (1/2)*mu*|dv|^2, which cooling
    then radiates away, so where that dominates the merge acts as an unresolved shock. Normalized to
    the thermal plus magnetic energy of the LIGHTER cell, the one destroyed; normalizing to the pair
    total would let the heavier target dominate and weaken the test by the mass ratio. */
static inline double merge_kinetic_dissipation_fraction(int i, int j)
{
    double mi = P[i].Mass, mj = P[j].Mass; if((mi <= 0) || (mj <= 0)) {return 0;}
    Vec3<MyDouble> dvel = P[i].Vel; dvel -= P[j].Vel;
    double ke_com = 0.5 * (mi*mj/(mi+mj)) * dvel.norm_sq() * All.cf_a2inv; /* physical; what the merge dissipates */
    if(!(ke_com > 0)) {return 0;}
    int l = (mi <= mj) ? i : j; double m_l = (mi <= mj) ? mi : mj; /* the lighter cell is the one destroyed */
    double vA_l = CellP[l].Alfven_speed(); /* zero without MAGNETIC */
    double e_light = m_l * (CellP[l].InternalEnergyPred + 0.5*vA_l*vA_l);
    if(!(e_light > 0)) {return 1;} /* nothing to compare against: purely kinetic */
    return ke_com / (ke_com + e_light);
}
#endif
#endif /* define a mass threshold for this model above which a 'hyper-element' has accreted enough to be treated as 'normal' */


/*! Here we can insert any desired criteria for particle mergers: by default, this will occur
    when particles fall below some minimum mass threshold */
int does_particle_need_to_be_merged(int i)
{
    auto starcluster_hook = [](int idx, struct particle_data *kp) -> int {
        (void)idx; (void)kp;
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
        return evaluate_starstar_merger_for_starcluster_eligibility(idx);
#else
        return 0;
#endif
    };
    auto wind_promo_hook = [](int idx, const struct particle_data *kp, const struct gas_cell_data *kc) -> int {
        (void)idx; (void)kp; (void)kc;
#ifdef SINK_WIND_SPAWN
        return (kp[idx].Mass >= MASS_THRESHOLD_FOR_WINDPROMO(idx) * target_mass_renormalization_factor_for_mergesplit_core(idx, 0, kp, kc)) ? 1 : 0;
#else
        return 0;
#endif
    };
    return does_particle_need_to_be_merged_core(i, P, CellP, starcluster_hook, wind_promo_hook);
}


/*! Here we can insert any desired criteria for particle splitting: by default, this will occur
    when particles become too massive, but it could also be done when KernelRadius gets very large, densities are high, etc */
int does_particle_need_to_be_split(int i)
{
    return does_particle_need_to_be_split_core(i, P, CellP);
}

/*! A multiplicative factor that determines the target mass of a particle for the (de)refinement routines; split_key tells you if this is for a split (1) or merge (0) */
double target_mass_renormalization_factor_for_mergesplit(int i, int split_key)
{
    return target_mass_renormalization_factor_for_mergesplit_core(i, split_key, P, CellP);
}


/*! This is the parent routine to actually determine if mergers/splits need to be performed, and if so, to do them
  modified by Takashi Okamoto (t.t.okamoto@gmail.com) on 20/6/2019
 */
/*!   -- this subroutine is not openmp parallelized at present, so there's not any issue about conflicts over shared memory. if you make it openmp, make sure you protect the writes to shared memory here! -- */
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
/* a star pair can merge only inside this many of the larger of their two softenings (evaluate_starstar_merger_for_starcluster_particle_pair) */
#define STARCLUSTER_MERGER_MAX_SEPARATION_IN_SOFTENINGS 1.
#endif
static std::vector<std::pair<int, int>> g_ms_last_splits;
static std::vector<int> g_ms_last_merge_survivors;
static int g_ms_last_merged_count = 0;
static int g_ms_last_split_count = 0;
static int g_ms_last_failed_splits = 0;
static int g_ms_last_overflow = 0;

int merge_split_last_zc_eligible(int max_ops)
{
    if(g_ms_last_overflow || g_ms_last_failed_splits > 0) {return 0;}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    if(g_ms_last_merged_count > 0) {return 0;}
#endif
#ifdef CHIMES
    if(g_ms_last_merged_count > 0 || g_ms_last_split_count > 0) {return 0;}
#endif
    if(g_ms_last_merged_count + g_ms_last_split_count > max_ops) {return 0;}
    if(!g_ms_last_splits.empty() || !g_ms_last_merge_survivors.empty()) {
        if(!Father || !force_tree_is_allocated()) {return 0;}
        if(gpu_domain_device_storage_active()) {
            try {
                std::vector<int> sp_parents;
                sp_parents.reserve(g_ms_last_splits.size());
                for(const auto &sp : g_ms_last_splits) {
                    if(sp.first < 0 || sp.first >= All.TreeParticleSlots
                       || sp.second < 0 || sp.second >= All.TreeParticleSlots) {return 0;}
                    sp_parents.push_back(sp.first);
                }
                const int rc = gpu_tree_check_and_insert_splits(
                    sp_parents.empty() ? NULL : sp_parents.data(), NULL, (int)sp_parents.size(),
                    g_ms_last_merge_survivors.empty() ? NULL : g_ms_last_merge_survivors.data(),
                    (int)g_ms_last_merge_survivors.size(), NULL, NULL, /*do_insert=*/0);
                return (rc == 1) ? 1 : 0;
            } catch(const std::bad_alloc &) {
                return 0;
            }
        }
        const int tbase = All.TreeNodeIndexBase;
        for(const auto &sp : g_ms_last_splits) {
            const int pi = sp.first, dj = sp.second;
            if(pi < 0 || pi >= All.TreeParticleSlots || dj < 0 || dj >= All.TreeParticleSlots) {return 0;}
            const int pf = Father[pi];
            if(pf < tbase || pf >= tbase + MaxNodes) {return 0;}
        }
        for(int jm : g_ms_last_merge_survivors) {
            if(jm < 0 || jm >= All.TreeParticleSlots) {return 0;}
            const int jf = Father[jm];
            if(jf < tbase || jf >= tbase + MaxNodes) {return 0;}
        }
    }
    return 1;
}

int merge_split_insert_splits_into_tree(std::vector<int> *split_parents_out,
                                        std::vector<int> *split_daughters_out,
                                        std::vector<int> *split_parent_nodes_out,
                                        std::vector<int> *dirty_parents_out)
{
    if(g_ms_last_splits.empty() && g_ms_last_merge_survivors.empty()) {return 1;}
    if(!Father || !Nextnode || !force_tree_is_allocated()) {return 0;}
    if(gpu_domain_device_storage_active()) {
        try {
            const size_t ns = g_ms_last_splits.size();
            const size_t nm = g_ms_last_merge_survivors.size();
            std::vector<int> sp_parents, sp_daughters, sp_nodes(ns, -1), ms_nodes(nm, -1);
            sp_parents.reserve(ns);
            sp_daughters.reserve(ns);
            for(const auto &sp : g_ms_last_splits) {
                sp_parents.push_back(sp.first);
                sp_daughters.push_back(sp.second);
            }
            const int rc = gpu_tree_check_and_insert_splits(
                ns > 0 ? sp_parents.data() : NULL,
                ns > 0 ? sp_daughters.data() : NULL,
                (int)ns,
                nm > 0 ? g_ms_last_merge_survivors.data() : NULL,
                (int)nm,
                ns > 0 ? sp_nodes.data() : NULL,
                nm > 0 ? ms_nodes.data() : NULL,
                /*do_insert=*/1);
            if(rc != 1) {
                if(rc < 0) {
                    TreeReconstructFlag = 1;
                    gpu_topology_forget_nominal_lens();
                    let_invalidate_direct_refresh();
                }
                return 0;
            }
            for(size_t i = 0; i < nm; ++i) {
                if(dirty_parents_out) {dirty_parents_out->push_back(ms_nodes[i]);}
            }
            for(size_t i = 0; i < ns; ++i) {
                if(split_parents_out) {split_parents_out->push_back(sp_parents[i]);}
                if(split_daughters_out) {split_daughters_out->push_back(sp_daughters[i]);}
                if(split_parent_nodes_out) {split_parent_nodes_out->push_back(sp_nodes[i]);}
                if(dirty_parents_out) {dirty_parents_out->push_back(sp_nodes[i]);}
                let_note_particle_slot_rearranged(sp_daughters[i], sp_nodes[i]);
            }
            return 1;
        } catch(const std::bad_alloc &) {
            return 0;
        }
    }
    const int tbase = All.TreeNodeIndexBase;
    try {
        for(int jm : g_ms_last_merge_survivors) {
            if(jm >= 0 && jm < All.TreeParticleSlots) {
                const int jf = Father[jm];
                if(jf < tbase || jf >= tbase + MaxNodes) {return 0;}
                if(dirty_parents_out) {dirty_parents_out->push_back(jf);}
            }
        }
        if(!g_ms_last_splits.empty()) {
            /* Link split daughters directly into Nextnode[]/Father[] with zero per-split
             * device launches: domain_light immediately runs either force_tree_try_refit_device()
             * (which recomputes all len/moments/hmax_per_type on GPU) or full force_treebuild(). */
            gpu_tree_note_nextnode_mutation();
            for(const auto &sp : g_ms_last_splits) {
                const int pi = sp.first, dj = sp.second;
                if(pi < 0 || pi >= All.TreeParticleSlots || dj < 0 || dj >= All.TreeParticleSlots) {return 0;}
                const int pf = Father[pi];
                if(pf < tbase || pf >= tbase + MaxNodes) {return 0;}
                if(split_parents_out) {split_parents_out->push_back(pi);}
                if(split_daughters_out) {split_daughters_out->push_back(dj);}
                if(split_parent_nodes_out) {split_parent_nodes_out->push_back(pf);}
                if(dirty_parents_out) {dirty_parents_out->push_back(pf);}
                const int old_next = Nextnode[pi];
                Nextnode[pi] = dj;
                Nextnode[dj] = old_next;
                Father[dj] = pf;
                let_note_particle_slot_rearranged(dj, pf);
            }
        }
    } catch(const std::bad_alloc &) {
        return 0;
    }
    return 1;
}

void merge_and_split_particles(void)
{
    g_ms_last_splits.clear();
    g_ms_last_merge_survivors.clear();
    g_ms_last_merged_count = 0;
    g_ms_last_split_count = 0;
    g_ms_last_failed_splits = 0;
    g_ms_last_overflow = 0;
    if(ghost_require_no_live_pool_for_layout_change("merge_and_split_particles")) {return;}
    struct flags_merg_split {
        int flag = 0; // 0 for nothing, -1 for clipping, 1 for merging, 2 for splitting, and 3 marked as merged
        int target_index = -1;
        double target_share = -1.0; // GR merge: the fraction of the volume of the merged cell inherited by its target (-1 if not computed)
    };
    std::unordered_map<int, flags_merg_split> ms_flags;
    auto ms_flag_of = [&](int idx) -> int {
        auto it = ms_flags.find(idx);
        return (it != ms_flags.end()) ? it->second.flag : 0;
    };

    int target_for_merger,dummy=0,numngb_inbox,startnode,i,j,n; double threshold_val;
    int n_particles_merged,n_particles_split,n_particles_gas_split;
    long long MPI_n_particles_merged,MPI_n_particles_split,MPI_n_particles_gas_split;   /* summed over ranks */
    (void)dummy; (void)numngb_inbox; (void)startnode; (void)n; /* may go unused on modern path */
    Gas_split=0; n_particles_merged=0; n_particles_split=0; n_particles_gas_split=0; MPI_n_particles_merged=0; MPI_n_particles_split=0; MPI_n_particles_gas_split=0;

    /* Indices flagged for a merge or a split, appended in the order the candidate
     * loop below visits them. The apply loop walks this instead of every local
     * particle: only a flagged index does any work there, and the flags can only be
     * set on candidates. */
    std::vector<int> ms_flagged;
    std::vector<double> ms_split_nearest_distance; /* per ms_flagged entry: distance to the nearest neighbour when a split was flagged */

    /* Modern path: prebuilt CSR neighbor list. Merges and splits rearrange local particles, so no ghost
     * pool is live here and the list holds local particles only: a neighbour owned by another task is
     * not seen (neither as a merge target nor in the split spacing).
     * Bitmask is OR of all merge/split-eligible types (gas + GALSF stars);
     * type-equality filter inside the per-source loop keeps semantics identical
     * to legacy ngb_treefind_variable_targeted with bitflag = 1<<P[i].Type. */
    {
        std::vector<int> ms_src_idx;
        std::vector<double> ms_src_radii;
        /* Which of the two criteria admitted each candidate, recorded where it is
         * first evaluated so the arbitration below can use the same answer instead
         * of asking again. Asking twice was not only wasted work. Where a minimum
         * time between refinements is enforced, the wait an element must clear is
         * randomised, so that elements do not all become eligible together on the
         * same periodicity; re-deriving it meant an element had to clear a freshly
         * drawn wait twice over, which skewed exactly the spread of first
         * activations that the randomisation exists to produce. One evaluation per
         * candidate per step is the intended behaviour. 1 = merge, 2 = split. */
        std::vector<unsigned char> ms_src_kind;
        ms_src_idx.reserve(64);
        ms_src_radii.reserve(64);
        ms_src_kind.reserve(64);

        int merge_split_types_mask = (1 << 0) /* gas */
#if defined(GALSF)
                                   | (1 << 4) /* stars (SF active) */
#endif
                                   ;

#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
        /* A star can only merge with a partner inside STARCLUSTER_MERGER_MAX_SEPARATION_IN_SOFTENINGS times the larger of the
           two softenings, so a star's candidates need be searched no further than that times the largest star softening
           anywhere: the pairs found and the partner chosen are the same as with the full kernel, the list far shorter in a
           dense cluster, where the kernel spans thousands of stars.
           Run unconditionally across ranks before any per-rank zero-candidate shortcut so the collective MPI_Allreduce matches. */
        double star_merger_search_radius = 0;
        if(!gizmo_gpu_merge_split_max_star_softening(&star_merger_search_radius)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max:star_merger_search_radius) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, NumPart))
#endif
            for(int ip = 0; ip < NumPart; ip++) {if(P[ip].Type == 4) {double eps = ForceSoftening_KernelRadius(ip); if(eps > star_merger_search_radius) {star_merger_search_radius = eps;}}}
        }
        MPI_Allreduce(MPI_IN_PLACE, &star_merger_search_radius, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        star_merger_search_radius *= STARCLUSTER_MERGER_MAX_SEPARATION_IN_SOFTENINGS * (1. + 1.e-6);   /* slack: the pair test, not the search, decides the boundary */
#endif

        int *gpu_cand_buf = NULL;
        int gpu_cand_n = 0;
        const int stop_pending = (gizmo_controlled_stop_local_reason() != NULL);
        const int gpu_compacted = (!stop_pending && NumPart > 0)
                                  ? gizmo_gpu_merge_split_collect_candidates(&gpu_cand_buf, &gpu_cand_n)
                                  : 0;
        const int skip_host_scan = (NumPart <= 0) || stop_pending || (gpu_compacted && gpu_cand_n == 0);
        if(!skip_host_scan) {
            std::vector<int> ms_active_host;
            const int *scan_ids = NULL;
            int ms_num_active = 0;
            if(gpu_compacted) {
                scan_ids = gpu_cand_buf;
                ms_num_active = gpu_cand_n;
            } else {
                /* Only an active element can be a candidate, so the candidates come from the active timebins'
                 * lists, which are intact here (this runs before the re-sequencing), not from a scan of every
                 * local element. The visit order is grouped by timebin; that changes which of several possible
                 * partners is claimed first, which carries no meaning here. */
                step_collect_active_bin_members(ms_active_host);
                scan_ids = ms_active_host.data();
                ms_num_active = (int) ms_active_host.size();
            }
#ifdef _OPENMP
            int ms_nthreads = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, ms_num_active) ? omp_get_max_threads() : 1;
#else
            int ms_nthreads = 1;
#endif
            if (ms_nthreads < 1) {ms_nthreads = 1;}
            std::vector<std::vector<int> > ms_idx_thread((size_t)ms_nthreads);
            std::vector<std::vector<double> > ms_rad_thread((size_t)ms_nthreads);
            std::vector<std::vector<unsigned char> > ms_kind_thread((size_t)ms_nthreads);
            /* One chunk per thread, sized explicitly: with a chunk size given, chunks go to
             * threads in order of thread number, so each thread takes one contiguous block
             * of the list. */
            const int ms_chunk = (ms_num_active > 0) ? (ms_num_active + ms_nthreads - 1) / ms_nthreads : 1;   /* a schedule chunk must be positive, also on a rank with no actives */
#pragma omp parallel if(ms_nthreads > 1)
    {
#ifdef _OPENMP
        const int tid = (ms_nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        std::vector<int> ms_idx_priv;
        std::vector<double> ms_rad_priv;
        std::vector<unsigned char> ms_kind_priv;
#pragma omp for schedule(static, ms_chunk)
        for (int ia = 0; ia < ms_num_active; ia++) {
            const int ip = scan_ids[ia];
            if (P[ip].Mass <= 0) continue;
#if defined(GALSF)
            if (!((P[ip].Type==0)||(P[ip].Type==4))) continue;
#else
            if (!(P[ip].Type==0)) continue;
#endif
            if (P[ip].KernelRadius <= 0) continue;   /* a necessary condition for candidacy
                                                      * either way, and cheap, so testing it
                                                      * before the far more expensive criteria
                                                      * cannot by itself admit or reject
                                                      * anything -- it only avoids asking. */
#ifndef PREVENT_PARTICLE_MERGE_SPLIT
            /* The gates both criteria share, applied once. They used to sit inside each
             * criterion, so an element that was not a merger went on to be asked a second
             * time as a possible split. Today the two criteria are mutually exclusive and
             * only one answer is ever acted on; asking once here keeps that true without
             * depending on it. */
            if (P[ip].Type == 0 && CellP[ip].recent_refinement_flag == 1) continue;
#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
            if (check_if_sufficient_mergesplit_time_has_passed(ip) == 0) continue;
#endif
#endif
            const int want_merge = does_particle_need_to_be_merged(ip);
            const int want_split = want_merge ? 0 : does_particle_need_to_be_split(ip);
            if (!(want_merge || want_split)) continue;
            ms_idx_priv.push_back(ip);
            double search_radius = P[ip].KernelRadius;
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
            if(P[ip].Type == 4 && want_merge && star_merger_search_radius < search_radius) {search_radius = star_merger_search_radius;}
#endif
            ms_rad_priv.push_back(search_radius);
            ms_kind_priv.push_back(want_merge ? 1 : 2);
        }
        /* Published once each, after the loop, rather than grown in place: the per-thread
         * headers sit next to one another and every growth would write to them. */
        ms_idx_thread[tid].swap(ms_idx_priv);
        ms_rad_thread[tid].swap(ms_rad_priv);
        ms_kind_thread[tid].swap(ms_kind_priv);
    }
            /* Concatenating in thread order restores the order of the list the scan walked. */
            for (int t = 0; t < ms_nthreads; t++) {
                ms_src_idx.insert(ms_src_idx.end(), ms_idx_thread[t].begin(), ms_idx_thread[t].end());
                ms_src_radii.insert(ms_src_radii.end(), ms_rad_thread[t].begin(), ms_rad_thread[t].end());
                ms_src_kind.insert(ms_src_kind.end(), ms_kind_thread[t].begin(), ms_kind_thread[t].end());
            }
        } /* !skip_host_scan */
        if (gpu_cand_buf) {free(gpu_cand_buf); gpu_cand_buf = NULL;}

        int num_src = (int)ms_src_idx.size();
        if (num_src > 0) {
            ms_flags.reserve((size_t)num_src * 4u + 16u);
        }
        ms_flagged.reserve((size_t)num_src);
        ms_split_nearest_distance.reserve((size_t)num_src);
        int local_count = ghost_get_num_local();
        if (local_count <= 0) local_count = NumPart;

        /* merged positions claimed so far in this pass (primary-box image, exact coordinates): two merges of equal masses on a regular
           lattice can share a centre of mass (e.g. across the two diagonals of a lattice square) and would leave two cells at one point.
           The later proposal, in list order, waits for the next pass, where its partner and result may differ. This only sees the
           merges of this rank; two ranks can still, rarely, produce the same point across a domain boundary. A merge that would
           land exactly on a cell that is already there (e.g. two cells two lattice spacings apart) waits too. */
        struct MergePosHash {
            size_t operator()(const std::array<double,3> &a) const noexcept {
                size_t h = 0;
                for (int k = 0; k < 3; k++) {
                    double v = (a[k] == 0.0) ? 0.0 : a[k]; /* canonicalize -0.0 and +0.0 */
                    uint64_t bits = 0; memcpy(&bits, &v, sizeof(bits));
                    bits ^= bits >> 33; bits *= 0xff51afd7ed558ccdULL; bits ^= bits >> 33;
                    h ^= (size_t)bits + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
                }
                return h;
            }
        };

        auto run_arbitration = [&](const auto &get_row_neighbors,
                                   std::vector<double> *out_gas_merge_pos,
                                   std::vector<double> *out_star_merge_pos) {
            ms_flags.clear();
            ms_flagged.clear();
            ms_split_nearest_distance.clear();
            if (out_gas_merge_pos) {out_gas_merge_pos->clear();}
            if (out_star_merge_pos) {out_star_merge_pos->clear();}
            std::unordered_set<std::array<double,3>, MergePosHash> merged_positions_this_pass;
            if (num_src > 16) {merged_positions_this_pass.reserve((size_t)num_src / 4 + 16);}
            for (int aa = 0; aa < num_src; aa++) {
                i = ms_src_idx[aa];
                /* A particle already claimed as somebody's merge target must not also
                 * merge or split away itself in the same pass: its mass is about to
                 * change, and whoever claimed it chose it on the mass it has now.
                 * Testing this once here also avoids evaluating either criterion for a
                 * particle that cannot act on the answer. */
                if (ms_flag_of(i) != 0) {continue;}
                const int *gnl_neighbors = NULL;
                int64_t nl_start = 0, nl_end = 0;
                get_row_neighbors(aa, gnl_neighbors, nl_start, nl_end);

                if (ms_src_kind[aa] == 1) {
                    target_for_merger = -1;
                    threshold_val = MAX_REAL_NUMBER;
                    /* The list holds candidates, not only neighbours: the merge target and the ambient
                       average are taken over the source's own kernel, the radius the list was built with. */
                    const double h_src = ms_src_radii[aa];
                    auto in_source_kernel = [&](int j_c) {
                        return gx_pair_accept_wrap_and_test((double)P[i].Pos[0] - P[j_c].Pos[0], (double)P[i].Pos[1] - P[j_c].Pos[1],
                                                            (double)P[i].Pos[2] - P[j_c].Pos[2], h_src, 0.0, NGB_SEARCH_ONEWAY);};
#ifdef SINK_WIND_SPAWN
                    const int is_spawned_i = (P[i].ID==All.SpawnedWindCellID && P[i].Type==0);
#ifdef BUILD_SPAWN_AMBIENT_RETIREMENT
                    /* Judge retirement against the bulk flow the cell is joining rather than against
                       whichever single neighbour happens to be picked as the merge target. Spawned cells are
                       excluded from the average: a jet cell among jet cells is still resolving the outflow. */
                    Vec3<double> v_ambient = {0,0,0}; double m_ambient=0, cs_ambient=0, lnu_ambient=0;
                    const bool apply_ambient_i = apply_spawn_ambient_retirement(i);
                    if (apply_ambient_i) {
                        for (int64_t na = nl_start; na < nl_end; na++) {
                            int j_amb = gnl_neighbors[na];
                            if ((j_amb < 0) || (j_amb == i) || (j_amb >= local_count)) {continue;}
                            if (!in_source_kernel(j_amb)) {continue;}
                            if ((P[j_amb].Type != 0) || (P[j_amb].Mass <= 0)) {continue;}
                            if (P[j_amb].ID == All.SpawnedWindCellID) {continue;} /* ambient means non-spawned gas */
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
                            if (is_type4_spawned_ejecta(i)) {
#ifdef HYDRO_MULTIFLUID
                                if (!same_lagrangian_fluid_id(P[i].FluidType, P[j_amb].FluidType)) {continue;}
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
                                if (CellP[i].CompositionType != CellP[j_amb].CompositionType) {continue;}
#endif
                            }
#endif
                            double w = P[j_amb].Mass;
                            for (int kv = 0; kv < 3; kv++) {v_ambient[kv] += w * P[j_amb].Vel[kv];}
                            cs_ambient += w * CellP[j_amb].effective_soundspeed();
                            lnu_ambient += w * log(DMAX(CellP[j_amb].InternalEnergyPred, MIN_REAL_NUMBER));
                            m_ambient += w;
                        }
                        if (m_ambient > 0) {for (int kv = 0; kv < 3; kv++) {v_ambient[kv] /= m_ambient;} cs_ambient /= m_ambient; lnu_ambient /= m_ambient;}
                    }
#endif
#endif
                    for (int64_t nn = nl_start; nn < nl_end; nn++) {
                        j = gnl_neighbors[nn];
                        if (j >= local_count) continue; /* skip ghosts (local-only merge) */
                        if (!in_source_kernel(j)) continue;
                        if (P[j].Type != P[i].Type) continue;
                        double m_eff = P[j].Mass; int do_allow_merger = 0;
                        if ((P[j].Mass >= P[i].Mass) && (P[i].Mass+P[j].Mass < All.MaxMassForParticleSplit)) {do_allow_merger = 1;}
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
                        if (P[i].Type==4 && P[j].Type==4) {m_eff=evaluate_starstar_merger_for_starcluster_particle_pair(i,j); if(m_eff<=0) {do_allow_merger=0;} else {do_allow_merger=1;}}
#endif
#ifdef SINK_WIND_SPAWN
                        if (is_spawned_i) {
                            if (P[i].Mass>=MASS_THRESHOLD_FOR_WINDPROMO(i)) {
                                if ((P[j].ID != All.SpawnedWindCellID) || (P[j].Mass >= MASS_THRESHOLD_FOR_WINDPROMO(j))) {do_allow_merger *= 1;} else {do_allow_merger = 0;}
                            } else if (do_allow_merger) {
                                Vec3<MyDouble> dvel_tmp = P[i].Vel - P[j].Vel; double v2_tmp = dvel_tmp.norm_sq();
                                Vec3<double> dpos_tmp = P[i].Pos - P[j].Pos; nearest_xyz(dpos_tmp,-1); /* the image the neighbour was accepted at: a pair across a periodic face would otherwise test the far image */
                                double vr_tmp = dot(dvel_tmp, dpos_tmp);
                                if (vr_tmp > 0) {do_allow_merger = 0;}
                                if (v2_tmp > 0) {v2_tmp=sqrt(v2_tmp*All.cf_a2inv);} else {v2_tmp=0;}
                                if (v2_tmp > DMIN(CellP[i].effective_soundspeed(),CellP[j].effective_soundspeed())) {do_allow_merger = 0;}
#if !defined(SINK_RIAF_SUBEDDINGTON_MODEL) && !defined(SINGLE_STAR_SINK_DYNAMICS)
                                if (P[j].ID == All.SpawnedWindCellID) {do_allow_merger = 0;}
#if !defined(SINGLE_STAR_FB_JETS) && !defined(SINGLE_STAR_FB_WINDS)
                                if ((v2_tmp > 0.25*All.Sink_outflow_velocity) && (v2_tmp > 0.9*CellP[j].effective_soundspeed())) {do_allow_merger=0;}
#endif
#endif
                            }
                        }
#ifdef SINK_RIAF_SUBEDDINGTON_MODEL
                        if (P[i].Type==0 && P[j].Type==0) {
                            if ((P[j].Mass >= P[i].Mass) && (P[i].Mass+P[j].Mass < All.MaxMassForParticleSplit)) {
                                double dti = get_particle_timestep_in_physical(i, P), dtj=get_particle_timestep_in_physical(j, P);
                                double dt0 = 1.e-7;
                                if (dti<dt0 || dtj<dt0) {do_allow_merger = 1;}
                            }}
#endif
                        if (P[j].ID==All.SpawnedWindCellID && P[j].Type==0) {m_eff *= 1.0e10;}
#ifdef SINK_SPAWN_NO_MERGE
                        /* never merge a spawned cell, in either direction: holds the spawned population fixed so
                           merged and unmerged outflows can be compared directly. */
                        if (is_spawned_i || (P[j].ID==All.SpawnedWindCellID && P[j].Type==0)) {do_allow_merger = 0;}
#endif
#ifdef BUILD_SPAWN_AMBIENT_RETIREMENT
                        /* Retire a spawned cell only once it has actually joined the ambient medium, rather
                           than as soon as its velocity relative to one neighbour drops below that neighbour's
                           sound speed. The target must be normal gas, and the cell must be subsonic with
                           respect to the ambient bulk flow AND thermally equilibrated with it. Subsonic alone
                           is not enough: a contact discontinuity is in pressure equilibrium with no velocity
                           jump, so outflow material sitting at the contact passes every kinematic test while
                           remaining a distinct phase. The thermal test compares specific internal energy and
                           not an entropic function, which is only a state function for a single-gamma ideal
                           gas; here gamma varies with composition and temperature. */
                        if (apply_ambient_i && do_allow_merger) {
                            if (P[j].ID == All.SpawnedWindCellID) {do_allow_merger = 0;}
                            else if (!(m_ambient > 0)) {do_allow_merger = 0;} /* still buried inside the outflow */
                            else {
                                Vec3<double> dv_amb; for (int kv = 0; kv < 3; kv++) {dv_amb[kv] = P[i].Vel[kv] - v_ambient[kv];}
                                if (dv_amb.norm()*sqrt(All.cf_a2inv) > cs_ambient) {do_allow_merger = 0;}
                                else if (fabs(log(DMAX(CellP[i].InternalEnergyPred, MIN_REAL_NUMBER)) - lnu_ambient) > SINK_SPAWN_MERGE_MAX_THERMAL_CONTRAST) {do_allow_merger = 0;}
                            }
                        }
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
                        /* Retire Type-4 ejecta as a source so its own ambient test cannot be bypassed. */
                        if (is_type4_spawned_ejecta(j) && apply_spawn_ambient_retirement(j)) {do_allow_merger = 0;}
#endif
#endif
#ifdef BUILD_SPAWN_KINETIC_RETIREMENT
                        /* Do not retire a spawned cell into a target if that would convert the majority of the
                           energy involved from kinetic into heat, which cooling then radiates: such a merge is
                           an artificial unresolved shock, and vetoing it lets the solver follow the shock.
                           Deliberately confined to spawned cells. De-refinement elsewhere is a resolution
                           policy, and applying a kinematic veto to it would suppress de-refinement wherever
                           these feedback modules happen to be compiled in. */
                        if (do_allow_merger && P[j].Type == 0 && P[j].Mass > 0) {
                            bool check_kinetic = apply_spawn_kinetic_retirement(i);
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
                            check_kinetic = check_kinetic || (is_type4_spawned_ejecta(j) && apply_spawn_kinetic_retirement(j));
#endif
                            if (check_kinetic && merge_kinetic_dissipation_fraction(i,j) > MERGE_SPLIT_MAX_KINETIC_DISSIPATION_FRACTION) {do_allow_merger = 0;}
                        }
#endif
#endif
#if defined(GENERAL_RELATIVITY) && (GR_METRIC>0)
                        if (do_allow_merger && (P[i].Type==0)) { /* no merger across an excised hole: the merged cell would sit at the pair's centre of mass */
                            Vec3<double> dp_ij = P[i].Pos - P[j].Pos; nearest_xyz(dp_ij);
                            if (gr_pair_crosses_excised_hole(P[i].Pos, P[i].KernelRadius, dp_ij, P[j].KernelRadius)) {do_allow_merger = 0;}
                        }
#endif
                        if ((j<0)||(j==i)||(P[j].Type!=P[i].Type)||(P[j].Mass<=0)||(ms_flag_of(j)!=0)||(m_eff>=threshold_val)) {do_allow_merger=0;}
#ifdef GALSF_RESOLVEDISM_RECORDS
                        if ((j>=0) && (P[j].Type==4) && (P[j].StarIdx>0)) {do_allow_merger=0;} /* nor the target of a merger */
#endif
#ifdef HYDRO_MULTIFLUID
                        if (do_allow_merger && !same_lagrangian_fluid_id(P[i].FluidType, P[j].FluidType)) {do_allow_merger = 0;}
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
                        if (do_allow_merger && (P[i].Type == 0) && (CellP[i].CompositionType != CellP[j].CompositionType)) {do_allow_merger = 0;} /* never merge two materials (gas into a solid, iron into rock) */
#endif
                        if (do_allow_merger) {threshold_val=m_eff; target_for_merger=j;}
                    }
                    if (target_for_merger >= 0) {
                        Vec3<MyDouble> pos_merged = merged_position(i, target_for_merger);
                        box_wrap_position_to_primary_image(pos_merged);
                        int lands_on_a_cell = 0; /* a cell already at that point lies within i's kernel, so in its neighbour list */
                        for (int64_t nn = nl_start; nn < nl_end && !lands_on_a_cell; nn++) {
                            int k = gnl_neighbors[nn];
                            if ((k < 0) || (k >= local_count) || (k == i) || (k == target_for_merger) || !(P[k].Mass > 0)) continue;
                            Vec3<double> dk = P[k].Pos - pos_merged; nearest_xyz(dk,-1);
                            if (dk.norm_sq() == 0) {lands_on_a_cell = 1;}
                        }
                        if (lands_on_a_cell) {continue;}
                        if (!merged_positions_this_pass.insert({(double)pos_merged[0], (double)pos_merged[1], (double)pos_merged[2]}).second) {continue;}
                        auto &fi = ms_flags[i];
                        fi.flag = 1; fi.target_index = target_for_merger;
                        ms_flags[target_for_merger].flag = 3;
                        ms_flagged.push_back(i);
                        if (out_gas_merge_pos && P[i].Type == 0) {
                            out_gas_merge_pos->push_back((double)pos_merged[0]);
                            out_gas_merge_pos->push_back((double)pos_merged[1]);
                            out_gas_merge_pos->push_back((double)pos_merged[2]);
                        } else if (out_star_merge_pos && P[i].Type == 4) {
                            out_star_merge_pos->push_back((double)pos_merged[0]);
                            out_star_merge_pos->push_back((double)pos_merged[1]);
                            out_star_merge_pos->push_back((double)pos_merged[2]);
                        }
#ifdef GENERAL_RELATIVITY
                        if (P[i].Type == 0) {
                            /* the share w of the volume of i that its target inherits, to lowest order the partition of unity at x_i without i:
                               w = W(x_i - x_j, h_i) / sum_{k != i} W(x_i - x_k, h_i) over the gas neighbours of i, including those on other tasks,
                               with the target at the merged position (the centre of mass, |x_i - x_new| = |x_i - x_j| m_j/(m_i + m_j)) */
                            double hinv, hinv3, hinv4, wsum = 0, wtar = 0; kernel_hinv(h_src, &hinv, &hinv3, &hinv4);
                            for (int64_t nw = nl_start; nw < nl_end; nw++) {
                                int k_w = gnl_neighbors[nw];
                                if ((k_w < 0) || (k_w == i) || (P[k_w].Type != 0) || (P[k_w].Mass <= 0)) {continue;}
                                Vec3<double> dp_w = P[i].Pos - P[k_w].Pos; nearest_xyz(dp_w);
                                double r_w = dp_w.norm(), wk = 0, dwk = 0;
                                if (k_w == target_for_merger) {r_w *= P[k_w].Mass/(P[i].Mass + P[k_w].Mass);}
                                if (r_w >= h_src) {continue;}
                                kernel_main(r_w*hinv, hinv3, hinv4, &wk, &dwk, -1);
                                wsum += wk; if (k_w == target_for_merger) {wtar = wk;}
                            }
                            if (wsum > 0) {ms_flags[i].target_share = wtar/wsum;}
                        }
#endif
                        ms_split_nearest_distance.push_back(0); /* kept aligned with ms_flagged; read only for splits */
                    }
                }
                else if (ms_src_kind[aa] == 2) {
                    /* a cell without a valid density has no volume to divide: it is not split on this step */
                    if ((P[i].Type == 0) && !((CellP[i].Density > 0) && isfinite(CellP[i].Density))) {continue;}
                    /* The daughters are placed within a fraction of the distance to the nearest neighbour, so that
                       distance is taken over every neighbour in the list, including ones that are themselves about to
                       split or merge. It is recorded now, before any cell is moved by the merges and splits applied
                       below. With no neighbour at all, or one at exactly the same position, the cell is not split
                       on this step. */
                    threshold_val = MAX_REAL_NUMBER;
                    for (int64_t nn = nl_start; nn < nl_end; nn++) {
                        j = gnl_neighbors[nn];
                        if ((j < 0) || (j >= local_count) || (j == i) || (P[j].Type != P[i].Type) || !(P[j].Mass > 0)) continue;
                        Vec3<double> dp = P[i].Pos - P[j].Pos;
                        nearest_xyz(dp);
                        double r2 = dp.norm_sq();
                        if (r2 < threshold_val) {threshold_val = r2;}
                    }
                    if ((threshold_val < MAX_REAL_NUMBER) && (threshold_val > 0)) {
                        ms_flags[i].flag = 2;
                        ms_flagged.push_back(i);
                        ms_split_nearest_distance.push_back(sqrt(threshold_val));
                    }
                }
            }
        };

        if (num_src > 0) {
            int num_all = local_count + ghost_get_num_ghosts();
            if (num_all <= 0) num_all = NumPart;
            gpu_particles_arena_acquire(num_all, P, CellP);
            struct particle_data *P_gpu = gpu_particles_arena_P();

            std::vector<int> gas_src_idx, star_src_idx;
            std::vector<double> gas_src_radii, star_src_radii;
            std::vector<int> src_sub_slot((size_t)num_src, -1);
            std::vector<unsigned char> src_is_gas((size_t)num_src, 0);
            for (int aa = 0; aa < num_src; aa++) {
                if (P[ms_src_idx[aa]].Type == 0) {
                    src_is_gas[aa] = 1;
                    src_sub_slot[aa] = (int)gas_src_idx.size();
                    gas_src_idx.push_back(ms_src_idx[aa]);
                    gas_src_radii.push_back(ms_src_radii[aa]);
                } else {
                    src_sub_slot[aa] = (int)star_src_idx.size();
                    star_src_idx.push_back(ms_src_idx[aa]);
                    star_src_radii.push_back(ms_src_radii[aa]);
                }
            }

            gpu_spatial_index_t *sidx = gpu_step_sidx_ptr();
            const bool can_reuse_gas_sidx = (sidx != NULL && sidx->owned.valid
                                             && sidx->cache_tbm == (1 << 0)
                                             && sidx->cache_radius_policy == MODE_B_RADIUS_DEFAULT);
            /* Reuse standing gas SIDX only on gas-only candidate passes (100% of CAAR, gas-only M13);
             * mixed gas+star passes take a single combined build instead of two separate builds. */
            bool need_combined_query = !(can_reuse_gas_sidx && !gas_src_idx.empty() && star_src_idx.empty());

            if (!need_combined_query) {
                gpu_neighbor_list_t gnl_gas = {};
                std::vector<int> gnl_gas_neighbors_host;
                std::vector<int64_t> gnl_gas_offsets_host;
                gpu_ngb_list_build(P_gpu, num_all,
                                   gas_src_idx.data(), (int)gas_src_idx.size(),
                                   NGB_SEARCH_ONEWAY, (1 << 0),
                                   &gnl_gas, sidx, 1.0, gas_src_radii.data(), NULL, "msplit",
                                   1.0, MODE_B_RADIUS_DEFAULT);
                if (gnl_gas.offsets != NULL) {
                    gnl_gas_offsets_host.assign(gnl_gas.offsets, gnl_gas.offsets + gas_src_idx.size() + 1);
                } else {
                    gnl_gas_offsets_host.assign(gas_src_idx.size() + 1, 0);
                }
                if (gnl_gas.total_pairs > 0 && gnl_gas.neighbors != NULL) {
                    gnl_gas_neighbors_host.resize((size_t)gnl_gas.total_pairs);
                    gpu_ngb_copy_neighbors_to_host(&gnl_gas, gnl_gas_neighbors_host.data());
                }
                gpu_ngb_list_free(&gnl_gas);

                std::vector<int> gnl_star_neighbors_host;
                std::vector<int64_t> gnl_star_offsets_host;
                if (!star_src_idx.empty() && gizmo_controlled_stop_local_reason() == NULL) {
                    /* Release gas SIDX before building temporary star-only SIDX so HBM never holds two indexes. */
                    gpu_step_sidx_invalidate_full();
                    gpu_neighbor_list_t gnl_star = {};
                    gpu_ngb_list_build(P_gpu, num_all,
                                       star_src_idx.data(), (int)star_src_idx.size(),
                                       NGB_SEARCH_ONEWAY, (1 << 4),
                                       &gnl_star, NULL, 1.0, star_src_radii.data(), NULL, "msplit_star",
                                       1.0, MODE_B_RADIUS_DEFAULT);
                    if (gnl_star.offsets != NULL) {
                        gnl_star_offsets_host.assign(gnl_star.offsets, gnl_star.offsets + star_src_idx.size() + 1);
                    } else {
                        gnl_star_offsets_host.assign(star_src_idx.size() + 1, 0);
                    }
                    if (gnl_star.total_pairs > 0 && gnl_star.neighbors != NULL) {
                        gnl_star_neighbors_host.resize((size_t)gnl_star.total_pairs);
                        gpu_ngb_copy_neighbors_to_host(&gnl_star, gnl_star_neighbors_host.data());
                    }
                    gpu_ngb_list_free(&gnl_star);
                } else if (!star_src_idx.empty()) {
                    gnl_star_offsets_host.assign(star_src_idx.size() + 1, 0);
                }

                if (gizmo_controlled_stop_local_reason() == NULL) {
                    const int *gas_nb = gnl_gas_neighbors_host.empty() ? NULL : gnl_gas_neighbors_host.data();
                    const int *star_nb = gnl_star_neighbors_host.empty() ? NULL : gnl_star_neighbors_host.data();
                    std::vector<double> gas_merge_pos;
                    std::vector<double> star_merge_pos;
                    run_arbitration([&](int aa, const int *&nb, int64_t &start, int64_t &end) {
                        const int slot = src_sub_slot[aa];
                        if (src_is_gas[aa]) {
                            nb = gas_nb;
                            start = gnl_gas_offsets_host[slot];
                            end = gnl_gas_offsets_host[slot + 1];
                        } else {
                            nb = star_nb;
                            start = gnl_star_offsets_host[slot];
                            end = gnl_star_offsets_host[slot + 1];
                        }
                    }, &gas_merge_pos, &star_merge_pos);

#if defined(GALSF)
                    /* Preserve exact cross-type lands_on_a_cell safeguard for BOTH accepted gas merges
                     * (against Type-4 stars) AND accepted star merges (against Type-0 gas cells). */
                    if (!gas_merge_pos.empty()) {
                        int any_star_overlap = 1;
                        const int checked_on_gpu = gizmo_gpu_check_positions_overlap_type(
                            gas_merge_pos.data(), (int)(gas_merge_pos.size() / 3), local_count, 4, &any_star_overlap);
                        if (!checked_on_gpu || any_star_overlap) {
                            need_combined_query = true;
                        }
                    }
                    if (!need_combined_query && !star_merge_pos.empty()) {
                        int any_gas_overlap = 1;
                        const int checked_on_gpu = gizmo_gpu_check_positions_overlap_type(
                            star_merge_pos.data(), (int)(star_merge_pos.size() / 3), local_count, 0, &any_gas_overlap);
                        if (!checked_on_gpu || any_gas_overlap) {
                            need_combined_query = true;
                        }
                    }
#endif
                }
            }

            if (need_combined_query) {
                /* Discard unverified split-pass flags unconditionally before fallback (or stop exit). */
                ms_flags.clear();
                ms_flagged.clear();
                ms_split_nearest_distance.clear();
            }
            if (need_combined_query && gizmo_controlled_stop_local_reason() == NULL) {
                /* Release kept gas SIDX before building a temporary uncached index (peak HBM bound). */
                gpu_step_sidx_invalidate_full();
                gpu_neighbor_list_t gnl = {};
                std::vector<int> gnl_neighbors_host;
                gpu_ngb_list_build(P_gpu, num_all,
                                   ms_src_idx.data(), num_src,
                                   NGB_SEARCH_ONEWAY, merge_split_types_mask,
                                   &gnl, NULL, 1.0, ms_src_radii.data(), NULL, "msplit",
                                   1.0, MODE_B_RADIUS_DEFAULT);
                /* gnl.neighbors is DEVICE_SPACE; host loop below indexes it. */
                if (gnl.total_pairs > 0 && gnl.neighbors != NULL) {
                    gnl_neighbors_host.resize((size_t)gnl.total_pairs);
                    gpu_ngb_copy_neighbors_to_host(&gnl, gnl_neighbors_host.data());
                }
                if (gnl.offsets != NULL && gizmo_controlled_stop_local_reason() == NULL) {
                    const int *gnl_neighbors = gnl_neighbors_host.empty() ? NULL : gnl_neighbors_host.data();
                    run_arbitration([&](int aa, const int *&nb, int64_t &start, int64_t &end) {
                        nb = gnl_neighbors;
                        start = gnl.offsets[aa];
                        end = gnl.offsets[aa + 1];
                    }, NULL, NULL);
                }
                gpu_ngb_list_free(&gnl);
            }
            gpu_particles_arena_invalidate();
        }
    }

    // actual merge-splitting loop loop. No tree-walk is allowed below here
    std::vector<int> shadow_touched;
    int shadow_count = 0;
    host_walk_shadow_ptr(&shadow_count);
    auto note_shadow_change = [&](int index) {
        if(shadow_count == 0) {return;}
        if(shadow_touched.size() + 1 >= (size_t)(shadow_count / 4)) {
            host_walk_shadow_invalidate();
            shadow_count = 0;
            return;
        }
        try {shadow_touched.push_back(index);}
        catch(const std::bad_alloc &) {
            host_walk_shadow_invalidate();
            shadow_count = 0;
        }
    };
    int failed_splits = 0; /* record failed splits to output warning message */
    for (size_t aa_apply = 0; aa_apply < ms_flagged.size(); aa_apply++) {
        i = ms_flagged[aa_apply];
        auto it_f = ms_flags.find(i);
        if (it_f == ms_flags.end()) {continue;}
        const auto &fi = it_f->second;
        if (fi.flag == 1) { // merge this particle
            const int j_merge = fi.target_index;
            int did_merge = merge_particles_ij(i, j_merge, fi.target_share);
            /* Even a rejected merge can normalize a nonpositive mass to zero. */
            note_shadow_change(i);
            note_shadow_change(j_merge);
            if(did_merge == 1) {
                n_particles_merged++;
                if(!g_ms_last_overflow) {
                    if(g_ms_last_merge_survivors.size() < 65536) {
                        try {g_ms_last_merge_survivors.push_back(j_merge);}
                        catch(const std::bad_alloc &) {g_ms_last_overflow = 1;}
                    } else {g_ms_last_overflow = 1;}
                }
            }
        }
        if (fi.flag == 2) {
            const int daughter_j = NumPart + n_particles_split;
            int did_split = split_particle_i(i, n_particles_split, ms_split_nearest_distance[aa_apply]);
            if(did_split == 1) {
                note_shadow_change(i);
                if(!g_ms_last_overflow) {
                    if(g_ms_last_splits.size() < 65536) {
                        try {g_ms_last_splits.emplace_back(i, daughter_j);}
                        catch(const std::bad_alloc &) {g_ms_last_overflow = 1;}
                    } else {g_ms_last_overflow = 1;}
                }
                n_particles_split++;
                if(P[i].Type==0) {n_particles_gas_split++;}
            } else {failed_splits++;}
        }
    }
    g_ms_last_merged_count = n_particles_merged;
    g_ms_last_split_count = n_particles_split;
    g_ms_last_failed_splits = failed_splits;
    if(n_particles_merged > 0 || n_particles_split > 0) {ghost_s2_invalidate("merge_split");}
    if(failed_splits) {printf ("On Task=%d with NumPart=%d we tried and failed to split %d elements, after running out of space (REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPart=%d, REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPartGas=%d ).\n We did split %d total (%d gas) elements. Try using more nodes, or raising PartAllocFac, or changing the split conditions to avoid this.\n", ThisTask, NumPart, failed_splits, (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPart), (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPartGas), n_particles_split, n_particles_gas_split); fflush(stdout);}

#ifdef BOX_PERIODIC
    /* map the particles back onto the box (make sure they get wrapped if they go off the edges). this is redundant here,
     because we only do splits in the beginning of a domain decomposition step, where this will be called as soon as
     the particle re-order is completed. but it is still useful to keep here in case this changes (and to note what needs
     to be done for any more complicated splitting operations */
    if(gizmo_controlled_stop_local_reason() == NULL) {do_box_wrapping(false);}
#endif
    if(shadow_count > 0) {
        host_walk_shadow_update_or_grow_indices(shadow_touched.data(), (int)shadow_touched.size(),
                                                NumPart + n_particles_split);
    }
    gizmo_exit_bad_stop_if_requested("merge_and_split:boxwrap");
    
    {
        long long local[3] = {n_particles_merged, n_particles_split, n_particles_gas_split}, total[3];
        MPI_Allreduce(local, total, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_n_particles_merged = total[0]; MPI_n_particles_split = total[1]; MPI_n_particles_gas_split = total[2];
    }
    if(ThisTask == 0)
    {
        if(MPI_n_particles_merged > 0 || MPI_n_particles_split > 0)
        {
            printf("Particle split/merge check: %lld particles merged, %lld particles split (%lld gas) \n", MPI_n_particles_merged,MPI_n_particles_split,MPI_n_particles_gas_split);
        }
    }
    /* the reduction or increase of n_part by MPI_n_particles_merged will occur in rearrange_particle_sequence, which -must- be called immediately after this routine! */
    All.TotNumPart += MPI_n_particles_split;
    All.TotN_gas += MPI_n_particles_gas_split;
    Gas_split = n_particles_gas_split; // specific to the local processor //
    NumPart += (n_particles_split - n_particles_gas_split); // specific to the local processor; note the gas split number will be added below, this is just non-gas splits //
    gpu_particles_arena_invalidate(); /* NumPart and P[] indices changed; arena stale */
}




/*! This is the routine that does the particle splitting. Note this is a tricky operation if we're not using meshes to divide the volume,
    so care needs to be taken modifying this so that it's done in a way that is (1) conservative, (2) minimizes perturbations to the
    volumetric quantities of the flow, and (3) doesn't crash the tree or lead to particle 'overlap'
    Modified by Takashi Okamoto on 20/6/2019.  */
/*! Elements this rank wanted to create since the last domain boundary and could not, for want of
    particle storage.  Splitting refuses rather than growing storage under it -- growing mid-step
    would move arrays the tree and the active list are standing on -- so the demand is remembered
    here and the next domain boundary, which is where capacity may move freely, adds it to what it
    asks for.  Per-rank and never communicated: the boundary consumes it locally, exactly as it
    does the ghost-import high-water beside it. */
static int UnmetSplitDemand = 0;
int gizmo_get_unmet_split_demand(void) {return UnmetSplitDemand;}
void gizmo_reset_unmet_split_demand(void) {UnmetSplitDemand = 0;}

int split_particle_i(int i, int n_particles_split, double r_near)
{
    if(ghost_require_no_live_pool_for_layout_change("split_particle_i")) {return 0;}
    double mass_of_new_particle;
    const int out_of_storage = ((P[i].Type==0) && (NumPart + n_particles_split + 1 >= (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPartGas)))
                               || (NumPart + n_particles_split + 1 >= (int)(REDUC_FAC_FOR_MEMORY_IN_DOMAIN*All.MaxPart));
    if( out_of_storage
        || !gizmo_particle_index_fits_live_tree(NumPart + n_particles_split + 1) )   /* splitting runs before the tree is torn down, and the rearrange that follows reads each particle's parent */
    {
        /* Only storage is remembered: a slot the standing tree cannot index is not a shortage of
           anything, and the next tree is built wide enough for the capacity that exists. */
        /* Bounded: a run pinned at its capacity ceiling refuses splits every step, and the count
           is only ever a request for slots, so it never needs to exceed what a rank could hold. */
        if(out_of_storage && UnmetSplitDemand < All.MaxPartExpandable) {UnmetSplitDemand++;}
        //printf ("On Task=%d with NumPart=%d we tried to split a particle, but there is no space left...(All.MaxPart=%d). Try using more nodes, or raising PartAllocFac, or changing the split conditions to avoid this.\n", ThisTask, NumPart, All.MaxPart); fflush(stdout);
        return 0;
    }
#ifndef SPAWN_PARTICLES_VIA_SPLITTING
    if(P[i].Type != 0) {printf("Splitting Non-Gas Particle: i=%d ID=%llu Type=%d \n",i,(unsigned long long) P[i].ID,P[i].Type);} //fflush(stdout); endrun(8889);
#endif

    /* here is where the details of the split are coded, the rest is bookkeeping */
    mass_of_new_particle = 0.5;

    int k; double phi,cos_theta;
    k=0;
    static constexpr uint64_t SPLIT_DIRECTION_RNG_SALT = gizmo_loop_rng_salt("split_direction");
    phi = 2.0*M_PI*particle_random_number(i, SPLIT_DIRECTION_RNG_SALT, (uint64_t)All.Ti_Current, 0); // random from 0 to 2pi //
    cos_theta = 2.0*(particle_random_number(i, SPLIT_DIRECTION_RNG_SALT, (uint64_t)All.Ti_Current, 1)-0.5); // random between 1 to -1 //
    /* set d_r to the Voronoi-optimal daughter offset: d = (V_daughter)^{1/NDIMS}/2 = 2^{-(NDIMS+1)/NDIMS} * dx_eff,
       placing each daughter at its sub-cell centroid. minimizes O(d^2) perturbations to neighbor density estimates
       while maintaining a glass-like configuration. dimension-general: 0.397*dx_eff in 3D, 0.354 in 2D, 0.25 in 1D */
    double dx_eff = P[i].Get_Particle_Size(), dx_h = KERNEL_CORE_SIZE * P[i].KernelRadius;
    dx_eff = DMAX(DMIN(dx_eff, 3.*dx_h), 0.1*dx_h); // clamp to reasonable range relative to kernel radius
    dx_h = r_near; dx_eff = DMAX(DMIN(dx_eff, 3.*dx_h), 0.1*dx_h); // clamp to reasonable range relative to nearest-neighbor distance
    double d_r = pow(0.5, (NUMDIMS + 1.) / (double)NUMDIMS) * dx_eff; // 2^{-(NDIMS+1)/NDIMS} * dx_eff
    d_r = DMIN(d_r, 0.4 * r_near); // keep displacement well within nearest-neighbor distance
    /*
    double r_near = sqrt(r2_nearest);
    double rkern = P[i].Get_Particle_Size();
    if(rkern < r_near) {rkern = r_near;}
    r_near *= 0.35;
    double d_r = 0.25 * rkern; // needs to be epsilon*KernelRadius where epsilon<<1, to maintain stability //
    d_r = DMAX( DMAX(0.1*r_near , 0.005*rkern) , DMIN(d_r , r_near) ); // use a 'buffer' to limit to some multiple of the distance to the nearest particle //
    */ // the change above appears to cause some numerical instability //
#ifndef SELFGRAVITY_OFF
    d_r = DMAX(d_r , 2.0*EPSILON_FOR_TREERND_SUBNODE_SPLITTING * ForceSoftening_KernelRadius(i));
#endif
#ifdef BOX_BND_PARTICLES
    if(P[i].Type != 0 && P[i].ID == 0) {d_r *= 1.e-3;}
#endif

    /* find the first non-gas particle and move it to the end of the particle list */
    long j = NumPart + n_particles_split;
    /* set the pointers equal to one another -- all quantities get copied, we only have to modify what needs changing */
    P[j] = P[i];
    wakeup_sidecar_mark((int)j);   /* whole-struct copy inherits P[i].wakeup into a new slot */
    //memcpy(P[j],P[i],sizeof(struct particle_data)); // safer copy to make sure we don't just end up with a pointer re-direct

#ifdef CHIMES
    int abunIndex;
    ChimesGasVars[j] = ChimesGasVars[i];
    allocate_gas_abundances_memory(&(ChimesGasVars[j]), &ChimesGlobalVars);
    for (abunIndex = 0; abunIndex < ChimesGlobalVars.totalNumberOfSpecies; abunIndex++) {ChimesGasVars[j].abundances[abunIndex] = ChimesGasVars[i].abundances[abunIndex];}
#endif

    // need to assign new particle a unique ID: preserve the original "ID" field, but assign a unique -child- ID (particle 'i' retains its child number)
#ifdef GALSF /* star-forming builds: unique within the ID however many children (assign_child_identity) */
    assign_child_identity(i, (int)j);
#else /* trunk's rule: unique up to ~32 *GENERATIONS* of repeated splitting */
    P[j].ID_child_number = P[i].ID_child_number + (MyIDType)(1 << ((int)P[i].ID_generation)); P[i].ID_generation = P[i].ID_generation + 1; if(P[i].ID_generation > 30) {P[i].ID_generation=0;} P[j].ID_generation = P[i].ID_generation;
#endif

    /* assign masses to both particles (so they sum correctly), but first record some numbers in case we need them below */
    double mass_before_split = 0, density_before_split = 0, volume_before_split = 0; mass_before_split = P[i].Mass; // save for use below
    if(P[i].Type==0) {density_before_split = CellP[i].Density; volume_before_split = mass_before_split/density_before_split;} // save for use below
    P[j].Mass = mass_of_new_particle * P[i].Mass;
    P[i].Mass -= P[j].Mass;
    if(P[i].Type==0) {CellP[j].Mass = P[j].Mass; CellP[i].Mass = P[i].Mass;} // CellP[] is sized All.MaxPartGas; only gas splits get CellP writes
#ifdef BOX_BND_PARTICLES
    if(P[i].ID==0)  {P[j].ID=1; double m0=P[i].Mass+P[j].Mass; P[i].Mass=P[j].Mass=m0;}
    if(P[i].Type==0) {CellP[i].Mass = P[i].Mass; CellP[j].Mass = P[j].Mass;}
#endif

    /* prepare to shift the particle locations according to the random number we drew above */
    double dx, dy, dz;
#if (NUMDIMS == 1)
    dy=dz=0; dx=d_r; // here the split direction is trivial //
#else
    /* in 2D and 3D its not so trivial how to split the directions */
    double sin_theta = sqrt(1 - cos_theta*cos_theta);
    dx = d_r * sin_theta * cos(phi);
    dy = d_r * sin_theta * sin(phi);
    dz = d_r * cos_theta;
#if (NUMDIMS == 2)
    dz=0; dx=d_r*cos(phi); dy=d_r*sin(phi);
#endif
#endif

    if(P[i].Type==0)
    {
        /* set the pointers equal to one another -- all quantities get copied, we only have to modify what needs changing */
        CellP[j] = CellP[i];
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
#ifdef CBE_INTEGRATOR_DUST
        CellP[j].CBE_GrainNumber = mass_of_new_particle*CellP[i].CBE_GrainNumber;
        CellP[i].CBE_GrainNumber -= CellP[j].CBE_GrainNumber;
        CellP[j].CBE_GrainNumber_dt = mass_of_new_particle*CellP[i].CBE_GrainNumber_dt;
        CellP[i].CBE_GrainNumber_dt -= CellP[j].CBE_GrainNumber_dt;
#if defined(CBE_INTEGRATOR_DUST) && defined(GRAIN_EVOLUTION)
        for(int s=0;s<GRAIN_NUM_SPECIES;s++) {
            CellP[j].CBE_DustSpeciesMass[s]=mass_of_new_particle*CellP[i].CBE_DustSpeciesMass[s];
            CellP[i].CBE_DustSpeciesMass[s]-=CellP[j].CBE_DustSpeciesMass[s];
            CellP[j].CBE_DustSpeciesMass_dt[s]=mass_of_new_particle*CellP[i].CBE_DustSpeciesMass_dt[s];
            CellP[i].CBE_DustSpeciesMass_dt[s]-=CellP[j].CBE_DustSpeciesMass_dt[s];
        }
#endif
#endif
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
            CellP[j].CBE_basis_out_mass_dt[kb] = mass_of_new_particle * CellP[i].CBE_basis_out_mass_dt[kb];
            CellP[i].CBE_basis_out_mass_dt[kb] -= CellP[j].CBE_basis_out_mass_dt[kb];
            for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) {
                CellP[j].CBE_basis_moments[kb][km] = mass_of_new_particle * CellP[i].CBE_basis_moments[kb][km];
                CellP[i].CBE_basis_moments[kb][km] -= CellP[j].CBE_basis_moments[kb][km];
                CellP[j].CBE_basis_moments_pred[kb][km] = CellP[j].CBE_basis_moments[kb][km];
                CellP[i].CBE_basis_moments_pred[kb][km] = CellP[i].CBE_basis_moments[kb][km];
                CellP[j].CBE_basis_moments_dt[kb][km] = mass_of_new_particle * CellP[i].CBE_basis_moments_dt[kb][km];
                CellP[i].CBE_basis_moments_dt[kb][km] -= CellP[j].CBE_basis_moments_dt[kb][km];
            }
        }
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
            for(int km=0;km<9;km++) {
                CellP[j].CBE_Rad_moments[kf][kb][km]=mass_of_new_particle*CellP[i].CBE_Rad_moments[kf][kb][km];
                CellP[i].CBE_Rad_moments[kf][kb][km]-=CellP[j].CBE_Rad_moments[kf][kb][km];
                CellP[j].CBE_Rad_moments_pred[kf][kb][km]=CellP[j].CBE_Rad_moments[kf][kb][km]; CellP[i].CBE_Rad_moments_pred[kf][kb][km]=CellP[i].CBE_Rad_moments[kf][kb][km];
                CellP[j].CBE_Rad_moments_dt[kf][kb][km]=mass_of_new_particle*CellP[i].CBE_Rad_moments_dt[kf][kb][km]; CellP[i].CBE_Rad_moments_dt[kf][kb][km]-=CellP[j].CBE_Rad_moments_dt[kf][kb][km];
            }
        }
#ifdef RT_INFRARED
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) { CellP[j].CBE_Rad_IR_S[kb]=mass_of_new_particle*CellP[i].CBE_Rad_IR_S[kb]; CellP[i].CBE_Rad_IR_S[kb]-=CellP[j].CBE_Rad_IR_S[kb]; CellP[j].CBE_Rad_IR_S_pred[kb]=CellP[j].CBE_Rad_IR_S[kb]; CellP[i].CBE_Rad_IR_S_pred[kb]=CellP[i].CBE_Rad_IR_S[kb]; CellP[j].CBE_Rad_IR_S_dt[kb]=mass_of_new_particle*CellP[i].CBE_Rad_IR_S_dt[kb]; CellP[i].CBE_Rad_IR_S_dt[kb]-=CellP[j].CBE_Rad_IR_S_dt[kb]; }
#endif
        cbe_rad_publish_bridge(i,P,CellP); cbe_rad_publish_bridge(j,P,CellP);
#endif
        //memcpy(CellP[j],CellP[i],sizeof(struct gas_cell_data)); // safer copy to make sure we don't just end up with a pointer re-direct
        /* boost the condition number to be conservative, so we don't trigger madness in the kernel */
        CellP[i].ConditionNumber *= 10.0;
        CellP[j].ConditionNumber = CellP[i].ConditionNumber;
#ifdef MAGNETIC
        /* we evolve the -conserved- VB and Vphi, so this must be partitioned */
        {
            auto B_before_split = CellP[i].B * (1.0 / volume_before_split); /* calculate the real value of B pre-split to know what we need to correctly re-initialize to once the volume partition can be recomputed */
            CellP[j].BField_prerefinement = B_before_split; CellP[i].BField_prerefinement = B_before_split; /* record the real value of B pre-split */
            CellP[j].B = CellP[i].B * mass_of_new_particle; CellP[i].B -= CellP[j].B; /* take a reasonable -guess- for the new updated conserved B */
            CellP[j].BPred = CellP[i].BPred * mass_of_new_particle; CellP[i].BPred -= CellP[j].BPred; CellP[j].DtB = CellP[i].DtB * mass_of_new_particle; CellP[i].DtB -= CellP[j].DtB; /* partition these terms as well, doesn't have much effect if zero them, since before re-calc anyways */
            //CellP[j].BPred = CellP[j].B; CellP[i].BPred = CellP[i].B; CellP[j].DtB = CellP[i].DtB = {}; /* set BPred equal to the conserved B, and zero the time derivatives and cleaning terms */
        }
        CellP[j].divB = mass_of_new_particle * CellP[i].divB; CellP[i].divB -= CellP[j].divB; //CellP[i].divB = CellP[j].divB = 0; /* this will be self-consistently recomputed on the next timestep */
#ifdef DIVBCLEANING_DEDNER
        CellP[j].Phi = mass_of_new_particle * CellP[i].Phi; CellP[i].Phi -= CellP[j].Phi; CellP[j].DtPhi = mass_of_new_particle * CellP[i].DtPhi; CellP[i].DtPhi -= CellP[j].DtPhi; CellP[j].PhiPred = mass_of_new_particle * CellP[i].PhiPred; CellP[i].PhiPred -= CellP[j].PhiPred; /* same partition as above */
        CellP[j].DtB_PhiCorr = CellP[i].DtB_PhiCorr * mass_of_new_particle; CellP[i].DtB_PhiCorr -= CellP[j].DtB_PhiCorr; /* same partition as above */
        //CellP[i].Phi = CellP[i].PhiPred = CellP[i].DtPhi = CellP[j].Phi = CellP[j].PhiPred = CellP[j].DtPhi = 0; for(k=0;k<3;k++) {CellP[i].DtB_PhiCorr[k] = CellP[j].DtB_PhiCorr[k] = 0;} /* zero the time derivatives and cleaning terms: these will be re-calculated self-consistently from the new mesh configuration */
#endif
        /* ideally, particle-splits should be accompanied by a re-partition of the density via the density() call for the particles affected, after the tree-reconstruction, with quantities like B used to re-calculate after */
#endif
#ifdef RADTRANSFER
        for(k=0;k<N_RT_FREQ_BINS;k++)
        {
            int k_dir; k_dir=0;
#if !(defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH))
            CellP[j].Rad_E_gamma[k] = mass_of_new_particle * CellP[i].Rad_E_gamma[k]; CellP[i].Rad_E_gamma[k] -= CellP[j].Rad_E_gamma[k];
#if defined(RT_EVOLVE_ENERGY)
            CellP[j].Rad_E_gamma_Pred[k] = mass_of_new_particle * CellP[i].Rad_E_gamma_Pred[k]; CellP[i].Rad_E_gamma_Pred[k] -= CellP[j].Rad_E_gamma_Pred[k];
            CellP[j].Dt_Rad_E_gamma[k] = mass_of_new_particle * CellP[i].Dt_Rad_E_gamma[k]; CellP[i].Dt_Rad_E_gamma[k] -= CellP[j].Dt_Rad_E_gamma[k];
#endif
#endif
#if defined(RT_EVOLVE_FLUX)
            for(k_dir=0;k_dir<3;k_dir++)
            {
                CellP[j].Rad_Flux[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Flux[k][k_dir]; CellP[i].Rad_Flux[k][k_dir] -= CellP[j].Rad_Flux[k][k_dir];
                CellP[j].Rad_Flux_Pred[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Flux_Pred[k][k_dir]; CellP[i].Rad_Flux_Pred[k][k_dir] -= CellP[j].Rad_Flux_Pred[k][k_dir];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                CellP[j].Dt_Rad_Flux[k][k_dir] = mass_of_new_particle * CellP[i].Dt_Rad_Flux[k][k_dir]; CellP[i].Dt_Rad_Flux[k][k_dir] -= CellP[j].Dt_Rad_Flux[k][k_dir];
#endif
            }
#endif
#ifdef RT_EVOLVE_INTENSITIES
            for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++)
            {
                CellP[j].Rad_Intensity[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Intensity[k][k_dir]; CellP[i].Rad_Intensity[k][k_dir] -= CellP[j].Rad_Intensity[k][k_dir];
                CellP[j].Rad_Intensity_Pred[k][k_dir] = mass_of_new_particle * CellP[i].Rad_Intensity_Pred[k][k_dir]; CellP[i].Rad_Intensity_Pred[k][k_dir] -= CellP[j].Rad_Intensity_Pred[k][k_dir];
                CellP[j].Dt_Rad_Intensity[k][k_dir] = mass_of_new_particle * CellP[i].Dt_Rad_Intensity[k][k_dir]; CellP[i].Dt_Rad_Intensity[k][k_dir] -= CellP[j].Dt_Rad_Intensity[k][k_dir];
            }
#endif
        }
#endif
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        double dmass = mass_of_new_particle * CellP[i].DtMass;
        CellP[j].DtMass = dmass;
        CellP[i].DtMass -= dmass;
        dmass = mass_of_new_particle * CellP[i].dMass;
        CellP[j].dMass = dmass;
        CellP[i].dMass -= dmass;
        CellP[j].GravWorkTerm = {}; CellP[i].GravWorkTerm = {}; //= mass_of_new_particle * ...; //appears more stable with this zero'd
        CellP[j].MassTrue = mass_of_new_particle * CellP[i].MassTrue;
        CellP[i].MassTrue -= CellP[j].MassTrue;
#endif
#ifdef GENERAL_RELATIVITY
        /* the rates of the conserved variables are extensive: partition them as the mass */
        CellP[j].DtMomentum = CellP[i].DtMomentum * mass_of_new_particle; CellP[i].DtMomentum -= CellP[j].DtMomentum;
        CellP[j].DtEnergy = mass_of_new_particle * CellP[i].DtEnergy; CellP[i].DtEnergy -= CellP[j].DtEnergy;
        CellP[j].DtVolume = mass_of_new_particle * CellP[i].DtVolume; CellP[i].DtVolume -= CellP[j].DtVolume; /* the volumes are partitioned as the mass */
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
        CellP[j].Volume_ExplicitInt = mass_of_new_particle * CellP[i].Volume_ExplicitInt; CellP[i].Volume_ExplicitInt -= CellP[j].Volume_ExplicitInt;
        CellP[j].Volume_Pred = mass_of_new_particle * CellP[i].Volume_Pred; CellP[i].Volume_Pred -= CellP[j].Volume_Pred;
        CellP[j].Volume_Target = mass_of_new_particle * CellP[i].Volume_Target; CellP[i].Volume_Target -= CellP[j].Volume_Target;
        CellP[j].DtVolume = mass_of_new_particle * CellP[i].DtVolume; CellP[i].DtVolume -= CellP[j].DtVolume;
        CellP[j].dVolume = mass_of_new_particle * CellP[i].dVolume; CellP[i].dVolume -= CellP[j].dVolume;
#endif
#ifdef HYDRO_EXACT_FACE_CLOSURE
        CellP[i].FaceClosurePhi[0] = CellP[i].FaceClosurePhi[1] = CellP[i].FaceClosurePhi[2] = 0;
        CellP[j].FaceClosurePhi[0] = CellP[j].FaceClosurePhi[1] = CellP[j].FaceClosurePhi[2] = 0;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
        for(int ka = 0; ka < 3; ka++) for(int kb = 0; kb < 3; kb++) {
            CellP[i].FaceClosureLambda[ka][kb] = 0;
            CellP[j].FaceClosureLambda[ka][kb] = 0;
        }
#endif
#endif
#if defined(SINK_THERMALFEEDBACK)
        CellP[j].Injected_Sink_Energy = mass_of_new_particle * CellP[i].Injected_Sink_Energy; CellP[i].Injected_Sink_Energy -= CellP[j].Injected_Sink_Energy; /* pending energy (not specific): partition with the mass */
#endif
#ifdef COSMIC_RAY_FLUID
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
        CellP[j].DtCREgyNewInjectionFromShocks = mass_of_new_particle * CellP[i].DtCREgyNewInjectionFromShocks; CellP[i].DtCREgyNewInjectionFromShocks -= CellP[j].DtCREgyNewInjectionFromShocks;
#elif defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
        CellP[j].CRShock = CellP[i].CRShock;
        CellP[j].CRShock.remaining = mass_of_new_particle * CellP[i].CRShock.remaining;
        CellP[i].CRShock.remaining -= CellP[j].CRShock.remaining;
#endif
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
        CellP[j].Sink_CR_Energy_Available_For_Injection = mass_of_new_particle * CellP[i].Sink_CR_Energy_Available_For_Injection; CellP[i].Sink_CR_Energy_Available_For_Injection -= CellP[j].Sink_CR_Energy_Available_For_Injection;
#endif
        int k_CRegy; for(k_CRegy=0;k_CRegy<N_CR_PARTICLE_BINS;k_CRegy++) {
            CellP[j].CosmicRayEnergy[k_CRegy] = mass_of_new_particle * CellP[i].CosmicRayEnergy[k_CRegy]; CellP[i].CosmicRayEnergy[k_CRegy] -= CellP[j].CosmicRayEnergy[k_CRegy];
            CellP[j].CosmicRayEnergyPred[k_CRegy] = mass_of_new_particle * CellP[i].CosmicRayEnergyPred[k_CRegy]; CellP[i].CosmicRayEnergyPred[k_CRegy] -= CellP[j].CosmicRayEnergyPred[k_CRegy];
            CellP[j].DtCosmicRayEnergy[k_CRegy] = mass_of_new_particle * CellP[i].DtCosmicRayEnergy[k_CRegy]; CellP[i].DtCosmicRayEnergy[k_CRegy] -= CellP[j].DtCosmicRayEnergy[k_CRegy];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
            CellP[j].CosmicRay_Number_in_Bin[k_CRegy] = mass_of_new_particle * CellP[i].CosmicRay_Number_in_Bin[k_CRegy]; CellP[i].CosmicRay_Number_in_Bin[k_CRegy] -= CellP[j].CosmicRay_Number_in_Bin[k_CRegy];
            CellP[j].DtCosmicRay_Number_in_Bin[k_CRegy] = mass_of_new_particle * CellP[i].DtCosmicRay_Number_in_Bin[k_CRegy]; CellP[i].DtCosmicRay_Number_in_Bin[k_CRegy] -= CellP[j].DtCosmicRay_Number_in_Bin[k_CRegy];
#endif
            CellP[j].CosmicRayFlux[k_CRegy] = CellP[i].CosmicRayFlux[k_CRegy] * mass_of_new_particle; CellP[i].CosmicRayFlux[k_CRegy] -= CellP[j].CosmicRayFlux[k_CRegy];
            CellP[j].CosmicRayFluxPred[k_CRegy] = CellP[i].CosmicRayFluxPred[k_CRegy] * mass_of_new_particle; CellP[i].CosmicRayFluxPred[k_CRegy] -= CellP[j].CosmicRayFluxPred[k_CRegy];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            for(k=0;k<2;k++)
            {
                CellP[j].CosmicRayAlfvenEnergy[k_CRegy][k] = mass_of_new_particle * CellP[i].CosmicRayAlfvenEnergy[k_CRegy][k]; CellP[i].CosmicRayAlfvenEnergy[k_CRegy][k] -= CellP[j].CosmicRayAlfvenEnergy[k_CRegy][k];
                CellP[j].CosmicRayAlfvenEnergyPred[k_CRegy][k] = mass_of_new_particle * CellP[i].CosmicRayAlfvenEnergyPred[k_CRegy][k]; CellP[i].CosmicRayAlfvenEnergyPred[k_CRegy][k] -= CellP[j].CosmicRayAlfvenEnergyPred[k_CRegy][k];
                CellP[j].DtCosmicRayAlfvenEnergy[k_CRegy][k] = mass_of_new_particle * CellP[i].DtCosmicRayAlfvenEnergy[k_CRegy][k]; CellP[i].DtCosmicRayAlfvenEnergy[k_CRegy][k] -= CellP[j].DtCosmicRayAlfvenEnergy[k_CRegy][k];
            }
#endif
        }
#endif

#if defined(GALSF_ISMDUSTCHEM_MODEL) && defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
        int l;
        double total_bin_num, total_bin_mass;
        for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
            for(l=0;l<NUM_ISMDUSTCHEM_SIZE_BINS;l++) {
                total_bin_num = mass_of_new_particle * CellP[i].ISMDustChem_Dust_NumberInBin[k][l]; /* dust grain number conserving */
                total_bin_mass = mass_of_new_particle * get_ISMDustChemEvo_bin_mass(i,k,l, CellP); /* dust grain mass conserving */
                update_ISMDustChemEvo_bin_number_and_slope(j,k,l,total_bin_num,total_bin_mass, CellP); /* update new particle */
                update_ISMDustChemEvo_bin_number_and_slope(i,k,l,total_bin_num,total_bin_mass, CellP); /* update old particle */
            }
        }
#endif
        /* use a better particle shift based on the moment of inertia tensor to place new particles in the direction which is less well-sampled */
#if (NUMDIMS > 1)        
        double norm=0, dp[3]; int m; dp[0]=dp[1]=dp[2]=0;

        // get the eigenvector of NV_T that has the largest eigenvalue (= sparsest sampling direction, if assume equal-mass particles, for our definition of NV_T)
        double nvt[NUMDIMS*NUMDIMS]={0}; for(k=0;k<NUMDIMS;k++) {for(m=0;m<NUMDIMS;m++) {nvt[NUMDIMS*k + m]=CellP[i].NV_T[k][m];}} // auxiliary array to store NV_T in for feeding to the eigen routine
        double eigvals_loc[3]={0}, eigvecs_loc[9]={0};
        eigen_symmetric(nvt, eigvals_loc, eigvecs_loc, NUMDIMS);
        int min_eigvec_index = 0; double max_eigval = -MAX_REAL_NUMBER;
        for(k=0;k<NUMDIMS;k++) {if(eigvals_loc[k] > max_eigval) {max_eigval = eigvals_loc[k]; min_eigvec_index=k;}}
        for(k=0;k<NUMDIMS;k++) {dp[k] = eigvecs_loc[NUMDIMS*min_eigvec_index + k];}
        for(k=0;k<NUMDIMS;k++) {norm += dp[k] * dp[k];}
        if(norm > 0)
        {
            norm = 1/sqrt(norm);
            static constexpr uint64_t SPLIT_AXIS_SIGN_RNG_SALT = gizmo_loop_rng_salt("split_axis_sign");
            double qq = particle_random_number(i, SPLIT_AXIS_SIGN_RNG_SALT, (uint64_t)All.Ti_Current, 0);
            if(qq < 0.5) {norm *= -1.;} // randomly decide which direction along principle axis to orient split (since this is arbitrary, this helps prevent accidental collisions)
            for(k=0;k<NUMDIMS;k++) {dp[k] *= norm;}
            /* project dp onto the isodensity plane (perpendicular to grad_rho): placing daughters on the same
               isodensity surface eliminates the leading O(d . grad_rho) density mismatch between the two daughters,
               which is first-order in d and dominates over the second-order neighbor perturbation the NV_T direction minimizes */
            {
                double grad_rho[3]={0}, grad_rho_norm=0;
                for(k=0;k<NUMDIMS;k++) {grad_rho[k]=CellP[i].Gradients.Density[k]; grad_rho_norm+=grad_rho[k]*grad_rho[k];}
                grad_rho_norm = sqrt(grad_rho_norm);
                if(grad_rho_norm > 0 && CellP[i].Density > 0) {
                    double relative_gradient = grad_rho_norm * P[i].Get_Particle_Size() / CellP[i].Density; // dimensionless: |grad_rho|*dx/rho
                    if(relative_gradient > 0.1) { // non-trivial gradient: project dp onto isodensity plane
                        double dot=0; for(k=0;k<NUMDIMS;k++) {dot += dp[k] * grad_rho[k] / grad_rho_norm;}
                        double dp_perp[3]={0}, perp_norm=0;
                        for(k=0;k<NUMDIMS;k++) {dp_perp[k] = dp[k] - dot*(grad_rho[k]/grad_rho_norm); perp_norm += dp_perp[k]*dp_perp[k];}
                        perp_norm = sqrt(perp_norm);
                        if(perp_norm > 0.1) {for(k=0;k<NUMDIMS;k++) {dp[k] = dp_perp[k] / perp_norm;}} // adopt projected direction; else dp near-parallel to grad_rho, fall through to NV_T direction
                    }
                }
            }
            dx=d_r*dp[0]; dy=d_r*dp[1]; dz=d_r*dp[2];
        }
#endif
        P[i].wakeup = -1; P[j].wakeup = -1; wakeup_sidecar_mark(i); wakeup_sidecar_mark(j); NeedToWakeupParticles_local = 1; /* rather conservative. But we want to update Density and KernelRadius after the particle masses were changed */

    } // closes special operations required only of gas particles

    /* this is allowed to push particles over the 'edges' of periodic boxes, because we will call the box-wrapping routine immediately below.
     but it is important that the periodicity of the box be accounted for in relative positions and that we correct for this before allowing
     any other operations on the particles */
    P[i].Pos[0] += dx; P[j].Pos[0] -= dx; P[i].Pos[1] += dy; P[j].Pos[1] -= dy; P[i].Pos[2] += dz; P[j].Pos[2] -= dz;
    gizmo_mark_position_dirty_indices(&i, 1);   /* the parent moved in place; the daughter is not in the tree until its next build */
#ifdef GENERAL_RELATIVITY
    if(P[i].Type == 0)
    {
        /* the daughters keep the covariant four-velocity u_k = W gamma_kl v^l of the parent, not its coordinate velocity alpha v - beta: the
           momentum S_k V = m h u_k is then conserved exactly whatever the metric at the displaced positions (kicked and predicted states) */
        const struct gr_metric *gp = &(CellP[i].gr);
        Vec3<double> v = Vphys(P[i].Vel, gp), vp = Vphys(CellP[i].VelPred, gp);
        double W = lorentz_factor(gp->gamma, v, gp->limiter), Wp = lorentz_factor(gp->gamma, vp, gp->limiter);
        Vec3<double> u_cov = W*gp->gamma.matvec(v), up_cov = Wp*gp->gamma.matvec(vp);
        set_metric_coefficients(P[i].Pos, &(CellP[i].gr)); set_metric_coefficients(P[j].Pos, &(CellP[j].gr));
        for(int kd = 0; kd < 2; kd++)
        {
            const auto id = (kd == 0) ? i : j; const struct gr_metric *g = &(CellP[id].gr);
            Vec3<double> uu = g->ugamma.matvec(u_cov), uup = g->ugamma.matvec(up_cov);
            P[id].Vel = Vcoord(uu/sqrt(1. + dot(uu, u_cov)), g); CellP[id].VelPred = Vcoord(uup/sqrt(1. + dot(uup, up_cov)), g);
        }
    }
#endif

    /* note: neither particle's TimestepDilationFactor is touched here. Splitting happens between the
       two half-kicks of a step, and the daughter inherits the parent's timebin and Ti_begstep rather
       than being assigned a step of its own, so both are mid-step: changing the factor would leave
       the two half-kicks of that step disagreeing about its physical length. Each picks up its own
       factor at the next timestep assignment. */

#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    P[i].Time_Of_Last_MergeSplit = All.Time; P[j].Time_Of_Last_MergeSplit = All.Time;
#endif
    
    /* we solve this by only calling the merge/split algorithm when we're doing the new domain decomposition */
    
#if defined(MHD_CONSERVE_B_ON_REFINEMENT)
    /* flag cells as having just undergone refinement/derefinement for other subroutines to be aware */
    CellP[j].recent_refinement_flag = CellP[i].recent_refinement_flag = 1;
#endif

    return 1; // completed routine successfully
}



/*! Routine to merge particle 'i' into particle 'j'
    The volumetric quantities (density, pressure, gradients, kernel lengths)
    can be re-estimated after the merger operation. but we need to make sure
    all conserved quantities are appropriately dealt with. This also requires some care, to be
    done appropriately, but is a little bit less sensitive and more well-defined compared to
    particle splitting */
/* where merging i into j puts the survivor: their centre of mass, measured from i across the nearest periodic image (the box wrap
   after the merge pass then folds it into the primary box) */
static Vec3<double> merged_position(int i, int j)
{
    double wt_j = P[j].Mass / (P[j].Mass + P[i].Mass);
    Vec3<double> dp = P[j].Pos - P[i].Pos;
    nearest_xyz(dp,-1);
    return P[i].Pos + dp * wt_j;
}

int merge_particles_ij(int i, int j, double target_share)
{
    int k;
    if(P[i].Mass <= 0)
    {
        P[i].Mass = 0; if(P[i].Type==0) {CellP[i].Mass = P[i].Mass;}
        return 0;
    }
    if(P[j].Mass <= 0)
    {
        P[j].Mass = 0; if(P[j].Type==0) {CellP[j].Mass = P[j].Mass;}
        return 0;
    }
#ifdef GALSF_RESOLVEDISM_RECORDS
    if((P[i].Type==4 && P[i].StarIdx>0) || (P[j].Type==4 && P[j].StarIdx>0)) {return 0;} /* IMF-sampled stars are never merged */
#endif
    double mtot = P[j].Mass + P[i].Mass;
    double wt_i = P[i].Mass / mtot;
    double wt_j = P[j].Mass / mtot;
    
    if(((P[i].Type==0)||(P[j].Type==0)) && (P[j].Type!=P[i].Type)) {printf("WARNING: code is trying to merge a gas cell with a non-gas particle. I dont know how to do this. Exiting the merge subroutine."); fflush(stdout); return 0;}
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    if((P[i].Type==0) && (CellP[i].CompositionType != CellP[j].CompositionType)) {printf("WARNING: code is trying to merge cells of two different materials (CompositionType %d and %d). Exiting the merge subroutine.\n", (int)CellP[i].CompositionType, (int)CellP[j].CompositionType); fflush(stdout); return 0;}
#endif

    int swap_ids = 0; if(P[i].Mass > P[j].Mass) {swap_ids = 1;} /* retain the IDs of the more massive progenitor */
#ifdef SINK_WIND_SPAWN
    if(P[i].ID == All.SpawnedWindCellID) {swap_ids = 0;} /* don't copy an agn wind id */
    if(P[j].ID == All.SpawnedWindCellID) {
        P[j].ID = All.SpawnedWindCellID + 1; /* offset this to avoid checks through code */
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
        if(P[j].Type == 0) {CellP[j].SpawnedEjectaOrigin = 0;}
#endif
    }
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
    if(P[i].Type == 0 && P[i].ID == All.SpawnedWindCellID) {CellP[i].SpawnedEjectaOrigin = 0;}
#endif
#endif
    if(swap_ids) {P[j].ID=P[i].ID; P[j].ID_child_number=P[i].ID_child_number; P[j].ID_generation=P[i].ID_generation;} /* swap the ids so save the desired set */
    domain_merge_work_history(i, j);
    
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
    if(P[i].Type==4 && P[j].Type==P[i].Type) /* identify a star-star merger, need to update the effective size -before- updating anything else */
    {
        double m_i=P[i].Mass, m_j=P[j].Mass, dr_i=P[i].StarParticleEffectiveSize*All.cf_atime, dr_j=P[j].StarParticleEffectiveSize*All.cf_atime;
        Vec3<double> dp_star = (P[j].Pos - P[i].Pos) * All.cf_atime; double dr2_ij = dp_star.norm_sq(); // ij position separation (physical units)
        Vec3<double> dv_star = (P[j].Vel - P[i].Vel) / All.cf_atime; double dv2_ij = dv_star.norm_sq(); // ij velocity separation (physical units)
        double phi_prefac=2.01887, phi_tot=-All.G*(0.5*phi_prefac*m_i*m_i/dr_i + 0.5*phi_prefac*m_j*m_j/dr_j + m_i*m_j/sqrt(dr_i*dr_i + dr_j*dr_j + dr2_ij)); // estimate the total gravitational energy of the system here; the '0.5' in phi_prefac accounts for assuming each is virialized, so will sum such that only 1/2 of the potential adds to the total; note phi_prefac is the integral over the kernel functions. its pre-computed here for the cubic spline default choice with this module, but can in general be numerically computed from the kernel functions, though its not so important as long as you are consistent
        double ke_sum = 0.5 * (m_i*m_j/(m_i+m_j)) * dv2_ij; // kinetic energy sum
        double etot_new = DMIN(phi_tot + ke_sum , 0.5 * (-All.G*0.5*phi_prefac*(m_i*m_i/dr_i + m_j*m_j/dr_j))); // updated total energy -- don't let it get too close to zero or positive or this will give a bogus result for the final softening
        double dr_new = -0.5 * All.G*phi_prefac*mtot*mtot / etot_new;  /* solve etot_new = -0.5*All.G*phi_prefac*m_sum*m_sum/dr_new */
        P[j].StarParticleEffectiveSize = dr_new; // particle i will be zero'd out
    }
#endif
    
    // block for merging non-gas particles (much simpler, assume collisionless)
    if((P[i].Type>0)&&(P[j].Type>0))
    {
        Vec3<double> p_old_i = P[i].Vel * P[i].Mass;
        Vec3<double> p_old_j = P[j].Vel * P[j].Mass;
        P[j].Pos = merged_position(i, j); // center-of-mass conserving //
        P[j].Vel = P[j].Vel * wt_j + P[i].Vel * wt_i; // momentum-conserving //
        P[j].GravAccel = P[j].GravAccel * wt_j + P[i].GravAccel * wt_i; // force-conserving //
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
        P[j].GravAccel_Retained = P[j].GravAccel_Retained * wt_j + P[i].GravAccel_Retained * wt_i;
#endif
#ifdef PMGRID
        P[j].GravPM = P[j].GravPM * wt_j + P[i].GravPM * wt_i; // force-conserving //
#endif
        P[j].KernelRadius = pow(pow(P[j].KernelRadius,NUMDIMS)+pow(P[i].KernelRadius,NUMDIMS),1.0/NUMDIMS); // volume-conserving to leading order //
        gizmo_mark_kernel_radius_dirty_indices(&j, 1); /* survivor h changed: mark h-dirty across all caches */
#ifdef METALS
        for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = wt_j*P[j].Metallicity[k] + wt_i*P[i].Metallicity[k];} // metal-mass conserving (includes nuclear species) //
#endif
#ifdef GALSF
        if(P[i].Type==4 && P[j].Type==4) // couple extra potentially-important fields to carry for star particles
        {
#ifdef STELLAR_DILATION_LOCAL_FRAME
            P[j].vel_of_nearest_special = P[j].vel_of_nearest_special * wt_j + P[i].vel_of_nearest_special * wt_i;
            P[j].acc_of_nearest_special = P[j].acc_of_nearest_special * wt_j + P[i].acc_of_nearest_special * wt_i;
            P[j].StellarDilationCharAccel = P[j].StellarDilationCharAccel * wt_j + P[i].StellarDilationCharAccel * wt_i;
            P[j].StellarDilationBoundWeight = P[j].StellarDilationBoundWeight * wt_j + P[i].StellarDilationBoundWeight * wt_i;
            P[j].StellarDilationCandidate = DMIN(P[j].StellarDilationCandidate, P[i].StellarDilationCandidate);
            P[j].StellarDilationRadius = DMIN(P[j].StellarDilationRadius, P[i].StellarDilationRadius);
#endif
#ifdef GALSF_FB_MECHANICAL_SNE_SPAWN
            P[j].unspawned_snia_mass += P[i].unspawned_snia_mass;
            P[j].unspawned_wind_mass += P[i].unspawned_wind_mass;
            P[i].unspawned_snia_mass = P[i].unspawned_wind_mass = 0;
#endif
#ifdef GALSF_SFR_IMF_SAMPLING
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
            P[j].TimeDistribOfStarFormation = wt_j*P[j].TimeDistribOfStarFormation + wt_i*P[i].TimeDistribOfStarFormation; // average formation time //
            if(P[i].IMF_NumMassiveStars + P[j].IMF_NumMassiveStars > 0) {
                P[j].IMF_WeightedMeanStellarFormationTime = (P[j].IMF_NumMassiveStars*P[j].IMF_WeightedMeanStellarFormationTime + P[i].IMF_NumMassiveStars*P[i].IMF_WeightedMeanStellarFormationTime)/(P[j].IMF_NumMassiveStars + P[i].IMF_NumMassiveStars);}
            else {
                P[j].IMF_WeightedMeanStellarFormationTime = wt_j*P[j].IMF_WeightedMeanStellarFormationTime + wt_i*P[i].IMF_WeightedMeanStellarFormationTime;} // weight by number of massive stars if we still have any since these are still active and needed for stellar evolution, otherwise weight by mass
#endif
            P[j].IMF_NumMassiveStars += P[i].IMF_NumMassiveStars; // O-star number conserving //
#endif
            P[j].StellarAge = wt_j*P[j].StellarAge + wt_i*P[i].StellarAge; // average formation time //
        }
#endif
        /* finally zero out the particle mass so it will be deleted */
        P[i].Mass = 0;
        P[j].Mass = mtot;
        let_note_particle_slot_dirty_from_father(i);
        let_note_particle_slot_dirty_from_father(j);
        /* (no CellP writes here: this branch is explicitly non-gas; CellP[] is sized All.MaxPartGas and indexing it for non-gas slots is OOB) */
        /* momentum shift for passing to tree (so we know how to move it) */
        P[i].dp += P[i].Vel * P[i].Mass - p_old_i;
        P[j].dp += P[j].Vel * P[j].Mass - p_old_j;
        return 1;
    } // closes merger of non-gas particles, only gas particles will see the blocks below //


    // now we have to deal with gas particle mergers //
    double mass_before_merger_i,mass_before_merger_j,volume_before_merger_i,volume_before_merger_j; mass_before_merger_i=P[i].Mass; mass_before_merger_j=P[j].Mass; volume_before_merger_i=P[i].Mass/CellP[i].Density; volume_before_merger_j=P[j].Mass/CellP[j].Density; // save some numbers for potential use below
    if(P[i].TimeBin < P[j].TimeBin)
    {
        P[j].wakeup = -1; wakeup_sidecar_mark(j); NeedToWakeupParticles_local = 1;
    }
#ifdef GENERAL_RELATIVITY
    /* GR: the rates of the conserved variables add; the merged conserved variables (predicted and kicked states) are the volume-weighted
       sums divided by the volume the survivor will have, V_j + w V_i: the merged cell is not a new cell of volume V_i + V_j, since most of
       the volume of i goes to the other neighbours of i and the survivor inherits only the share w (target_share, computed with the
       candidates; without it, max(V_i, V_j) as in the C/C++ GR code), which leaves u and v unchanged. They are inverted below with the
       metric at the merged position. The entropy proxy log(u) + (1-Gamma) log(rho0) of the merged state may not exceed that of the two
       parents (no artificial heating), nor fall below it (see the entropy floor below). */
    CellP[j].DtMomentum += CellP[i].DtMomentum; CellP[i].DtMomentum = {};
    CellP[j].DtEnergy += CellP[i].DtEnergy; CellP[i].DtEnergy = 0;
    struct gr_conservatives gr_cons_i, gr_cons_j, gr_cons_j_pred;
    double gr_Si_check, gr_Sj_check, gr_ui_tmp, gr_uj_tmp;
    double gr_Vi = P[i].Mass/CellP[i].Density, gr_Vj = P[j].Mass/CellP[j].Density;
    double gr_Vtot = ((target_share >= 0) && (target_share <= 1)) ? gr_Vj + target_share*gr_Vi : DMAX(gr_Vi, gr_Vj);
    /* the survivor inherits the share (V_tot - V_j)/V_i of the volume of i, and the same share of its volume rate */
    CellP[j].DtVolume += DMAX(0., DMIN(1., (gr_Vtot - gr_Vj)/gr_Vi)) * CellP[i].DtVolume; CellP[i].DtVolume = 0;
    {
        struct gr_primitives pr; double W;
        /* predicted states */
        W = gr_primitives_of_cell(i, CellP[i].VelPred, P[i].Mass, gr_Vi, CellP[i].InternalEnergyPred, &pr, P, CellP);
        gr_get_conservative_variables(&pr, &gr_cons_i, W, &(CellP[i].gr));
        gr_Si_check = log(pr.u) + (1.0 - GAMMA_DEFAULT)*log(pr.rho0); gr_ui_tmp = pr.u;
        W = gr_primitives_of_cell(j, CellP[j].VelPred, P[j].Mass, gr_Vj, CellP[j].InternalEnergyPred, &pr, P, CellP);
        gr_get_conservative_variables(&pr, &gr_cons_j_pred, W, &(CellP[j].gr));
        gr_Sj_check = log(pr.u) + (1.0 - GAMMA_DEFAULT)*log(pr.rho0); gr_uj_tmp = pr.u;
        gr_cons_j_pred.D = (gr_cons_j_pred.D*gr_Vj + gr_cons_i.D*gr_Vi)/gr_Vtot;
        gr_cons_j_pred.tau = (gr_cons_j_pred.tau*gr_Vj + gr_cons_i.tau*gr_Vi)/gr_Vtot;
        gr_cons_j_pred.S = (gr_Vj*gr_cons_j_pred.S + gr_Vi*gr_cons_i.S)/gr_Vtot;
        /* kicked states */
        W = gr_primitives_of_cell(i, P[i].Vel, P[i].Mass, gr_Vi, CellP[i].InternalEnergy, &pr, P, CellP);
        gr_get_conservative_variables(&pr, &gr_cons_i, W, &(CellP[i].gr));
        W = gr_primitives_of_cell(j, P[j].Vel, P[j].Mass, gr_Vj, CellP[j].InternalEnergy, &pr, P, CellP);
        gr_get_conservative_variables(&pr, &gr_cons_j, W, &(CellP[j].gr));
        gr_cons_j.D = (gr_cons_j.D*gr_Vj + gr_cons_i.D*gr_Vi)/gr_Vtot;
        gr_cons_j.tau = (gr_cons_j.tau*gr_Vj + gr_cons_i.tau*gr_Vi)/gr_Vtot;
        gr_cons_j.S = (gr_Vj*gr_cons_j.S + gr_Vi*gr_cons_i.S)/gr_Vtot;
    }
#endif
    double dm_i=0,dm_j=0,de_i=0,de_j=0,dm_ij,de_ij;
    Vec3<double> dp_i{}, dp_j{}, dp_ij{};
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    dm_i += CellP[i].DtMass;
    dm_j += CellP[j].DtMass;
#endif
    de_i = P[i].Mass * CellP[i].DtInternalEnergy + dm_i*CellP[i].InternalEnergyPred; /* undo the conversion of hydro_final_operations_and_cleanup, which removed DtMass*InternalEnergyPred */
    de_j = P[j].Mass * CellP[j].DtInternalEnergy + dm_j*CellP[j].InternalEnergyPred;
    dp_i = CellP[i].HydroAccel * P[i].Mass + CellP[i].VelPred * (dm_i / All.cf_atime);
    dp_j = CellP[j].HydroAccel * P[j].Mass + CellP[j].VelPred * (dm_j / All.cf_atime);
    de_i += dot(dp_i, CellP[i].VelPred) / All.cf_atime - 0.5 * dm_i * CellP[i].VelPred.norm_sq() * All.cf_a2inv;
    de_j += dot(dp_j, CellP[j].VelPred) / All.cf_atime - 0.5 * dm_j * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
    dp_ij = dp_i + dp_j;
    dm_ij = dm_i+dm_j;
    de_ij = de_i+de_j;

#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[j].MassTrue += CellP[i].MassTrue;
    CellP[i].MassTrue = 0;
    CellP[j].DtMass=dm_ij;
    CellP[i].DtMass=0;
    CellP[j].dMass = CellP[i].dMass + CellP[j].dMass;
    CellP[i].dMass = 0;
#endif

    /* make sure to update the conserved variables correctly: mass and momentum are easy, energy is non-trivial */
    double egy_old = 0;
    egy_old += mtot * (wt_j*CellP[j].InternalEnergy + wt_i*CellP[i].InternalEnergy); // internal energy //
    /* for periodic boxes, we need to (arbitrarily) pick one position as our coordinate center. we pick i. then everything defined in
        position differences relative to i. the final position will be appropriately box-wrapped after these operations are completed */
    Vec3<double> pos_new = merged_position(i, j);

    egy_old += mtot*wt_j * 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv; // kinetic energy (j) //
    egy_old += mtot*wt_i * 0.5 * P[i].Vel.norm_sq() * All.cf_a2inv; // kinetic energy (i) //
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[j].GravWorkTerm = {}; /* this accumulates per-pair over a hydro pass, so once a merge changes the cell's mass and identity it describes neither parent. The split path zeroes it on both cells for the same reason; keeping only the survivor's while dropping the other's would be arbitrary */
#endif

    /* Internal + kinetic only. The work done relocating the pair to the merged position is deliberately
       NOT included: it would be built from GravAccel, which is not purely gravitational -- depending on
       the build it also carries radiation pressure and other forces -- so treating that dot product as
       gravitational work and thermalizing it is wrong. The relocation is small in any case, and a merged
       pair's mutual self-gravity is negligible by construction, since merging never applies to a bound
       pair such as a binary. */

    /* The same accounting for the PREDICTED state, which carries its own (VelPred, InternalEnergyPred)
       pair and is mass-weighted separately below, so the true-state residual does not balance it. The
       hydro builds its fluxes from the predicted state, so an error there propagates. Captured here,
       before the assignments below overwrite VelPred/InternalEnergyPred. */
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    /* the pair's temperature at the mass-mixed energy, taken from both parents' anchored states before
       anything below overwrites them. Each parent is evaluated at its OWN predicted energy rather than
       read straight off .Temperature: the survivor can be inactive with a many-step-old anchor, and
       reading the cached value alone would silently drop the excursion since it was set. */
    double T_mixed_for_anchor = wt_j*CellP[j].gas_temperature_at_u(CellP[j].InternalEnergyPred)
                              + wt_i*CellP[i].gas_temperature_at_u(CellP[i].InternalEnergyPred);
#endif
    double egy_old_pred = mtot * (wt_j*CellP[j].InternalEnergyPred + wt_i*CellP[i].InternalEnergyPred);
    egy_old_pred += mtot*wt_j * 0.5 * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
    egy_old_pred += mtot*wt_i * 0.5 * CellP[i].VelPred.norm_sq() * All.cf_a2inv;


    CellP[j].InternalEnergy = wt_j*CellP[j].InternalEnergy + wt_i*CellP[i].InternalEnergy;
    CellP[j].InternalEnergyPred = wt_j*CellP[j].InternalEnergyPred + wt_i*CellP[i].InternalEnergyPred;
#if defined(RT_INFRARED) && defined(COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    CellP[j].InternalEnergy_FromIR_Pending = wt_j*CellP[j].InternalEnergy_FromIR_Pending + wt_i*CellP[i].InternalEnergy_FromIR_Pending; /* IR energy not yet given to the cooling solve, mass-weighted like the internal energy */
#endif
    CellP[j].MeanMolecularWeight = wt_j*CellP[j].MeanMolecularWeight + wt_i*CellP[i].MeanMolecularWeight; /* cached composition mixes with the mass, as the other terms do */
    CellP[j].Gamma = wt_j*CellP[j].Gamma + wt_i*CellP[i].Gamma;
#ifdef EOS_ELASTIC
    if(solid_material_is_elastic(CellP[j].CompositionType)) {CellP[j].RecentYieldMemory = DMAX(CellP[j].RecentYieldMemory, CellP[i].RecentYieldMemory);} /* the merged element keeps the tensile correction off if either part was flowing plastically; a gas survivor carries none */
#endif
#if defined(EOS_DAMAGE_POROSITY) && ((EOS_DAMAGE_POROSITY) & 1)
    /* mass-weighted: the merged element's flaw cutoff (TensileFlawsPerMass x mass) is the sum of its parts' (if they came from different
       bodies, which one is lost); its flaw thresholds are redrawn from the survivor's identity, as a split child's are from its own */
    CellP[j].TensileFlawsPerMass = wt_j*CellP[j].TensileFlawsPerMass + wt_i*CellP[i].TensileFlawsPerMass;
#endif
/* the electron and neutral fractions are part of the same cached composition and mix the same way. each
   is declared by whichever of the cooling and photo-ionization modules owns it, so each line carries that
   field's own existence condition; they differ because only the neutral fraction is declared when the
   photo-ionization module runs alongside the CHIMES chemistry. */
#if (defined(COOLING) && !defined(CHIMES)) || (defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION) && !defined(COOLING))
    CellP[j].Ne = wt_j*CellP[j].Ne + wt_i*CellP[i].Ne;
#endif
#if (defined(COOLING) && !defined(CHIMES)) || (defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION))
    CellP[j].HI = wt_j*CellP[j].HI + wt_i*CellP[i].HI;
#endif
#if (defined(RADTRANSFER) && defined(RT_CHEM_PHOTOION)) || (defined(EXTERNAL_CHEMISTRY_REPORTS_SPECIES) && !defined(CHIMES))
    /* the ionization states are a partition of the same nuclei as the neutral fraction above, so they
       have to mix with it or the merged cell holds fractions that no longer sum correctly */
    CellP[j].HII = wt_j*CellP[j].HII + wt_i*CellP[i].HII;
#ifdef RT_CHEM_PHOTOION_HE
    CellP[j].HeI = wt_j*CellP[j].HeI + wt_i*CellP[i].HeI;
    CellP[j].HeII = wt_j*CellP[j].HeII + wt_i*CellP[i].HeII;
    CellP[j].HeIII = wt_j*CellP[j].HeIII + wt_i*CellP[i].HeIII;
#endif
#endif
#ifdef SGCHEM_ACTS_ON_GAS
    for(k = 0; k < SGCHEM_NUM_TRACKED_SPECIES; k++) {CellP[j].TracAbund[k] = wt_j*CellP[j].TracAbund[k] + wt_i*CellP[i].TracAbund[k];} /* per hydrogen nucleus, the same share of every cell's mass */
#endif
#if defined(COOL_GRACKLE) && (COOL_GRACKLE_CHEMISTRY > 0)
    /* grackle's species are fractions of the total mass, so they mix by mass */
    CellP[j].grHI = wt_j*CellP[j].grHI + wt_i*CellP[i].grHI; CellP[j].grHII = wt_j*CellP[j].grHII + wt_i*CellP[i].grHII; CellP[j].grHM = wt_j*CellP[j].grHM + wt_i*CellP[i].grHM;
    CellP[j].grHeI = wt_j*CellP[j].grHeI + wt_i*CellP[i].grHeI; CellP[j].grHeII = wt_j*CellP[j].grHeII + wt_i*CellP[i].grHeII; CellP[j].grHeIII = wt_j*CellP[j].grHeIII + wt_i*CellP[i].grHeIII;
#if (COOL_GRACKLE_CHEMISTRY >= 2)
    CellP[j].grH2I = wt_j*CellP[j].grH2I + wt_i*CellP[i].grH2I; CellP[j].grH2II = wt_j*CellP[j].grH2II + wt_i*CellP[i].grH2II;
#endif
#if (COOL_GRACKLE_CHEMISTRY >= 3)
    CellP[j].grDI = wt_j*CellP[j].grDI + wt_i*CellP[i].grDI; CellP[j].grDII = wt_j*CellP[j].grDII + wt_i*CellP[i].grDII; CellP[j].grHDI = wt_j*CellP[j].grHDI + wt_i*CellP[i].grHDI;
#endif
#endif
#if defined(COOL_MOLECFRAC_NONEQM)
    /* the H2 mass is conserved (the fraction of the hydrogen mass in H2 mixes by mass), and the fraction of the neutral gas the network
       evolves follows from it by the relation the network uses, MolecularMassFraction = (1 - Ne/1.25) * MolecularMassFraction_perNeutralH,
       at the merged Ne; a merged cell cannot hold more H2 than neutral gas */
    {
        double f_neutral = DMIN(1, DMAX(0, 1. - CellP[j].Ne/1.25)), f_H2 = wt_j*CellP[j].MolecularMassFraction + wt_i*CellP[i].MolecularMassFraction;
        CellP[j].MolecularMassFraction_perNeutralH = (f_neutral > 0) ? DMIN(1, f_H2 / f_neutral) : 0;
        CellP[j].MolecularMassFraction = f_neutral * CellP[j].MolecularMassFraction_perNeutralH;
    }
#endif
#ifdef GALSF_RESOLVEDISM_SF_CRITERION
    CellP[j].SingleStarSFCooldown = DMAX(CellP[j].SingleStarSFCooldown, CellP[i].SingleStarSFCooldown); /* the longer remaining cool-down: no cell escapes its cool-down by merging */
    CellP[j].SingleStarSpawnBlock = (CellP[i].SingleStarSpawnBlock || CellP[j].SingleStarSpawnBlock) ? 1 : 0; /* the merged cell's cool-down starts at its next star-formation step if either part's does */
#endif
    Vec3<double> p_old_i = P[i].Vel * P[i].Mass;
    Vec3<double> p_old_j = P[j].Vel * P[j].Mass;
    P[j].Pos = pos_new; // center-of-mass conserving //
    P[j].Vel = P[j].Vel * wt_j + P[i].Vel * wt_i; // momentum-conserving //
    CellP[j].VelPred = CellP[j].VelPred * wt_j + CellP[i].VelPred * wt_i; // momentum-conserving //
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    CellP[j].ParticleVel = CellP[j].ParticleVel * wt_j + CellP[i].ParticleVel * wt_i; /* the merged mesh-generating point: its faces move with this until the next density pass sets it */
#endif
    P[j].GravAccel = P[j].GravAccel * wt_j + P[i].GravAccel * wt_i; // force-conserving //
#ifdef GRAVACCEL_RETAINED_ON_SKIPPED_WALK
    P[j].GravAccel_Retained = P[j].GravAccel_Retained * wt_j + P[i].GravAccel_Retained * wt_i;
#endif
#ifdef PMGRID
    P[j].GravPM = P[j].GravPM * wt_j + P[i].GravPM * wt_i; // force-conserving //
#endif
#ifdef GENERAL_RELATIVITY
    set_metric_coefficients(pos_new, &(CellP[j].gr)); /* the metric at the merged position */
#endif
#ifdef MAGNETIC
    // we evolve the conservative variables VB and Vpsi, these should simply add in particle-merge operations //
    { Vec3<double> B_before_split = (CellP[i].B + CellP[j].B) * (1.0 / (volume_before_merger_i + volume_before_merger_j)); /* calculate the real value of B pre-split to know what we need to correctly re-initialize to once the volume partition can be recomputed. here since VB is the conserved variable explicitly integrated, that gets added with the pre-summation volumes (so we take a volume-weighted mean here) */
    CellP[j].BField_prerefinement = B_before_split; CellP[i].BField_prerefinement = B_before_split; } /* record the real value of B pre-split to know what we need to correctly re-initialize to once the volume partition can be recomputed */
    CellP[j].B += CellP[i].B; CellP[j].BPred += CellP[i].BPred; CellP[j].DtB += CellP[i].DtB; /* simply add conserved quantities */
#ifdef MHD_MODIFIED_GRADIENT
    if(CellP[j].MG_piece_token != 0 && CellP[j].MG_piece_token == CellP[i].MG_piece_token) {   /* same gauge: c at the merged (mass-weighted) position */
        CellP[j].MG_cgcoeff = wt_j * CellP[j].MG_cgcoeff + wt_i * CellP[i].MG_cgcoeff;
    } else {CellP[j].MG_cgcoeff = 0; CellP[j].MG_piece_token = 0;}   /* no common gauge: the merged cell carries no MG state */
    CellP[j].MG_envelope = 0;   /* the merged cell's faces were never part of a solve: no reused correction until the next one */
#endif
    //CellP[j].DtB = CellP[i].DtB = {}; CellP[j].BPred = CellP[j].B; CellP[i].BPred = CellP[i].B; /* zero the time derivatives and cleaning terms: these will be re-calculated self-consistently from the new mesh configuration */
    CellP[j].divB += CellP[i].divB; // CellP[i].divB = CellP[j].divB = 0; /* this is a conserved quantity (volume-integrated) so can simply be added */
#ifdef MHD_NON_IDEAL_EVOLVED_FLUX
    { double wt_vol_i = volume_before_merger_i / (volume_before_merger_i + volume_before_merger_j), wt_vol_j = 1. - wt_vol_i; /* the evolved non-ideal field is intensive (not volume-integrated): volume-weighted mean */
    CellP[j].NonIdealMHDFlux = wt_vol_j * CellP[j].NonIdealMHDFlux + wt_vol_i * CellP[i].NonIdealMHDFlux;
    CellP[j].NonIdealMHDFluxPred = wt_vol_j * CellP[j].NonIdealMHDFluxPred + wt_vol_i * CellP[i].NonIdealMHDFluxPred; }
#endif
#ifdef DIVBCLEANING_DEDNER
    CellP[j].Phi += CellP[i].Phi; CellP[j].PhiPred += CellP[i].PhiPred; CellP[j].DtPhi += CellP[i].DtPhi; CellP[j].DtB_PhiCorr += CellP[i].DtB_PhiCorr; /* on a merge, can simply add all of these conservative quantities */
    //CellP[i].Phi = CellP[i].PhiPred = CellP[i].DtPhi = CellP[j].Phi = CellP[j].PhiPred = CellP[j].DtPhi = 0; CellP[i].DtB_PhiCorr = CellP[j].DtB_PhiCorr = {}; /* zero the time derivatives and cleaning terms: these will be re-calculated self-consistently from the new mesh configuration */
#endif
#endif

#ifdef GENERAL_RELATIVITY
    {
        /* the primitives of the merged cell from the merged conserved variables (predicted, then kicked) */
        /* entropy floor: if the inversion fails or the merged entropy proxy falls below the smaller of the parents', the state is re-inverted
           from D and S_j at the internal energy of the lower-entropy parent (as the cap below uses that of the higher-entropy one): tau is
           then not conserved */
        struct gr_primitives pr, pr_floor; struct gr_conservatives cons_floor;
        const double S_lo = DMIN(gr_Si_check, gr_Sj_check), u_lo = (gr_Si_check < gr_Sj_check) ? gr_ui_tmp : gr_uj_tmp;
        double res_con2prim = gr_get_primitive_variables(&gr_cons_j_pred, &pr, &(CellP[j].gr), CellP[j].gr.limiter);
        double Schild = (res_con2prim >= 0) ? log(pr.u) + (1.0 - GAMMA_DEFAULT)*log(pr.rho0) : -MAX_REAL_NUMBER;
        int floor_used = 0;
        if(!(Schild >= S_lo))
        {
            pr_floor.v = Vphys(CellP[j].VelPred, &(CellP[j].gr)); /* initial guess: the mass-weighted velocity */
            res_con2prim = gr_drift_reinvert(&gr_cons_j_pred, u_lo, GAMMA_DEFAULT, &(CellP[j].gr), CellP[j].gr.limiter, &pr_floor, &cons_floor);
            pr = pr_floor; Schild = S_lo; floor_used = 1;
        }
        if(res_con2prim < 0) {printf("Warning: failed inversion with code %g in merge/split\n", res_con2prim); endrun(2488);}
        CellP[j].VelPred = Vcoord(pr.v, &(CellP[j].gr));
        CellP[j].InternalEnergyPred = pr.u;
        res_con2prim = gr_get_primitive_variables(&gr_cons_j, &pr, &(CellP[j].gr), CellP[j].gr.limiter);
        if(floor_used || (res_con2prim < 0) || !(log(pr.u) + (1.0 - GAMMA_DEFAULT)*log(pr.rho0) >= S_lo))
        {
            pr_floor.v = Vphys(P[j].Vel, &(CellP[j].gr));
            res_con2prim = gr_drift_reinvert(&gr_cons_j, u_lo, GAMMA_DEFAULT, &(CellP[j].gr), CellP[j].gr.limiter, &pr_floor, &cons_floor);
            pr = pr_floor;
        }
        if(res_con2prim < 0) {printf("Warning: failed inversion with code %g in merge/split\n", res_con2prim); endrun(2488);}
        P[j].Vel = Vcoord(pr.v, &(CellP[j].gr));
        CellP[j].InternalEnergy = pr.u;
        /* the rates are recomputed by the next kick/predict */
        CellP[j].HydroAccel = {}; CellP[j].DtInternalEnergy = 0;
        /* no artificial entropy increase */
        if(Schild > DMAX(gr_Si_check, gr_Sj_check))
        {
            CellP[j].InternalEnergyPred = (gr_Si_check > gr_Sj_check) ? gr_ui_tmp : gr_uj_tmp;
            CellP[j].InternalEnergy = CellP[j].InternalEnergyPred;
        }
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
        CellP[j].Temperature = T_mixed_for_anchor; CellP[j].u_anchor = CellP[j].InternalEnergyPred;
#endif
        (void) egy_old; (void) egy_old_pred; (void) de_ij; (void) dp_ij; (void) dm_ij;
    }
#else
    /* correct our 'guess' for the internal energy with the residual from exact energy conservation.
       The merge sets the new velocity momentum-conservingly, so the pair's COM-frame kinetic energy
       (1/2)*mu*|dv|^2 leaves the kinetic budget; returning it here as heat is what makes the operation
       energy-conserving. */
    double egy_new = mtot * CellP[j].InternalEnergy + mtot * 0.5 * P[j].Vel.norm_sq() * All.cf_a2inv;
    egy_new = (egy_old - egy_new) / mtot; /* this residual needs to be put into the thermal energy */
    if(egy_new < -0.5*CellP[j].InternalEnergy) egy_new = -0.5 * CellP[j].InternalEnergy;
    double egy_new_pred = mtot * CellP[j].InternalEnergyPred + mtot * 0.5 * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
    egy_new_pred = (egy_old_pred - egy_new_pred) / mtot;
    if(egy_new_pred < -0.5*CellP[j].InternalEnergyPred) egy_new_pred = -0.5 * CellP[j].InternalEnergyPred;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    double u_mixed_for_anchor = CellP[j].InternalEnergyPred; /* the mass-mixed predicted energy, before the residual below moves it */
#endif
    CellP[j].InternalEnergy += egy_new; CellP[j].InternalEnergyPred += egy_new_pred;
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    /* Anchor the merged cell at the mixed state, NOT at the post-residual energy: the residual is the
       merge's thermalized kinetic energy, and leaving it outside the anchor is what lets the anchored
       read report the temperature rise it causes. The next cooling or EOS solve replaces this local
       estimate with an exact thermochemical state and re-anchors there. */
    CellP[j].Temperature = T_mixed_for_anchor; CellP[j].u_anchor = u_mixed_for_anchor;
#endif
    if(CellP[j].InternalEnergyPred<0.5*CellP[j].InternalEnergy) CellP[j].InternalEnergyPred=0.5*CellP[j].InternalEnergy;


    // now use the conserved variables to correct the derivatives to primitive variables //
    de_ij -= dm_ij * CellP[j].InternalEnergyPred;
    CellP[j].HydroAccel = (dp_ij - CellP[j].VelPred * (dm_ij / All.cf_atime)) * (1.0 / mtot);
    de_ij -= mtot * dot(CellP[j].VelPred, CellP[j].HydroAccel) / All.cf_atime + 0.5 * dm_ij * CellP[j].VelPred.norm_sq() * All.cf_a2inv;
    CellP[j].DtInternalEnergy = de_ij / mtot; /* de_ij is the merged cell's total energy rate: the kick wants the rate per unit mass, as HydroAccel above */
#endif /* GENERAL_RELATIVITY */
    // to be conservative adopt the maximum signal velocity and kernel length //
#ifdef GENERAL_RELATIVITY
    CellP[j].MaxSignalVel = (CellP[j].MaxSignalVel + CellP[i].MaxSignalVel)/(1 + 0.25*CellP[j].MaxSignalVel*CellP[i].MaxSignalVel); /* relativistic composition of the two signal speeds */
#else
    CellP[j].MaxSignalVel = sqrt(CellP[j].MaxSignalVel*CellP[j].MaxSignalVel + CellP[i].MaxSignalVel*CellP[i].MaxSignalVel); /* need to be conservative */
#endif
    P[j].KernelRadius = pow(pow(P[j].KernelRadius,NUMDIMS)+pow(P[i].KernelRadius,NUMDIMS),1.0/NUMDIMS); /* sum the volume of the two particles */
    gizmo_mark_kernel_radius_dirty_indices(&j, 1); /* survivor h changed: mark h-dirty across all caches */
    CellP[j].ConditionNumber = CellP[j].ConditionNumber + CellP[i].ConditionNumber; /* sum to be conservative */
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    CellP[j].MaxKineticEnergyNgb = DMAX(CellP[j].MaxKineticEnergyNgb,CellP[i].MaxKineticEnergyNgb); /* for the entropy/energy switch condition */
#endif
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS)
    if(CellP[i].ElasticImpedanceNeighbour) {CellP[j].ElasticImpedanceNeighbour = 1;} /* the merged cell covers both volumes: keep the timestep cap if either was beside a solid */
#endif
#ifdef SOLID_OWN_VELOCITY_GRADIENT
    if(CellP[i].SolidBesideGas && !CellP[j].SolidBesideGas) {CellP[j].SolidBesideGas = 1; CellP[j].SolidVelocityDivergence = CellP[i].SolidVelocityDivergence;} /* and keep its own integrated volume until its next gradient pass */
#endif
#ifdef HYDRO_EXPLICITLY_INTEGRATE_VOLUME
    {   /* the merged cell's integrated density: the two masses over the two integrated volumes (a cell beside gas never relaxes it back) */
        double rho_explicit_i = CellP[i].Density_ExplicitInt, rho_explicit_j = CellP[j].Density_ExplicitInt;
        if(rho_explicit_i > 0 && rho_explicit_j > 0) {CellP[j].Density = CellP[j].Density_ExplicitInt = (mass_before_merger_i + mass_before_merger_j) / (mass_before_merger_i/rho_explicit_i + mass_before_merger_j/rho_explicit_j);}
    }
#endif
#ifdef HYDRO_EXPLICIT_SWEPT_VOLUME
    {   /* extensive swept volumes and pending increments add on merge, preserving total volume and merged density */
        const double vi_exp = (CellP[i].Volume_ExplicitInt > 0) ? (double)CellP[i].Volume_ExplicitInt : volume_before_merger_i;
        const double vj_exp = (CellP[j].Volume_ExplicitInt > 0) ? (double)CellP[j].Volume_ExplicitInt : volume_before_merger_j;
        const double vtot_exp = vi_exp + vj_exp;
        CellP[j].Volume_ExplicitInt = vtot_exp;
        CellP[j].Volume_Pred = vtot_exp;
        CellP[j].Volume_Target = ((CellP[i].Volume_Target > 0) ? (double)CellP[i].Volume_Target : volume_before_merger_i)
                               + ((CellP[j].Volume_Target > 0) ? (double)CellP[j].Volume_Target : volume_before_merger_j);
        CellP[j].DtVolume += CellP[i].DtVolume;
        CellP[j].dVolume += CellP[i].dVolume;
        CellP[i].Volume_ExplicitInt = 0;
        CellP[i].Volume_Pred = 0;
        CellP[i].Volume_Target = 0;
        CellP[i].DtVolume = 0;
        CellP[i].dVolume = 0;
        if(vtot_exp > 0) {CellP[j].Density = (mass_before_merger_i + mass_before_merger_j) / vtot_exp;}
    }
#endif
#ifdef HYDRO_EXACT_FACE_CLOSURE
    /* merged cell's face topology changed: clear closure potentials until next closure projection */
    CellP[j].FaceClosurePhi[0] = CellP[j].FaceClosurePhi[1] = CellP[j].FaceClosurePhi[2] = 0;
    CellP[i].FaceClosurePhi[0] = CellP[i].FaceClosurePhi[1] = CellP[i].FaceClosurePhi[2] = 0;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    for(int ka = 0; ka < 3; ka++) for(int kb = 0; kb < 3; kb++) {
        CellP[j].FaceClosureLambda[ka][kb] = 0;
        CellP[i].FaceClosureLambda[ka][kb] = 0;
    }
#endif
#endif

    // below, we need to take care of additional physics //
#if defined(RADTRANSFER)
    int k_dir;
    for(k=0;k<N_RT_FREQ_BINS;k++)
    {
        CellP[j].ET[k] = wt_j * CellP[j].ET[k] + wt_i * CellP[i].ET[k];
#if !(defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH))
        CellP[j].Rad_E_gamma[k] = CellP[j].Rad_E_gamma[k] + CellP[i].Rad_E_gamma[k]; /* this is a photon number, so its conserved (we simply add) */
#if defined(RT_EVOLVE_ENERGY)
        CellP[j].Rad_E_gamma_Pred[k] = CellP[j].Rad_E_gamma_Pred[k] + CellP[i].Rad_E_gamma_Pred[k];
        CellP[j].Dt_Rad_E_gamma[k] = CellP[j].Dt_Rad_E_gamma[k] + CellP[i].Dt_Rad_E_gamma[k];
#endif
#endif
#if defined(RT_EVOLVE_FLUX)
        for(k_dir=0;k_dir<3;k_dir++)
        {
            CellP[j].Rad_Flux[k][k_dir] = CellP[j].Rad_Flux[k][k_dir] + CellP[i].Rad_Flux[k][k_dir];
            CellP[j].Rad_Flux_Pred[k][k_dir] = CellP[j].Rad_Flux_Pred[k][k_dir] + CellP[i].Rad_Flux_Pred[k][k_dir];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
            CellP[j].Dt_Rad_Flux[k][k_dir] = CellP[j].Dt_Rad_Flux[k][k_dir] + CellP[i].Dt_Rad_Flux[k][k_dir];
#endif
        }
#endif
#ifdef RT_EVOLVE_INTENSITIES
        for(k_dir=0;k_dir<N_RT_INTENSITY_BINS;k_dir++)
        {
            CellP[j].Rad_Intensity[k][k_dir] = CellP[j].Rad_Intensity[k][k_dir] + CellP[i].Rad_Intensity[k][k_dir];
            CellP[j].Rad_Intensity_Pred[k][k_dir] = CellP[j].Rad_Intensity_Pred[k][k_dir] + CellP[i].Rad_Intensity_Pred[k][k_dir];
            CellP[j].Dt_Rad_Intensity[k][k_dir] = CellP[j].Dt_Rad_Intensity[k][k_dir] + CellP[i].Dt_Rad_Intensity[k][k_dir];
        }
#endif
    }
#endif
#ifdef CHIMES
    double wt_h_i, wt_h_j; // Ratio of hydrogen mass fractions.
#ifdef COOL_METAL_LINES_BY_SPECIES
    wt_h_i = 1.0 - (P[i].Metallicity[0] + P[i].Metallicity[1]);
    wt_h_j = 1.0 - (P[j].Metallicity[0] + P[j].Metallicity[1]);
#else
    wt_h_i = 1.0;
    wt_h_j = 1.0;
#endif
    /* abundances are per hydrogen nucleus, so the parents mix by their hydrogen mass and the sum is divided by the merged hydrogen mass */
    for (k = 0; k < ChimesGlobalVars.totalNumberOfSpecies; k++) {ChimesGasVars[j].abundances[k] = (ChimesFloat) (((ChimesGasVars[j].abundances[k] * wt_j * wt_h_j) + (ChimesGasVars[i].abundances[k] * wt_i * wt_h_i)) / ((wt_j * wt_h_j) + (wt_i * wt_h_i)));}
#endif // CHIMES
#ifdef METALS
    for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = wt_j*P[j].Metallicity[k] + wt_i*P[i].Metallicity[k];} /* metal-mass conserving (includes nuclear species) */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    for(k=0;k<NUM_ISMDUSTCHEM_ELEMENTS;k++) {CellP[j].ISMDustChem_Dust_Metal[k] = wt_j*CellP[j].ISMDustChem_Dust_Metal[k] + wt_i*CellP[i].ISMDustChem_Dust_Metal[k];} /* dust-mass conserving */
    for(k=0;k<NUM_ISMDUSTCHEM_SOURCES;k++) {CellP[j].ISMDustChem_Dust_Source[k] = wt_j*CellP[j].ISMDustChem_Dust_Source[k] + wt_i*CellP[i].ISMDustChem_Dust_Source[k];} /* dust source-mass conserving */
    for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {CellP[j].ISMDustChem_Dust_Species[k] = wt_j*CellP[j].ISMDustChem_Dust_Species[k] + wt_i*CellP[i].ISMDustChem_Dust_Species[k];} /* dust species-mass conserving */
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
    int l;
    double total_bin_num, total_bin_mass;
    for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
        for(l=0;l<NUM_ISMDUSTCHEM_SIZE_BINS;l++) {
            total_bin_num = CellP[j].ISMDustChem_Dust_NumberInBin[k][l] + CellP[i].ISMDustChem_Dust_NumberInBin[k][l]; /* dust grain bin number conserving */
            total_bin_mass = get_ISMDustChemEvo_bin_mass(j,k,l, CellP) + get_ISMDustChemEvo_bin_mass(i,k,l, CellP); /* dust grain bin mass conserving */
            update_ISMDustChemEvo_bin_number_and_slope(j,k,l,total_bin_num,total_bin_mass, CellP);
        }
    }
#endif
#endif
#endif
#ifdef CHIMES
#if defined(METALS) && defined(COOL_METAL_LINES_BY_SPECIES)
    chimes_update_element_abundances(j, P, CellP); /* the merged metallicity sets the element abundances the chemistry, and its mean molecular weight, use */
#endif
    chimes_cache_solved_state(j, CellP[j].InternalEnergy, CellP); /* the merged cell's chemistry, from the abundances and elements just mixed, at the energy it now holds */
#elif defined(COOL_GRACKLE) && (COOL_GRACKLE_CHEMISTRY > 0)
    grackle_cache_species_state(j); /* the merged cell's cached species, from grackle's species and the metallicity just mixed */
#endif
#if defined(SINK_THERMALFEEDBACK)
    CellP[j].Injected_Sink_Energy += CellP[i].Injected_Sink_Energy; /* pending energy (not specific): the survivor keeps both */
#endif
#ifdef COSMIC_RAY_FLUID
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 1)
    CellP[j].DtCREgyNewInjectionFromShocks += CellP[i].DtCREgyNewInjectionFromShocks;
#elif defined(CRFLUID_INJECTION_AT_SHOCKS) && (CRFLUID_INJECTION_AT_SHOCKS == 2)
    {
        auto &src = CellP[i].CRShock;
        auto &dst = CellP[j].CRShock;
        const double e_src = src.available(All.Ti_Current), e_dst = dst.available(All.Ti_Current);
        dst.accepted_expiry = DMAX(src.accepted_expiry, dst.accepted_expiry);
        if(e_src > 0. && e_dst > 0.) {
            const double total = e_src + e_dst;
            dst.speed = (e_src / total) * src.speed + (e_dst / total) * dst.speed;
            dst.expiry = DMIN(src.expiry, dst.expiry);
            dst.remaining = total;
        } else if(e_src > 0.) {
            dst.remaining = e_src;
            dst.speed = src.speed;
            dst.expiry = src.expiry;
        } else if(!(e_dst > 0.)) {
            dst.clear_balance();
        }
        src = {};
    }
#endif
#if defined(SINK_CR_INJECTION_AT_TERMINATION)
    CellP[j].Sink_CR_Energy_Available_For_Injection += CellP[i].Sink_CR_Energy_Available_For_Injection;
#endif
    int k_CRegy; for(k_CRegy=0;k_CRegy<N_CR_PARTICLE_BINS;k_CRegy++)
    {
        CellP[j].CosmicRayEnergy[k_CRegy] += CellP[i].CosmicRayEnergy[k_CRegy];
        CellP[j].CosmicRayEnergyPred[k_CRegy] += CellP[i].CosmicRayEnergyPred[k_CRegy];
        CellP[j].DtCosmicRayEnergy[k_CRegy] += CellP[i].DtCosmicRayEnergy[k_CRegy];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
        CellP[j].CosmicRay_Number_in_Bin[k_CRegy] += CellP[i].CosmicRay_Number_in_Bin[k_CRegy];
        CellP[j].DtCosmicRay_Number_in_Bin[k_CRegy] += CellP[i].DtCosmicRay_Number_in_Bin[k_CRegy];
#endif
        CellP[j].CosmicRayFlux[k_CRegy] += CellP[i].CosmicRayFlux[k_CRegy];
        CellP[j].CosmicRayFluxPred[k_CRegy] += CellP[i].CosmicRayFluxPred[k_CRegy];
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        int kAlfDir; for(kAlfDir=0; kAlfDir<2; kAlfDir++) {
            CellP[j].CosmicRayAlfvenEnergy[k_CRegy][kAlfDir] += CellP[i].CosmicRayAlfvenEnergy[k_CRegy][kAlfDir];
            CellP[j].CosmicRayAlfvenEnergyPred[k_CRegy][kAlfDir] += CellP[i].CosmicRayAlfvenEnergyPred[k_CRegy][kAlfDir];
            CellP[j].DtCosmicRayAlfvenEnergy[k_CRegy][kAlfDir] += CellP[i].DtCosmicRayAlfvenEnergy[k_CRegy][kAlfDir];
        }
#endif
    }
#endif

#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
    P[i].Time_Of_Last_MergeSplit = All.Time; P[j].Time_Of_Last_MergeSplit = All.Time;
#endif
    
    /* finally zero out the particle mass so it will be deleted */
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    {
#ifdef CBE_INTEGRATOR_DUST
        CellP[j].CBE_GrainNumber += CellP[i].CBE_GrainNumber;
        CellP[j].CBE_GrainNumber_dt += CellP[i].CBE_GrainNumber_dt;
#if defined(CBE_INTEGRATOR_DUST) && defined(GRAIN_EVOLUTION)
        for(int s=0;s<GRAIN_NUM_SPECIES;s++) {
            CellP[j].CBE_DustSpeciesMass[s] += CellP[i].CBE_DustSpeciesMass[s];
            CellP[j].CBE_DustSpeciesMass_dt[s] += CellP[i].CBE_DustSpeciesMass_dt[s];
        }
#endif
#endif
        double Q_i[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
        double Q_j[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
        cbe_build_flux_frame_Q_from_canonical_moments(CellP[i].CBE_basis_moments,
                                                       volume_before_merger_i,
                                                       All.cf_a3inv, All.cf_atime, Q_i);
        cbe_build_flux_frame_Q_from_canonical_moments(CellP[j].CBE_basis_moments,
                                                       volume_before_merger_j,
                                                       All.cf_a3inv, All.cf_atime, Q_j);
        int match_i_to_j[CBE_INTEGRATOR_NBASIS];
        const double vface[3] = {0,0,0};
        cbe_build_pair_matching(Q_i, Q_j, match_i_to_j, (int *)0,
                                (int *)0, (const double *)0, (const double *)0, vface);
        for(int b = 0; b < CBE_INTEGRATOR_NBASIS; b++) {
            const int match = match_i_to_j[b];
            for(int m = 0; m < CBE_INTEGRATOR_NMOMENTS; m++) {
                CellP[j].CBE_basis_moments[match][m] += CellP[i].CBE_basis_moments[b][m];
                CellP[j].CBE_basis_moments_dt[match][m] += CellP[i].CBE_basis_moments_dt[b][m];
            }
            CellP[j].CBE_basis_out_mass_dt[match] += CellP[i].CBE_basis_out_mass_dt[b];
        }
        cbe_repair_absolute_basis_states(CellP[j].CBE_basis_moments,
                                         All.CBEMassEffFloor);
        cbe_sync_gas_pred_to_conserved(CellP[j]);
#ifdef CBE_INTEGRATOR_DUST
        double merged_dust_mass=0;
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) merged_dust_mass+=DMAX(CellP[j].CBE_basis_moments[kb][0],0.0);
        if(merged_dust_mass>0 && CellP[j].CBE_GrainNumber>0)
            P[j].Grain_Size=(MyFloat)DMAX(All.Grain_Size_Min,pow(merged_dust_mass/CellP[j].CBE_GrainNumber,1.0/3.0));
#ifdef GRAIN_EVOLUTION
        if(merged_dust_mass>0) for(int s=0;s<GRAIN_NUM_SPECIES;s++)
            P[j].Composition[s]=(MyFloat)(DMAX(0.0,CellP[j].CBE_DustSpeciesMass[s])/merged_dust_mass);
#endif
#endif
        cbe_on_gas_cell_destroy(i);
    }
#endif
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
        double row[9]; for(int km=0;km<9;km++) { CellP[j].CBE_Rad_moments[kf][kb][km]+=CellP[i].CBE_Rad_moments[kf][kb][km]; row[km]=CellP[j].CBE_Rad_moments[kf][kb][km]; CellP[j].CBE_Rad_moments_dt[kf][kb][km]+=CellP[i].CBE_Rad_moments_dt[kf][kb][km]; }
        cbe_rad_repair_row(row); for(int km=0;km<9;km++) CellP[j].CBE_Rad_moments[kf][kb][km]=CellP[j].CBE_Rad_moments_pred[kf][kb][km]=row[km];
    }
#ifdef RT_INFRARED
    for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) { CellP[j].CBE_Rad_IR_S[kb]+=CellP[i].CBE_Rad_IR_S[kb]; CellP[j].CBE_Rad_IR_S_pred[kb]=CellP[j].CBE_Rad_IR_S[kb]; CellP[j].CBE_Rad_IR_S_dt[kb]+=CellP[i].CBE_Rad_IR_S_dt[kb]; }
#endif
    cbe_rad_publish_bridge(j,P,CellP);
#endif
    P[i].Mass = 0; CellP[i].Mass = P[i].Mass;
    P[j].Mass = mtot; CellP[j].Mass = P[j].Mass;
    let_note_particle_slot_dirty_from_father(i);
    let_note_particle_slot_dirty_from_father(j);
    /* momentum shift for passing to tree (so we know how to move it) */
    P[i].dp += P[i].Vel * P[i].Mass - p_old_i;
    P[j].dp += P[j].Vel * P[j].Mass - p_old_j;
#ifdef GENERAL_RELATIVITY
    CellP[j].Density = mtot/gr_Vtot; /* the volume assumed by the merge above, V_j + w V_i, until the next density pass (the C/C++ GR code guessed mtot/h^3) */
#endif
    /* call the pressure routine to re-calculate pressure (and sound speeds) as needed */
    refresh_eos_and_project(j, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
#if defined(MHD_CONSERVE_B_ON_REFINEMENT)
    /* flag cells as having just undergone refinement/derefinement for other subroutines to be aware */
    CellP[j].recent_refinement_flag = CellP[i].recent_refinement_flag = 1;
#endif
    return 1;
}


/*!
  This routine swaps the location of two pointers/indices (either to a node or to a particle) in the treewalk needed for neighbor searches and gravity.
  This should be run if you are messing around with the indices of things but don't intend to do a whole treebuild after. - MYG
 */

/* The MAINTAIN_TREE_IN_REARRANGE fixups below rewrite host/AoS node pointers
 * (Nodes[no].u.d.{nextnode,sibling}) on the existing tree between full builds.
 * The GPU gravity walk reads node nextnode/sibling from the SoA mirror, so each
 * node-pointer write must update both AoS and SoA.  (Particle Nextnode[] is
 * aliased into the SoA, so particle/pseudo writes need no explicit mirror.) */
static inline void rearrange_set_node_nextnode(int no, int v){ Nodes[no].u.d.nextnode = v; gpu_set_soa_nextnode(no, v); }
static inline void rearrange_set_node_sibling (int no, int v){ Nodes[no].u.d.sibling  = v; gpu_set_soa_sibling (no, v); }

namespace {

/* Batched standing-tree walk-pointer repair for MAINTAIN_TREE_IN_REARRANGE.
 *
 * The legacy swap_treewalk_pointers / remove_particle_from_treewalk chased the
 * full linked list from the root once per particle move/deletion (O(N_tree)
 * pointer-chasing serial work per op, costing 2-7 s per sink spawn on firebig).
 *
 * This batch composes any sequence of swap(a, b) and remove(r) operations into
 * a sparse target-value map F(old) -> new plus exact per-slot Nextnode values
 * next_cur[x] for every touched particle slot x in S, keeping Father[] and
 * source_reach_map updated immediately. On flush(), one parallel pass
 * over Nextnode[0..part_scan_end), pseudo-particle Nextnode[TreeParticleSlots..
 * TreeParticleSlots+NTopleaves), local Nodes_base[0..Numnodestree), and foreign
 * Nodes_base[MaxNodes..MaxNodes+Numforeignnodes) applies F(v) with a fast
 * [min_k, max_k] reject (touching only the few matching entries), then writes
 * back Nextnode[x] = next_cur[x] for x in S. */
struct TreeRearrangeBatch {
    struct SlotEntry {
        int slot;
        int map_val;   /* F(slot): current target for any original pointer equal to `slot` */
        int next_cur;  /* exact current Nextnode[slot] reflecting all ops recorded so far */
    };
    struct MapPair {
        int key;
        int val;
    };

    static constexpr size_t AUTO_FLUSH_SLOTS = 2048;
    int part_scan_end;
    bool failed;
    bool zc_overflow;
    bool mfv_dead_removed;
    ZcRearrangeSummary *zc_track;
    std::unordered_map<int, int> cur_to_orig;
    std::unordered_set<int> removed_orig;
    std::vector<SlotEntry> slots;

    explicit TreeRearrangeBatch(int numpart_bound, ZcRearrangeSummary *zc_out = nullptr)
        : failed(false), zc_overflow(false), mfv_dead_removed(false), zc_track(zc_out)
    {
        int cap = All.TreeParticleSlots;
        if(numpart_bound < 0) {numpart_bound = 0;}
        part_scan_end = (numpart_bound < cap) ? numpart_bound : cap;
    }

    void zc_note_parent(int fno)
    {
        if(!zc_track || zc_overflow) {return;}
        if(fno < All.TreeNodeIndexBase || fno >= All.TreeNodeIndexBase + MaxNodes) {return;}
        if(zc_track->dirty_parents.size() >= 65536) {zc_overflow = true; return;}
        try {zc_track->dirty_parents.push_back(fno);}
        catch(const std::bad_alloc &) {zc_overflow = true;}
    }

    void export_zc_summary()
    {
        if(!zc_track) {return;}
        if(failed || zc_overflow) {zc_track->ok = 0; return;}
        try {
            const int n0 = zc_track->pre_ms_npart;
            std::vector<std::pair<int, int>> pairs;
            pairs.reserve(cur_to_orig.size() + removed_orig.size());
            for(const auto &kv : cur_to_orig) {
                const int cur = kv.first, orig = kv.second;
                if(orig >= 0 && orig < n0 && cur != orig) {pairs.emplace_back(orig, cur);}
            }
            for(int orig : removed_orig) {
                if(orig >= 0 && orig < n0) {pairs.emplace_back(orig, -1);}
            }
            std::sort(pairs.begin(), pairs.end(),
                      [](const std::pair<int, int> &x, const std::pair<int, int> &y) {return x.first < y.first;});
            zc_track->orig_keys.clear();
            zc_track->final_vals.clear();
            zc_track->orig_keys.reserve(pairs.size());
            zc_track->final_vals.reserve(pairs.size());
            for(const auto &pr : pairs) {
                zc_track->orig_keys.push_back(pr.first);
                zc_track->final_vals.push_back(pr.second);
            }
            if(zc_track->split_parents.size() != zc_track->split_daughters.size()) {
                zc_track->ok = 0;
                return;
            }
            if(!zc_track->split_parents.empty()) {
                std::unordered_map<int, int> orig_to_cur;
                orig_to_cur.reserve(cur_to_orig.size());
                for(const auto &kv : cur_to_orig) {orig_to_cur[kv.second] = kv.first;}
                std::vector<std::pair<int, int>> sp_pairs;
                sp_pairs.reserve(zc_track->split_parents.size());
                for(size_t s = 0; s < zc_track->split_parents.size(); ++s) {
                    const int orig_p = zc_track->split_parents[s];
                    const int orig_d = zc_track->split_daughters[s];
                    if(removed_orig.count(orig_p) || removed_orig.count(orig_d)) {
                        zc_track->ok = 0;
                        return;
                    }
                    auto itd = orig_to_cur.find(orig_d);
                    const int final_d = (itd != orig_to_cur.end()) ? itd->second : orig_d;
                    if(final_d < 0) {zc_track->ok = 0; return;}
                    sp_pairs.emplace_back(orig_p, final_d);
                }
                std::sort(sp_pairs.begin(), sp_pairs.end(),
                          [](const std::pair<int, int> &x, const std::pair<int, int> &y) {return x.first < y.first;});
                zc_track->split_parents.clear();
                zc_track->split_daughters.clear();
                for(size_t s = 0; s < sp_pairs.size(); ++s) {
                    if(s > 0 && sp_pairs[s].first == sp_pairs[s - 1].first) {
                        zc_track->ok = 0;
                        return;
                    }
                    zc_track->split_parents.push_back(sp_pairs[s].first);
                    zc_track->split_daughters.push_back(sp_pairs[s].second);
                }
            }
            std::sort(zc_track->split_parent_nodes.begin(), zc_track->split_parent_nodes.end());
            zc_track->split_parent_nodes.erase(
                std::unique(zc_track->split_parent_nodes.begin(), zc_track->split_parent_nodes.end()),
                zc_track->split_parent_nodes.end());
            std::sort(zc_track->dirty_parents.begin(), zc_track->dirty_parents.end());
            zc_track->dirty_parents.erase(
                std::unique(zc_track->dirty_parents.begin(), zc_track->dirty_parents.end()),
                zc_track->dirty_parents.end());
            zc_track->ok = 1;
        } catch(const std::bad_alloc &) {
            zc_track->ok = 0;
        }
    }

    int find_slot(int s) const
    {
        const int n = (int) slots.size();
        for(int k = 0; k < n; k++) {if(slots[k].slot == s) {return k;}}
        return -1;
    }

    int eval_map(int v) const
    {
        const int idx = find_slot(v);
        return (idx >= 0) ? slots[idx].map_val : v;
    }

    int ensure_slot(int s)
    {
        int idx = find_slot(s);
        if(idx >= 0) {return idx;}
        SlotEntry e;
        e.slot = s;
        e.map_val = s;
        /* Device walk-link updates are fenced before returning, including a prior flush. */
        const ModeBHostTreeView *hv = mode_b_host_tree_view_if_ready();
        const int *next_src = (hv && hv->nextnode && s >= 0 && s < hv->particle_links) ? hv->nextnode : Nextnode;
        e.next_cur = (next_src && s >= 0 && s < All.TreeParticleSlots) ? eval_map(next_src[s]) : -1;
        slots.push_back(e);
        if(s + 1 > part_scan_end && s + 1 <= All.TreeParticleSlots) {part_scan_end = s + 1;}
        return (int) slots.size() - 1;
    }

    void swap(int a, int b)
    {
        if(failed || a == b) {return;}
        if(slots.size() >= AUTO_FLUSH_SLOTS) {
            flush();
            if(failed) {return;}
        }
        source_reach_map_swap_slots(a, b);
        if(Father) {
            let_note_particle_slot_rearranged(a, Father[a]);
            let_note_particle_slot_rearranged(b, Father[b]);
            zc_note_parent(Father[a]);
            zc_note_parent(Father[b]);
        } else {
            let_note_particle_slots_rearranged();
            if(zc_track) {zc_overflow = true;}
        }
        if(zc_track && !zc_overflow) {
            try {
                auto ita = cur_to_orig.find(a);
                auto itb = cur_to_orig.find(b);
                const int oa = (ita != cur_to_orig.end()) ? ita->second : a;
                const int ob = (itb != cur_to_orig.end()) ? itb->second : b;
                cur_to_orig[a] = ob;
                cur_to_orig[b] = oa;
            } catch(const std::bad_alloc &) {
                zc_overflow = true;
            }
        }
        const int ia = ensure_slot(a);
        const int ib = ensure_slot(b);
        const int tmp_next = slots[ia].next_cur;
        slots[ia].next_cur = slots[ib].next_cur;
        slots[ib].next_cur = tmp_next;
        if(Father) {
            const int tmp_f = Father[a];
            Father[a] = Father[b];
            Father[b] = tmp_f;
        }
        mode_b_host_tree_swap_father(a, b);
        const int n = (int) slots.size();
        for(int k = 0; k < n; k++) {
            if(slots[k].map_val == a) {slots[k].map_val = b;}
            else if(slots[k].map_val == b) {slots[k].map_val = a;}
            if(slots[k].next_cur == a) {slots[k].next_cur = b;}
            else if(slots[k].next_cur == b) {slots[k].next_cur = a;}
        }
    }

    void remove(int r)
    {
        if(failed) {return;}
        if(slots.size() >= AUTO_FLUSH_SLOTS) {
            flush();
            if(failed) {return;}
        }
        source_reach_map_clear_slot(r);
        if(Father) {zc_note_parent(Father[r]);}
        else if(zc_track) {zc_overflow = true;}
        if(zc_track && !zc_overflow) {
            try {
                auto itr = cur_to_orig.find(r);
                const int orig_r = (itr != cur_to_orig.end()) ? itr->second : r;
                removed_orig.insert(orig_r);
                if(itr != cur_to_orig.end()) {cur_to_orig.erase(itr);}
            } catch(const std::bad_alloc &) {
                zc_overflow = true;
            }
        }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
        /* Defer MFV death notification until ZcRearrangeSummary finality is known:
         * if zc_out succeeds, mark shortfall-patch dirty without wiping direct LET refresh. */
        mfv_dead_removed = true;
#else
        /* Scope removal invalidation to this slot & parent; all discrete mass-transfer recipients
         * (merges, sink swallowing/accretion, wind spawning) also mark their own slot & parent dirty. */
        let_note_particle_slot_dirty_from_father(r);
#endif
        const int ir = ensure_slot(r);
        const int repl = slots[ir].next_cur;
        const int n = (int) slots.size();
        for(int k = 0; k < n; k++) {
            if(slots[k].map_val == r) {slots[k].map_val = repl;}
            if(k != ir && slots[k].next_cur == r) {slots[k].next_cur = repl;}
        }
    }

    static inline int lookup_active(int v, const MapPair *pairs, int npairs, int min_k, int max_k)
    {
        if(v < min_k || v > max_k) {return v;}
        if(npairs <= 8) {
            for(int k = 0; k < npairs; k++) {if(pairs[k].key == v) {return pairs[k].val;}}
            return v;
        }
        int lo = 0, hi = npairs - 1;
        while(lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int mk = pairs[mid].key;
            if(mk == v) {return pairs[mid].val;}
            if(mk < v) {lo = mid + 1;} else {hi = mid - 1;}
        }
        return v;
    }

    void flush()
    {
        if(failed) {slots.clear(); return;}
        if(slots.empty()) {return;}
        if(!Nextnode || !Nodes_base) {slots.clear(); return;}

        /* Link repair preserves the tree, but the published sorted leaf ranges
         * still contain the old particle slots. The next build replaces them. */
        force_tree_invalidate_gpu_membership();

        std::vector<MapPair> active;
        active.reserve(slots.size());
        for(size_t k = 0; k < slots.size(); k++) {
            if(slots[k].map_val != slots[k].slot) {
                active.push_back(MapPair{slots[k].slot, slots[k].map_val});
            }
        }

        std::sort(active.begin(), active.end(),
                  [](const MapPair &x, const MapPair &y) {return x.key < y.key;});
        if(gpu_domain_device_storage_active()) {
            /* A swap can add two entries when the batch is one below its flush threshold. */
            int keys[AUTO_FLUSH_SLOTS + 1], vals[AUTO_FLUSH_SLOTS + 1];
            int slot_indices[AUTO_FLUSH_SLOTS + 1], slot_next_vals[AUTO_FLUSH_SLOTS + 1];
            for(size_t k = 0; k < active.size(); k++) {keys[k] = active[k].key; vals[k] = active[k].val;}
            for(size_t k = 0; k < slots.size(); k++) {slot_indices[k] = slots[k].slot; slot_next_vals[k] = slots[k].next_cur;}
            const int rc = gpu_tree_remap_walk_pointers(keys, vals, (int) active.size(), part_scan_end,
                                                       All.TreeParticleSlots, NTopleaves, Numnodestree, Numforeignnodes,
                                                       MaxNodes, slot_indices, slot_next_vals, (int) slots.size());
            if(rc != 0) {
                /* The canonical arrays own the next host view. A failed mutating launch
                 * latches failure and requests a controlled stop, since the host cannot replay the remap. */
                if(rc < 0) {failed = true;}
                mode_b_host_tree_invalidate();
                slots.clear();
                return;
            }
        }

        if(!active.empty()) {
            gpu_top_bounds_drain_async();
            if(let_ensure_foreign_aos_materialized() != 0 || !gpu_gravity_tree_ensure_host_aos("merge_split_rearrange")) {
                failed = true;
                mode_b_host_tree_invalidate();
                slots.clear();
                return;
            }
            const MapPair *pairs = active.data();
            const int npairs = (int) active.size();
            const int min_k = pairs[0].key;
            const int max_k = pairs[npairs - 1].key;

            const int p_end = part_scan_end;
            const int pseudo_base = All.TreeParticleSlots;
            const int n_pseudo = (NTopleaves > 0) ? NTopleaves : 0;
            const int n_local = (Numnodestree > 0) ? Numnodestree : 0;
            const int n_foreign = (Numforeignnodes > 0) ? Numforeignnodes : 0;
            const int tree_base = All.TreeNodeIndexBase;
            const int max_nodes = MaxNodes;
            int *const next_arr = Nextnode;
            struct NODE *const nodes_arr = Nodes_base;
            ModeBHostTreeMutableView hmv = {};
            const int use_host_tree = mode_b_host_tree_mutable_view_if_ready(&hmv)
                                      && (p_end <= hmv.particle_links)
                                      && (n_pseudo <= hmv.ntopleaves)
                                      && (n_local <= hmv.num_nodes)
                                      && (tree_base == hmv.tree_base);
            int *const hnext_arr = use_host_tree ? hmv.nextnode : nullptr;
            ModeBHostNode *const hnodes_arr = use_host_tree ? hmv.nodes : nullptr;

            if(npairs == 1) {
                const int k0 = pairs[0].key, v0 = pairs[0].val;
#ifdef _OPENMP
                const int use_omp_p = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) p_end);
                #pragma omp parallel for schedule(static) if(use_omp_p)
#endif
                for(int i = 0; i < p_end; i++) {
                    if(use_host_tree) {
                        if(hnext_arr[i] == k0) {hnext_arr[i] = v0; next_arr[i] = v0;}
                    } else {
                        if(next_arr[i] == k0) {next_arr[i] = v0;}
                    }
                }
                for(int i = 0; i < n_pseudo; i++) {
                    if(DomainTask[i] == ThisTask) {continue;}
                    if(use_host_tree) {
                        if(hnext_arr[pseudo_base + i] == k0) {hnext_arr[pseudo_base + i] = v0; next_arr[pseudo_base + i] = v0;}
                    } else {
                        if(next_arr[pseudo_base + i] == k0) {next_arr[pseudo_base + i] = v0;}
                    }
                }
#ifdef _OPENMP
                const int use_omp_n = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)(n_local + n_foreign));
                #pragma omp parallel for schedule(static) if(use_omp_n)
#endif
                for(int kk = 0; kk < n_local + n_foreign; kk++) {
                    if(use_host_tree && kk < n_local) {
                        if(hnodes_arr[kk].nextnode == k0) {hnodes_arr[kk].nextnode = v0; rearrange_set_node_nextnode(tree_base + kk, v0);}
                        if(hnodes_arr[kk].sibling  == k0) {hnodes_arr[kk].sibling  = v0; rearrange_set_node_sibling (tree_base + kk, v0);}
                    } else {
                        const int idx = (kk < n_local) ? kk : (max_nodes + (kk - n_local));
                        if(nodes_arr[idx].u.d.nextnode == k0) {rearrange_set_node_nextnode(tree_base + idx, v0);}
                        if(nodes_arr[idx].u.d.sibling  == k0) {rearrange_set_node_sibling (tree_base + idx, v0);}
                    }
                }
            } else if(npairs == 2) {
                const int k0 = pairs[0].key, v0 = pairs[0].val;
                const int k1 = pairs[1].key, v1 = pairs[1].val;
#ifdef _OPENMP
                const int use_omp_p = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) p_end);
                #pragma omp parallel for schedule(static) if(use_omp_p)
#endif
                for(int i = 0; i < p_end; i++) {
                    const int v = use_host_tree ? hnext_arr[i] : next_arr[i];
                    if(v == k0) {if(use_host_tree) {hnext_arr[i] = v0;} next_arr[i] = v0;}
                    else if(v == k1) {if(use_host_tree) {hnext_arr[i] = v1;} next_arr[i] = v1;}
                }
                for(int i = 0; i < n_pseudo; i++) {
                    if(DomainTask[i] == ThisTask) {continue;}
                    const int v = use_host_tree ? hnext_arr[pseudo_base + i] : next_arr[pseudo_base + i];
                    if(v == k0) {if(use_host_tree) {hnext_arr[pseudo_base + i] = v0;} next_arr[pseudo_base + i] = v0;}
                    else if(v == k1) {if(use_host_tree) {hnext_arr[pseudo_base + i] = v1;} next_arr[pseudo_base + i] = v1;}
                }
#ifdef _OPENMP
                const int use_omp_n = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)(n_local + n_foreign));
                #pragma omp parallel for schedule(static) if(use_omp_n)
#endif
                for(int kk = 0; kk < n_local + n_foreign; kk++) {
                    if(use_host_tree && kk < n_local) {
                        const int vn = hnodes_arr[kk].nextnode;
                        if(vn == k0) {hnodes_arr[kk].nextnode = v0; rearrange_set_node_nextnode(tree_base + kk, v0);}
                        else if(vn == k1) {hnodes_arr[kk].nextnode = v1; rearrange_set_node_nextnode(tree_base + kk, v1);}
                        const int vs = hnodes_arr[kk].sibling;
                        if(vs == k0) {hnodes_arr[kk].sibling = v0; rearrange_set_node_sibling(tree_base + kk, v0);}
                        else if(vs == k1) {hnodes_arr[kk].sibling = v1; rearrange_set_node_sibling(tree_base + kk, v1);}
                    } else {
                        const int idx = (kk < n_local) ? kk : (max_nodes + (kk - n_local));
                        const int vn = nodes_arr[idx].u.d.nextnode;
                        if(vn == k0) {rearrange_set_node_nextnode(tree_base + idx, v0);}
                        else if(vn == k1) {rearrange_set_node_nextnode(tree_base + idx, v1);}
                        const int vs = nodes_arr[idx].u.d.sibling;
                        if(vs == k0) {rearrange_set_node_sibling(tree_base + idx, v0);}
                        else if(vs == k1) {rearrange_set_node_sibling(tree_base + idx, v1);}
                    }
                }
            } else {
#ifdef _OPENMP
                const int use_omp_p = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) p_end);
                #pragma omp parallel for schedule(static) if(use_omp_p)
#endif
                for(int i = 0; i < p_end; i++) {
                    const int v = use_host_tree ? hnext_arr[i] : next_arr[i];
                    const int nv = lookup_active(v, pairs, npairs, min_k, max_k);
                    if(nv != v) {if(use_host_tree) {hnext_arr[i] = nv;} next_arr[i] = nv;}
                }
                for(int i = 0; i < n_pseudo; i++) {
                    if(DomainTask[i] == ThisTask) {continue;}
                    const int v = use_host_tree ? hnext_arr[pseudo_base + i] : next_arr[pseudo_base + i];
                    const int nv = lookup_active(v, pairs, npairs, min_k, max_k);
                    if(nv != v) {if(use_host_tree) {hnext_arr[pseudo_base + i] = nv;} next_arr[pseudo_base + i] = nv;}
                }
#ifdef _OPENMP
                const int use_omp_n = gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long)(n_local + n_foreign));
                #pragma omp parallel for schedule(static) if(use_omp_n)
#endif
                for(int kk = 0; kk < n_local + n_foreign; kk++) {
                    if(use_host_tree && kk < n_local) {
                        const int vn = hnodes_arr[kk].nextnode;
                        const int nvn = lookup_active(vn, pairs, npairs, min_k, max_k);
                        if(nvn != vn) {hnodes_arr[kk].nextnode = nvn; rearrange_set_node_nextnode(tree_base + kk, nvn);}
                        const int vs = hnodes_arr[kk].sibling;
                        const int nvs = lookup_active(vs, pairs, npairs, min_k, max_k);
                        if(nvs != vs) {hnodes_arr[kk].sibling = nvs; rearrange_set_node_sibling(tree_base + kk, nvs);}
                    } else {
                        const int idx = (kk < n_local) ? kk : (max_nodes + (kk - n_local));
                        const int vn = nodes_arr[idx].u.d.nextnode;
                        const int nvn = lookup_active(vn, pairs, npairs, min_k, max_k);
                        if(nvn != vn) {rearrange_set_node_nextnode(tree_base + idx, nvn);}
                        const int vs = nodes_arr[idx].u.d.sibling;
                        const int nvs = lookup_active(vs, pairs, npairs, min_k, max_k);
                        if(nvs != vs) {rearrange_set_node_sibling(tree_base + idx, nvs);}
                    }
                }
            }
            if(!use_host_tree) {mode_b_host_tree_invalidate(false);}
            else {mode_b_host_tree_note_bound_change();}
        }

        /* Publish exact Nextnode[slot] for every touched particle slot (superseding any scan rewrite). */
        if(!slots.empty()) {
            gpu_tree_note_local_static_mutation();
            gpu_tree_note_nextnode_mutation();
        }
        ModeBHostTreeMutableView hmv_tail = {};
        const int have_hmv_tail = mode_b_host_tree_mutable_view_if_ready(&hmv_tail);
        for(size_t k = 0; k < slots.size(); k++) {
            const int s = slots[k].slot;
            if(s >= 0 && s < All.TreeParticleSlots) {
                Nextnode[s] = slots[k].next_cur;
                if(have_hmv_tail && s < hmv_tail.particle_links) {hmv_tail.nextnode[s] = slots[k].next_cur;}
            }
        }
        if(have_hmv_tail) {mode_b_host_tree_note_bound_change();}
        slots.clear();
    }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    ~TreeRearrangeBatch()
    {
        if(mfv_dead_removed) {let_note_particle_slots_rearranged();}
    }
#endif
};

} /* anonymous namespace */

void swap_treewalk_pointers(int i, int j){
    if(i == j) {return;}
    int bound = NumPart;
    if(i + 1 > bound) {bound = i + 1;}
    if(j + 1 > bound) {bound = j + 1;}
    TreeRearrangeBatch batch(bound);
    batch.swap(i, j);
    batch.flush();
}


/*!
  This routine deletes a particle from the linked list for the treewalk, preserving the lists's integrity. This must be run if you are deleting particles but don't want to do a while treebuild after. - MYG
*/
void remove_particle_from_treewalk(int i){
    int bound = NumPart;
    if(i + 1 > bound) {bound = i + 1;}
    TreeRearrangeBatch batch(bound);
    batch.remove(i);
    batch.flush();
}

/*! This is an important routine used throughout -- any time particle masses are variable OR particles can
    be created/destroyed: it goes through the particle list, makes sure they are in the appropriate order (gas
    must all come before collisionless particles, though the collisionless particles can be blocked into any order
    we like), swaps particles as needed to restore the correct ordering, eliminates particles from the main list
    if they have zero or negative mass (i.e. this does the actual 'deletion' operation), and then reconstructs the
    list of particles in each timestep (if particles had to be re-ordered) so that the code will not crash looking for
    the 'wrong' particles (or non-existent particles). In general, if you do any operations that involve particle
    creation, this needs to be called before anything is 'done' with those particles. If you do anything involving particle
    'deletion', the standard procedure should be to set the deleted particle mass to zero, and then let this routine
    (when it is called in standard sequence) do its job and 'clean up' the particle
 */
void rearrange_particle_sequence(int tree_rebuilt_before_next_walk, bool gas_appended_at_tail,
                                 bool prefer_host, int *changed_out,
                                 struct ZcRearrangeSummary *zc_out,
                                 bool allow_untouched_fast_path)
{
    if(changed_out) {*changed_out = 1;} /* conservative default if early-aborted */
    if(zc_out) {zc_out->ok = 0;}
    /* Under MAINTAIN_TREE_IN_REARRANGE every slot move repairs the standing tree's walk links, and finding the links into
       one slot means walking the whole tree -- so a call that moves many particles costs that many full-tree walks. When
       the caller frees or rebuilds the tree before anything walks it again, those repairs are discarded unread, and only
       the attachment record (Father) is carried, as it is without the flag.
       When zc_out != nullptr (domain_light zero-churn tree maintenance), always repair walk links regardless of
       MAINTAIN_TREE_IN_REARRANGE so the standing topology stays intact for GPU tree refit. */
#ifdef MAINTAIN_TREE_IN_REARRANGE
    const int repair_walk_links = (zc_out != nullptr) ? 1 : !tree_rebuilt_before_next_walk;
#else
    const int repair_walk_links = (zc_out != nullptr) ? 1 : 0;
    (void) tree_rebuilt_before_next_walk;
#endif
    /* With imported ghosts in [num_local, NumPart) this would scan ghost slots into the gas block,
       "eliminate" zero-mass ghost copies and shrink NumPart under the pool. */
    if(ghost_require_no_live_pool_for_layout_change("rearrange_particle_sequence")) {return;}
#ifdef TRANSPORT_SUBCYCLE
    /* Fail-closed backstop: drain any deferred async wakeup writeback before mutating slots. */
    ghost_writeback_finish_wakeup_prezeroed_gpu_async();
#endif
    bool host_cold_ready = false;
    auto ensure_host_cold_ready = [&]() {
        if(!host_cold_ready) {
            particle_arena::wait_host_ready(particle_arena::fields(particle_arena::FG_COLD_ALL), "rearrange_particle_sequence");
            host_cold_ready = true;
        }
    };
    if(!allow_untouched_fast_path || prefer_host) {
        ensure_host_cold_ready();
    }
    int i, j, flag = 0, flag_sum, j_next;
    int count_elim, count_gaselim, count_sink_elim;
    long long tot_elim, tot_gaselim, tot_sink_elim;   /* summed over ranks */
    struct particle_data psave;
    struct gas_cell_data gascellsave;
#ifdef CHIMES
    struct gasVariables gasVarsSave;
#endif

    /* Whether this call actually changed the local particle set: creations and
     * eliminations change membership, and the gas-block pass moves entries
     * between slots. Cached supply pools keyed on membership/order are only
     * invalidated when one of these is true, so a call that finds nothing to do
     * costs them nothing. Captured here because the counters are consumed below. */
    int identity_changed = 0;
    bool shadow_overflow = false;
    if(Gas_split > 0) identity_changed = 1;
#ifdef GALSF
    if(Stars_converted) {identity_changed = 1; shadow_overflow = true;}
#endif
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
    if(Grains_promoted) {identity_changed = 1; shadow_overflow = true;}
#endif

#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
    const int had_grains_promoted = (Grains_promoted > 0) ? 1 : 0;
#else
    const int had_grains_promoted = 0;
#endif
    /* Conversion producers may change types outside the destinations tracked here.
     * For splits and eliminations, track move destinations and repack any new tail. */
    std::vector<int> shadow_touched;
    const bool track_shadow = host_walk_shadow_is_populated();
    auto note_shadow_write = [&](int slot) {
        if(!track_shadow || shadow_overflow) {return;}
        if(shadow_touched.size() >= 4096) {shadow_overflow = true; return;}
        try {shadow_touched.push_back(slot);}
        catch(const std::bad_alloc &) {shadow_overflow = true;}
    };

    const int orig_numpart = NumPart;
    const int orig_ngas = N_gas;
#ifdef CHIMES
    (void)gas_appended_at_tail;
#else
    gas_appended_at_tail = gas_appended_at_tail && Gas_split > 0;
#ifdef GALSF
    gas_appended_at_tail = gas_appended_at_tail && Stars_converted == 0;
#endif
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
    gas_appended_at_tail = gas_appended_at_tail && Grains_promoted == 0;
#endif
#endif
    int do_loop_check = 0;
    if(Gas_split>0)
    {
        N_gas += Gas_split;
        NumPart += Gas_split;
        Gas_split = 0;
        do_loop_check = 1;
    }
#ifdef GALSF
    if(Stars_converted)
    {
        N_gas -= Stars_converted;
        Stars_converted = 0;
        do_loop_check = 1;
    }
#endif
#if defined(GRAIN_FLUID) && defined(GRAIN_FLUID_PROMOTION)
    if(Grains_promoted)
    {
        N_gas += Grains_promoted;
        Grains_promoted = 0;
        do_loop_check = 1;
    }
#endif
    /* Defensive superset invariant: if newly split/appended slots extended NumPart,
     * ensure both levels of WakeupDirty cover them before any swaps run. */
    if(WakeupDirty && WakeupDirtyValid && NumPart > orig_numpart)
    {
        for(int k_new = orig_numpart; k_new < NumPart; k_new++) {wakeup_sidecar_mark(k_new);}
    }
    if(NumPart <= N_gas) {do_loop_check=0;}
    if(N_gas <= 0) {do_loop_check=0;}

    TreeRearrangeBatch tree_batch(NumPart, zc_out);
#ifdef GALSF
    if(zc_out && identity_changed && !do_loop_check && Gas_split == 0 && orig_numpart == NumPart) {
        /* Defensive: Stars_converted is checked before calling with zc_out. */
    }
#endif

    /* if more gas than stars, need to be sure the block ordering is correct (gas first, then stars) */
    int post_launch_gpu_err = 0;
    int gpu_loop_handled = !do_loop_check;
    bool append_ordered_on_device = false;
    std::vector<int> gpu_type_swap_a, gpu_type_swap_b;
    const bool defer_type_swaps_to_gpu_compact = (repair_walk_links && !prefer_host
                                                  && gpu_domain_device_storage_active()
                                                  && gizmo_controlled_stop_local_reason() == NULL);
    if(do_loop_check)
    {
#ifndef CHIMES
        if(!prefer_host && gizmo_controlled_stop_local_reason() == NULL && gpu_domain_takes(NumPart))
        {
            std::vector<int> gas_bad, ng_gas;
            int n_gas_bad = 0, n_ng_gas = 0;
            bool vec_ok = true;
            try {
                gas_bad.resize(1024);
                ng_gas.resize(1024);
            } catch(const std::bad_alloc &) {
                vec_ok = false;
            }
            int rc_find = 0;
            if(vec_ok) {
                /* Appended P/CellP rows are writes into the same managed allocation the GPU
                 * reads. They precede the launch on this thread and need no explicit copy. */
                rc_find = gpu_domain_rearrange_find_type_swaps(N_gas, NumPart, gas_bad.data(), ng_gas.data(),
                                                               (int) gas_bad.size(), &n_gas_bad, &n_ng_gas);
                if(rc_find == 2) {
                    const int need = (n_gas_bad > n_ng_gas) ? n_gas_bad : n_ng_gas;
                    try {
                        gas_bad.resize((size_t) need);
                        ng_gas.resize((size_t) need);
                    } catch(const std::bad_alloc &) {
                        vec_ok = false;
                    }
                    rc_find = vec_ok ? gpu_domain_rearrange_find_type_swaps(N_gas, NumPart, gas_bad.data(), ng_gas.data(),
                                                                            need, &n_gas_bad, &n_ng_gas) : 0;
                }
            }
            if(rc_find == 1) {
                const int n_pairs = (n_gas_bad < n_ng_gas) ? n_gas_bad : n_ng_gas;
                const int rc_swap = (n_pairs > 0) ? gpu_domain_swap_records(gas_bad.data(), ng_gas.data(), n_pairs, 1) : 1;
                if(rc_swap > 0) {
                    append_ordered_on_device = gas_appended_at_tail && n_pairs > 0;
                    const int has_wakeup = (WakeupDirty && WakeupDirtyValid) ? 1 : 0;
                    bool saved_defer_swaps = false;
                    if(defer_type_swaps_to_gpu_compact && n_pairs > 0) {
                        try {
                            gpu_type_swap_a.assign(gas_bad.begin(), gas_bad.begin() + n_pairs);
                            gpu_type_swap_b.assign(ng_gas.begin(), ng_gas.begin() + n_pairs);
                            saved_defer_swaps = true;
                        } catch(const std::bad_alloc &) {
                            gpu_type_swap_a.clear();
                            gpu_type_swap_b.clear();
                        }
                    }
                    for(int q = 0; q < n_pairs; q++) {
                        const int a = gas_bad[q], b = ng_gas[q];
                        note_shadow_write(a);
                        note_shadow_write(b);
                        if(has_wakeup) {
                            const unsigned char wa = WakeupDirty[a], wb = WakeupDirty[b];
                            WakeupDirty[a] = wb;
                            WakeupDirty[b] = wa;
                            if(wb) {wakeup_sidecar_mark_block_host(a >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                            if(wa) {wakeup_sidecar_mark_block_host(b >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                        }
                        if(repair_walk_links) {
                            if(!saved_defer_swaps) {tree_batch.swap(a, b);}
                        }
                        else {force_tree_swap_attachment_slots(a, b);}
                    }
                    if(n_pairs > 0) {flag = 1;}
                    for(int q = n_pairs; q < n_gas_bad; q++) {endrun(181170);}
                    gpu_loop_handled = 1;
                } else if(rc_swap < 0) {
                    post_launch_gpu_err = 1;
                    shadow_overflow = true;
                    gpu_loop_handled = 1;
                }
            }
        }
#endif
        if(!gpu_loop_handled)
        {
        ensure_host_cold_ready();
        int first_type_swap = 0;
#ifdef _OPENMP
        if(prefer_host && gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) N_gas)) {
            first_type_swap = N_gas;
#pragma omp parallel for schedule(static) reduction(min:first_type_swap)
            for(int k = 0; k < N_gas; ++k) {
                if(P[k].Type != 0 && k < first_type_swap) {first_type_swap = k;}
            }
        }
#endif
        j_next = N_gas;
        for(i = first_type_swap; i < N_gas; i++) /* loop over the gas block */
            if(P[i].Type != 0) /* and look for a particle converted to non-gas */
            {
                /* ok found a non-gas particle: */
                for(j = j_next; j < NumPart; j++) /* loop from N_gas to Numpart, to find first labeled as gas */
                    if(P[j].Type == 0) break; /* break on that to record the j of interest */
                if(j >= NumPart) { endrun(181170); continue; } /* no gas row left to swap: soft-stop and skip the OOB P[j] swap (local loop, drains at next poll) */
                
                if(j < NumPart-1) {j_next = j + 1;} else {j_next = NumPart - 1;}
                psave = P[i]; /* otherwise, save the old pointer */
                P[i] = P[j]; /* now set the pointer equal to this new P[j] */
                note_shadow_write(i);
                note_shadow_write(j);
                P[j] = psave; /* now set the P[j] equal to the old, saved pointer */
                if(WakeupDirty && WakeupDirtyValid) {
                    const unsigned char wi = WakeupDirty[i], wj = WakeupDirty[j];
                    WakeupDirty[i] = wj;
                    WakeupDirty[j] = wi;
                    if(wj) {wakeup_sidecar_mark_block_host(i >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                    if(wi) {wakeup_sidecar_mark_block_host(j >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                }
                /* so we've swapped the two P[i] and P[j] */
                gascellsave = CellP[i];
                CellP[i] = CellP[j];
                CellP[j] = gascellsave;  /* have the gas particle take its gas/fluid cell pointer with it */
                if(repair_walk_links) {tree_batch.swap(i, j);}
                else {force_tree_swap_attachment_slots(i,j);}   /* the parent follows the particle */
#ifdef CHIMES /* swap chimes-specific 'gasvars' structure which is separate from the default code gas cell structure */
                gasVarsSave = ChimesGasVars[i]; ChimesGasVars[i] = ChimesGasVars[j]; ChimesGasVars[j] = gasVarsSave;
                /* Old particle (now at position j) is no longer a gas particle, so delete its abundance array. */
                free_gas_abundances_memory(&(ChimesGasVars[j]), &ChimesGlobalVars);
                ChimesGasVars[j].abundances = NULL; ChimesGasVars[j].isotropic_photon_density = NULL; ChimesGasVars[j].G0_parameter = NULL; ChimesGasVars[j].H2_dissocJ = NULL;
#endif /* CHIMES */

                /* ok we've now swapped the ordering so the gas particle is still inside the block */
                flag = 1;
            }
        }
    }

    count_elim = 0;
    count_gaselim = 0;
    count_sink_elim = 0;
    /* loop over entire block looking for things with zero mass, which need to be eliminated.
       Fast parallel pre-scan skips the serial scan completely when no particle needs elimination
       (common case on lightweight domain decompositions: 80 ms -> ~2 ms). */
    int numpart_local = NumPart, ngas_local = N_gas;
    int first_bad = numpart_local;
    int gpu_scanned_dead = 0;
    long long gpu_n_dead_gas = 0, gpu_n_dead_nongas = 0;
    if(post_launch_gpu_err)
    {
        first_bad = numpart_local;
    }
    else if(!prefer_host && gizmo_controlled_stop_local_reason() == NULL
            && gpu_domain_rearrange_scan_dead(numpart_local, ngas_local, &first_bad, &gpu_n_dead_gas, &gpu_n_dead_nongas))
    {
        gpu_scanned_dead = 1;
    }
    else
    {
    ensure_host_cold_ready();
#ifdef _OPENMP
    if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) numpart_local))
    {
#pragma omp parallel for schedule(static) reduction(min:first_bad)
        for(int k = 0; k < numpart_local; k++)
        {
            if(P[k].Mass <= 0 || !isfinite(P[k].Mass)) {if(k < first_bad) {first_bad = k;}}
        }
    }
    else
#endif
    {
        first_bad = 0;
    }
    }
    /* Single-source-of-truth metadata teardown for an eliminated particle slot (shared by
     * both the two-phase parallel compaction and the serial fallback loop below). */
    auto elim_dead_particle_metadata = [&](int idx) {
#ifdef GALSF_RESOLVEDISM_RECORDS
        if(P[idx].StarIdx > 0) {single_star_record_free(P[idx].StarIdx); P[idx].StarIdx = 0;}
#endif
        P[idx].Mass = 0;
        if(P[idx].Type == 0) {
            CellP[idx].Mass = 0;
            TimeBinCountGas[P[idx].TimeBin]--;
            count_gaselim++;
        } else if(P[idx].Type == 5) {
            TimeBinCountSink[P[idx].TimeBin]--;
            count_sink_elim++;
        }
        TimeBinCount[P[idx].TimeBin]--;
        if(TimeBinActive[P[idx].TimeBin]) {NumForceUpdate--;}
        count_elim++;
    };

    if(first_bad < numpart_local) {
        ensure_host_cold_ready();
    }
    int used_parallel_elim = post_launch_gpu_err ? 1 : 0;
    bool elim_on_device = false;
    bool gpu_compacted_zc_exported = false;
#ifndef CHIMES
    if(!used_parallel_elim && gpu_scanned_dead && repair_walk_links && gpu_domain_device_storage_active()
       && !prefer_host && tree_batch.slots.empty() && !tree_batch.failed
       && gizmo_controlled_stop_local_reason() == NULL
       && ((first_bad < numpart_local && (gpu_n_dead_gas + gpu_n_dead_nongas) > 0) || !gpu_type_swap_a.empty()))
    {
        /* Zero-XNACK O(K) GPU-parallel preserve-tree rearrange:
         * builds Phase-1/2 moves and sparse (o2n, n2o) maps in O(K) on host with full bijection
         * verification, executes P[]/CellP[] moves + Nextnode[]/Father[]/suns_backup[] compaction
         * on GPU, and D2H gathers only moved_old_father (<8 KB) and eliminated bucket heads. */
        const long long n_dead_gas = (first_bad < numpart_local) ? gpu_n_dead_gas : 0;
        const long long n_dead_nongas = (first_bad < numpart_local) ? gpu_n_dead_nongas : 0;
        const long long n_dead_tot = n_dead_gas + n_dead_nongas;
        const int pre_elim_npart = numpart_local;
        const int new_ngas = ngas_local - (int)n_dead_gas;
        const int new_numpart = numpart_local - (int)n_dead_tot;
        const int p_scan_end = (pre_elim_npart <= All.TreeParticleSlots) ? pre_elim_npart : All.TreeParticleSlots;
        const size_t est_sparse_ints = 5ULL * (2ULL * (gpu_type_swap_a.size() + (size_t)n_dead_tot) + 8ULL);
        const size_t remap_dev_bytes = ((size_t)pre_elim_npart * (Father ? 3ULL : 2ULL) + (size_t)new_numpart + 1ULL
                                        + est_sparse_ints
                                        + (zc_out ? (2ULL * (size_t)(n_dead_tot > 0 ? n_dead_tot : 1)) : 0ULL)) * sizeof(int);
        std::vector<GpuDeadMeta> dead_meta;
        std::vector<int> dead_idx;
        std::vector<int> gas_dst, gas_src, ng_dst, ng_src;
        std::vector<int> sparse_o2n_idx, sparse_o2n_val, sparse_n2o_idx, sparse_n2o_val, moved_old_father;
        std::unordered_map<int, int> cur_orig_map, o2n_map;
        std::vector<int> elim_head_keys, elim_head_vals;
        bool prep_ok = (pre_elim_npart <= All.TreeParticleSlots)
                    && force_tree_global_topology_valid()
                    && (NTopleaves <= 0 || (DomainTask && gpu_peano_walk_acquire() == 0))
                    && gizmo_device_has_room(remap_dev_bytes, 0.5);
        if(prep_ok) {
            try {
                if(n_dead_tot > 0) {
                    dead_meta.resize((size_t)n_dead_tot);
                    dead_idx.reserve((size_t)n_dead_tot);
                    gas_dst.reserve((size_t)n_dead_gas);
                    gas_src.reserve((size_t)n_dead_gas);
                    ng_dst.reserve((size_t)n_dead_tot);
                    ng_src.reserve((size_t)n_dead_tot);
                }
                if(zc_out && n_dead_tot > 0) {
                    elim_head_keys.resize((size_t)n_dead_tot);
                    elim_head_vals.resize((size_t)n_dead_tot);
                }
            } catch(const std::bad_alloc &) {
                prep_ok = false;
            }
        }
        int n_meta = 0;
        if(prep_ok && n_dead_tot > 0) {
            if(!gpu_domain_rearrange_gather_dead(first_bad, pre_elim_npart, dead_meta.data(), (int)n_dead_tot, &n_meta)
               || n_meta != (int)n_dead_tot) {
                prep_ok = false;
            }
        }
        if(prep_ok) {
            try {
                for(int q = 0; q < n_meta; q++) {
                    const int idx = dead_meta[(size_t)q].idx;
                    if(idx < first_bad || idx >= pre_elim_npart) {prep_ok = false; break;}
                    dead_idx.push_back(idx);
                }
                std::sort(dead_idx.begin(), dead_idx.end());
                for(size_t q = 1; q < dead_idx.size(); ++q) {
                    if(dead_idx[q] == dead_idx[q - 1]) {prep_ok = false; break;}
                }
                auto host_is_dead = [&](int idx) -> bool {
                    return !dead_idx.empty() && idx >= first_bad
                        && std::binary_search(dead_idx.begin(), dead_idx.end(), idx);
                };
                if(prep_ok && n_dead_gas > 0) {
                    int hi = ngas_local - 1;
                    for(int d_idx : dead_idx) {
                        if(d_idx >= new_ngas) {break;}
                        while(hi >= new_ngas && host_is_dead(hi)) {hi--;}
                        if(hi < new_ngas) {break;}
                        gas_dst.push_back(d_idx);
                        gas_src.push_back(hi);
                        hi--;
                    }
                }
                if(prep_ok && n_dead_tot > 0) {
                    const int ng_src_min = (new_numpart > ngas_local) ? new_numpart : ngas_local;
                    const int gas_gap_end = (ngas_local < new_numpart) ? ngas_local : new_numpart;
                    int hi = pre_elim_npart - 1;
                    for(int lo = new_ngas; lo < gas_gap_end; lo++) {
                        while(hi >= ng_src_min && host_is_dead(hi)) {hi--;}
                        if(hi < ng_src_min) {break;}
                        ng_dst.push_back(lo);
                        ng_src.push_back(hi);
                        hi--;
                    }
                    auto it_ng = std::lower_bound(dead_idx.begin(), dead_idx.end(), ngas_local);
                    for(; it_ng != dead_idx.end() && *it_ng < new_numpart; ++it_ng) {
                        while(hi >= ng_src_min && host_is_dead(hi)) {hi--;}
                        if(hi < ng_src_min) {break;}
                        ng_dst.push_back(*it_ng);
                        ng_src.push_back(hi);
                        hi--;
                    }
                }
                const int n_gas_mv = (int)gas_dst.size();
                const int n_ng_mv  = (int)ng_dst.size();
                const size_t est_touched = 2ULL * (gpu_type_swap_a.size() + (size_t)n_gas_mv + (size_t)n_ng_mv) + (size_t)n_dead_tot + 8ULL;
                cur_orig_map.reserve(est_touched);
                o2n_map.reserve(est_touched);
                auto get_cur_orig = [&](int slot) -> int {
                    auto it = cur_orig_map.find(slot);
                    return (it != cur_orig_map.end()) ? it->second : slot;
                };
                for(size_t q = 0; q < gpu_type_swap_a.size(); q++) {
                    const int a = gpu_type_swap_a[q], b = gpu_type_swap_b[q];
                    const int oa = get_cur_orig(a), ob = get_cur_orig(b);
                    cur_orig_map[a] = ob;
                    cur_orig_map[b] = oa;
                }
                for(int q = 0; q < n_gas_mv; q++) {cur_orig_map[gas_dst[(size_t)q]] = get_cur_orig(gas_src[(size_t)q]);}
                for(int q = 0; q < n_ng_mv;  q++) {cur_orig_map[ng_dst[(size_t)q]]  = get_cur_orig(ng_src[(size_t)q]);}

                /* Build exact O(K) touched set and verify global bijection + dead count over [0, pre_elim_npart). */
                std::vector<int> touched_slots;
                touched_slots.reserve(est_touched);
                for(const auto &kv : cur_orig_map) {
                    touched_slots.push_back(kv.first);
                    touched_slots.push_back(kv.second);
                }
                for(int p = new_numpart; p < pre_elim_npart; ++p) {touched_slots.push_back(p);}
                std::sort(touched_slots.begin(), touched_slots.end());
                touched_slots.erase(std::unique(touched_slots.begin(), touched_slots.end()), touched_slots.end());

                for(int p : touched_slots) {
                    if(p < 0 || p >= pre_elim_npart) {prep_ok = false; break;}
                    o2n_map[p] = -1;
                }
                sparse_n2o_idx.reserve(touched_slots.size());
                sparse_n2o_val.reserve(touched_slots.size());
                for(int q : touched_slots) {
                    if(q >= new_numpart) {continue;}
                    const int orig_p = get_cur_orig(q);
                    if(orig_p < 0 || orig_p >= pre_elim_npart) {prep_ok = false; break;}
                    auto oit = o2n_map.find(orig_p);
                    if(oit == o2n_map.end() || oit->second != -1) {prep_ok = false; break;}
                    oit->second = q;
                    if(orig_p != q) {
                        sparse_n2o_idx.push_back(q);
                        sparse_n2o_val.push_back(orig_p);
                    }
                }
                if(prep_ok) {
                    int n_unmapped = 0;
                    sparse_o2n_idx.reserve(touched_slots.size());
                    sparse_o2n_val.reserve(touched_slots.size());
                    for(int p : touched_slots) {
                        const int np = o2n_map[p];
                        if(np < 0) {n_unmapped++;}
                        if(np != p) {
                            sparse_o2n_idx.push_back(p);
                            sparse_o2n_val.push_back(np);
                        }
                    }
                    if((long long)n_unmapped != n_dead_tot) {prep_ok = false;}
                }
                if(prep_ok && Father && !sparse_o2n_idx.empty()) {
                    moved_old_father.resize(sparse_o2n_idx.size(), -1);
                }
            } catch(const std::bad_alloc &) {
                prep_ok = false;
            }
            if(!prep_ok) {
                /* Pre-launch decline: P[]/CellP[] untouched; fall back cleanly. */
            } else {
            const int n_gas_mv = (int)gas_dst.size();
            const int n_ng_mv  = (int)ng_dst.size();
            const int rc_mv = (n_gas_mv > 0 || n_ng_mv > 0)
                ? gpu_domain_move_records_two_phase(
                    n_gas_mv > 0 ? gas_dst.data() : NULL, n_gas_mv > 0 ? gas_src.data() : NULL, n_gas_mv,
                    n_ng_mv  > 0 ? ng_dst.data()  : NULL, n_ng_mv  > 0 ? ng_src.data()  : NULL, n_ng_mv)
                : 1;
            if(rc_mv > 0) {
                int n_elim_heads = 0;
                const int elim_cap = (zc_out && !elim_head_keys.empty()) ? (int)elim_head_keys.size() : 0;
                const int rc_remap = gpu_tree_remap_compaction(
                    sparse_o2n_idx.empty() ? NULL : sparse_o2n_idx.data(),
                    sparse_o2n_val.empty() ? NULL : sparse_o2n_val.data(),
                    (int)sparse_o2n_idx.size(),
                    sparse_n2o_idx.empty() ? NULL : sparse_n2o_idx.data(),
                    sparse_n2o_val.empty() ? NULL : sparse_n2o_val.data(),
                    (int)sparse_n2o_idx.size(),
                    pre_elim_npart, new_numpart, p_scan_end,
                    All.TreeParticleSlots, NTopleaves, Numnodestree, Numforeignnodes, MaxNodes,
                    moved_old_father.empty() ? NULL : moved_old_father.data(),
                    elim_cap > 0 ? elim_head_keys.data() : NULL,
                    elim_cap > 0 ? elim_head_vals.data() : NULL,
                    elim_cap, &n_elim_heads);

                /* Always apply particle metadata/Wakeup updates once P[]/CellP[] moved.
                 * Father[] was already permuted on GPU inside gpu_tree_remap_compaction(). */
                for(size_t q = 0; q < gpu_type_swap_a.size(); q++) {
                    source_reach_map_swap_slots(gpu_type_swap_a[q], gpu_type_swap_b[q]);
                }
                for(int q = 0; q < n_meta; q++) {
                    const struct GpuDeadMeta &m = dead_meta[(size_t)q];
#ifdef GALSF_RESOLVEDISM_RECORDS
                    if(m.star_idx > 0) {single_star_record_free(m.star_idx);}
#endif
                    if(m.type == 0) {
                        TimeBinCountGas[m.timebin]--;
                        count_gaselim++;
                    } else if(m.type == 5) {
                        TimeBinCountSink[m.timebin]--;
                        count_sink_elim++;
                    }
                    TimeBinCount[m.timebin]--;
                    if(TimeBinActive[m.timebin]) {NumForceUpdate--;}
                    count_elim++;
                    source_reach_map_clear_slot(m.idx);
                }
                const int has_wakeup = (WakeupDirty && WakeupDirtyValid) ? 1 : 0;
                for(int q = 0; q < n_gas_mv; q++) {
                    const int d = gas_dst[(size_t)q], s = gas_src[(size_t)q];
                    note_shadow_write(d);
                    source_reach_map_swap_slots(d, s);
                    if(has_wakeup) {
                        const unsigned char w = WakeupDirty[s];
                        WakeupDirty[d] = w;
                        if(w) {wakeup_sidecar_mark_block_host(d >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                    }
                }
                for(int q = 0; q < n_ng_mv; q++) {
                    const int d = ng_dst[(size_t)q], s = ng_src[(size_t)q];
                    note_shadow_write(d);
                    source_reach_map_swap_slots(d, s);
                    if(has_wakeup) {
                        const unsigned char w = WakeupDirty[s];
                        WakeupDirty[d] = w;
                        if(w) {wakeup_sidecar_mark_block_host(d >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                    }
                }
                if(has_wakeup) {
                    for(int k = new_numpart; k < pre_elim_npart; k++) {WakeupDirty[k] = 0;}
                }
                force_tree_invalidate_gpu_membership();
                mode_b_host_tree_invalidate();

                if(rc_remap == 1) {
                    /* All P[]/CellP[]/Father[]/Nextnode[] moves ran on GPU; host updates above only
                     * touched metadata/WakeupDirty/source_reach_map (zero host P[]/CellP[] writes). */
                    elim_on_device = true;
                    const int tbase = All.TreeNodeIndexBase;
                    if(!Father) {
                        let_note_particle_slots_rearranged();
                    } else {
                        for(size_t k = 0; k < sparse_o2n_idx.size(); ++k) {
                            const int p = sparse_o2n_idx[k];
                            const int np = sparse_o2n_val[k];
                            const int f = moved_old_father[k];
                            let_note_particle_slot_rearranged(p, f);
                            if(np >= 0) {let_note_particle_slot_rearranged(np, f);}
                        }
                    }
                    if(zc_out) {
                        gpu_compacted_zc_exported = true;
                        bool zc_ok = (Father != NULL && n_elim_heads >= 0 && !tree_batch.zc_overflow && !tree_batch.failed);
                        if(zc_ok) {
                            try {
                                const int n0 = zc_out->pre_ms_npart;
                                zc_out->orig_keys.clear();
                                zc_out->final_vals.clear();
                                for(size_t k = 0; k < sparse_o2n_idx.size(); ++k) {
                                    const int p = sparse_o2n_idx[k];
                                    const int np = sparse_o2n_val[k];
                                    if(p < n0) {
                                        zc_out->orig_keys.push_back(p);
                                        zc_out->final_vals.push_back(np);
                                    }
                                    const int f = moved_old_father[k];
                                    if(f >= tbase && f < tbase + MaxNodes) {
                                        zc_out->dirty_parents.push_back(f);
                                    }
                                }
                                auto lookup_o2n = [&](int orig_slot) -> int {
                                    auto it = o2n_map.find(orig_slot);
                                    return (it != o2n_map.end()) ? it->second : orig_slot;
                                };
                                if(zc_out->split_parents.size() != zc_out->split_daughters.size()) {
                                    zc_ok = false;
                                } else if(!zc_out->split_parents.empty()) {
                                    std::vector<std::pair<int, int>> sp_pairs;
                                    sp_pairs.reserve(zc_out->split_parents.size());
                                    for(size_t s = 0; s < zc_out->split_parents.size(); ++s) {
                                        const int orig_p = zc_out->split_parents[s];
                                        const int orig_d = zc_out->split_daughters[s];
                                        if(orig_p < 0 || orig_p >= pre_elim_npart || orig_d < 0 || orig_d >= pre_elim_npart) {
                                            zc_ok = false; break;
                                        }
                                        const int fp = lookup_o2n(orig_p);
                                        const int fd = lookup_o2n(orig_d);
                                        if(fp < 0 || fd < 0) {zc_ok = false; break;}
                                        sp_pairs.emplace_back(orig_p, fd);
                                    }
                                    if(zc_ok) {
                                        std::sort(sp_pairs.begin(), sp_pairs.end(),
                                                  [](const std::pair<int, int> &x, const std::pair<int, int> &y) {return x.first < y.first;});
                                        zc_out->split_parents.clear();
                                        zc_out->split_daughters.clear();
                                        for(size_t s = 0; s < sp_pairs.size(); ++s) {
                                            if(s > 0 && sp_pairs[s].first == sp_pairs[s - 1].first) {zc_ok = false; break;}
                                            zc_out->split_parents.push_back(sp_pairs[s].first);
                                            zc_out->split_daughters.push_back(sp_pairs[s].second);
                                        }
                                    }
                                }
                                if(zc_ok) {
                                    std::sort(zc_out->split_parent_nodes.begin(), zc_out->split_parent_nodes.end());
                                    zc_out->split_parent_nodes.erase(
                                        std::unique(zc_out->split_parent_nodes.begin(), zc_out->split_parent_nodes.end()),
                                        zc_out->split_parent_nodes.end());
                                    std::sort(zc_out->dirty_parents.begin(), zc_out->dirty_parents.end());
                                    zc_out->dirty_parents.erase(
                                        std::unique(zc_out->dirty_parents.begin(), zc_out->dirty_parents.end()),
                                        zc_out->dirty_parents.end());
                                    zc_out->elim_head_keys.clear();
                                    zc_out->elim_head_vals.clear();
                                    if(n_elim_heads > 0) {
                                        std::vector<std::pair<int, int>> eh_pairs;
                                        eh_pairs.reserve((size_t)n_elim_heads);
                                        for(int e = 0; e < n_elim_heads; ++e) {
                                            eh_pairs.emplace_back(elim_head_keys[(size_t)e], elim_head_vals[(size_t)e]);
                                        }
                                        std::sort(eh_pairs.begin(), eh_pairs.end(),
                                                  [](const std::pair<int, int> &x, const std::pair<int, int> &y) {return x.first < y.first;});
                                        zc_out->elim_head_keys.reserve((size_t)n_elim_heads);
                                        zc_out->elim_head_vals.reserve((size_t)n_elim_heads);
                                        for(const auto &pr : eh_pairs) {
                                            zc_out->elim_head_keys.push_back(pr.first);
                                            zc_out->elim_head_vals.push_back(pr.second);
                                        }
                                    }
                                }
                            } catch(const std::bad_alloc &) {
                                zc_ok = false;
                            }
                        }
                        zc_out->ok = zc_ok ? 1 : 0;
                    }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                    if(n_dead_tot > 0) {
                        if(zc_out && zc_out->ok) {let_note_particle_slots_rearranged_zc();}
                        else {let_note_particle_slots_rearranged();}
                    }
#endif
                } else {
                    if(Father && !sparse_n2o_idx.empty()) {
                        try {
                            std::vector<int> snap_f(sparse_n2o_idx.size());
                            for(size_t k = 0; k < sparse_n2o_idx.size(); ++k) {
                                snap_f[k] = Father[sparse_n2o_val[k]];
                            }
                            for(size_t k = 0; k < sparse_n2o_idx.size(); ++k) {
                                Father[sparse_n2o_idx[k]] = snap_f[k];
                            }
                        } catch(const std::bad_alloc &) {}
                    }
                    tree_batch.failed = true;
                    shadow_overflow = true;
                    let_note_particle_slots_rearranged();
                    TreeReconstructFlag = 1;
                    if(zc_out) {
                        gpu_compacted_zc_exported = true;
                        zc_out->ok = 0;
                    }
                    if(rc_remap < 0 && gizmo_controlled_stop_local_reason() == NULL) {
                        gizmo_request_controlled_stop(7713,
                            "rearrange_particle_sequence: gpu_tree_remap_compaction faulted after moving particles",
                            __FILE__, __LINE__, __FUNCTION__);
                    }
                }
                ngas_local = new_ngas;
                numpart_local = new_numpart;
                used_parallel_elim = 1;
                gpu_type_swap_a.clear();
                gpu_type_swap_b.clear();
            } else if(rc_mv < 0) {
                shadow_overflow = true;
                tree_batch.failed = true;
                used_parallel_elim = 1;
                gpu_type_swap_a.clear();
                gpu_type_swap_b.clear();
            }
            }
        }
    }
    if(!gpu_type_swap_a.empty()) {
        for(size_t q = 0; q < gpu_type_swap_a.size(); q++) {
            tree_batch.swap(gpu_type_swap_a[q], gpu_type_swap_b[q]);
        }
        gpu_type_swap_a.clear();
        gpu_type_swap_b.clear();
    }
    if(!used_parallel_elim && gpu_scanned_dead && repair_walk_links && gizmo_controlled_stop_local_reason() == NULL
       && first_bad < numpart_local && (gpu_n_dead_gas + gpu_n_dead_nongas) > 0)
    {
        const int n_dead = (int)(gpu_n_dead_gas + gpu_n_dead_nongas);
        std::vector<GpuDeadMeta> dead_meta;
        bool ok = true;
        try {dead_meta.resize((size_t)n_dead);} catch(const std::bad_alloc &) {ok = false;}
        int n_meta = 0;
        if(ok && gpu_domain_rearrange_gather_dead(first_bad, numpart_local, dead_meta.data(), n_dead, &n_meta) && n_meta == n_dead)
        {
            int cur_n = numpart_local, cur_g = ngas_local;
            const int has_wakeup = (WakeupDirty && WakeupDirtyValid) ? 1 : 0;
            const bool host_direct = (gizmo_gpu_memory_is_host_coherent() != 0);
            auto copy_slot = [&](int dst, int src, int with_cells) -> bool {
                note_shadow_write(dst);
                if(!host_direct) {
                    const int rc = gpu_domain_move_records(&dst, &src, 1, with_cells);
                    if(rc > 0) {return true;}
                    if(rc < 0) {shadow_overflow = true; return false;}
                }
                P[dst] = P[src];
                if(with_cells) {CellP[dst] = CellP[src];}
                return true;
            };
            for(int q = n_meta - 1; q >= 0; q--)
            {
                const GpuDeadMeta &m = dead_meta[(size_t)q];
                const int idx = m.idx;
                if(idx < 0 || idx >= cur_n) {continue;}
#ifdef GALSF_RESOLVEDISM_RECORDS
                if(m.star_idx > 0) {single_star_record_free(m.star_idx);}
#endif
                if(m.type == 0) {
                    TimeBinCountGas[m.timebin]--;
                    count_gaselim++;
                } else if(m.type == 5) {
                    TimeBinCountSink[m.timebin]--;
                    count_sink_elim++;
                }
                TimeBinCount[m.timebin]--;
                if(TimeBinActive[m.timebin]) {NumForceUpdate--;}
                count_elim++;
                if(m.type == 0 && cur_g > 0)
                {
                    const int gas_last = cur_g - 1;
                    if(idx != gas_last) {
                        if(!copy_slot(idx, gas_last, 1)) {ok = false; break;}
                        tree_batch.swap(idx, gas_last);
                        if(has_wakeup) {
                            const unsigned char w_gas = WakeupDirty[gas_last];
                            WakeupDirty[idx] = w_gas;
                            if(w_gas) {wakeup_sidecar_mark_block_host(idx >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                        }
                    }
                    const int tail = cur_n - 1;
                    if(gas_last != tail) {
                        if(!copy_slot(gas_last, tail, 0)) {ok = false; break;}
                        tree_batch.swap(gas_last, tail);
                        tree_batch.remove(tail);
                        if(has_wakeup) {
                            const unsigned char w_end = WakeupDirty[tail];
                            WakeupDirty[gas_last] = w_end;
                            WakeupDirty[tail] = 0;
                            if(w_end) {wakeup_sidecar_mark_block_host(gas_last >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                        }
                    } else {
                        tree_batch.remove(tail);
                        if(has_wakeup) {WakeupDirty[tail] = 0;}
                    }
                    cur_g--; cur_n--;
                }
                else
                {
                    const int tail = cur_n - 1;
                    if(idx != tail) {
                        if(!copy_slot(idx, tail, 0)) {ok = false; break;}
                        tree_batch.swap(idx, tail);
                        if(has_wakeup) {
                            const unsigned char w_end = WakeupDirty[tail];
                            WakeupDirty[idx] = w_end;
                            WakeupDirty[tail] = 0;
                            if(w_end) {wakeup_sidecar_mark_block_host(idx >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                        }
                    } else {
                        if(has_wakeup) {WakeupDirty[tail] = 0;}
                    }
                    tree_batch.remove(tail);
                    cur_n--;
                }
            }
            if(ok) {
                ngas_local = cur_g; numpart_local = cur_n; used_parallel_elim = 1;
            } else {
                used_parallel_elim = 1;
            } /* post-launch device failure requested controlled stop */
        }
    }
    if(!used_parallel_elim && gpu_scanned_dead && !repair_walk_links && gizmo_controlled_stop_local_reason() == NULL
       && first_bad < numpart_local && (gpu_n_dead_gas + gpu_n_dead_nongas) > 0)
    {
        /* Device two-phase compaction: gather only dead metadata to host, build identical
         * disjoint Phase-1 (gas) and Phase-2 (non-gas) move lists without touching HBM P[]
         * from CPU, and execute both record-move phases in HBM before applying metadata updates. */
        const long long n_dead_gas = gpu_n_dead_gas;
        const long long n_dead_nongas = gpu_n_dead_nongas;
        const long long n_dead_tot = n_dead_gas + n_dead_nongas;
        std::vector<GpuDeadMeta> dead_meta;
        std::vector<unsigned char> is_dead;
        std::vector<int> gas_dst, gas_src, ng_dst, ng_src;
        bool vec_ok = true;
        try {
            dead_meta.resize((size_t) n_dead_tot);
            is_dead.assign((size_t) (numpart_local - first_bad), 0);
            gas_dst.reserve((size_t) n_dead_gas);
            gas_src.reserve((size_t) n_dead_gas);
            ng_dst.reserve((size_t) n_dead_tot);
            ng_src.reserve((size_t) n_dead_tot);
        } catch(const std::bad_alloc &) {
            vec_ok = false;
        }
        int n_meta = 0;
        if(vec_ok && gpu_domain_rearrange_gather_dead(first_bad, numpart_local, dead_meta.data(), (int) n_dead_tot, &n_meta)
           && n_meta == (int) n_dead_tot)
        {
            for(int q = 0; q < n_meta; q++) {
                const int idx = dead_meta[q].idx;
                if(idx >= first_bad && idx < numpart_local) {is_dead[(size_t) (idx - first_bad)] = 1;}
            }
            auto host_is_dead = [&](int idx) -> bool {
                return (idx >= first_bad) && (is_dead[(size_t) (idx - first_bad)] != 0);
            };
            const int new_ngas = ngas_local - (int) n_dead_gas;
            const int new_numpart = numpart_local - (int) n_dead_tot;
            /* Phase 1 pairing: dead gas slots in [0, new_ngas) <- live gas slots in [new_ngas, ngas_local). */
            {
                int lo = (first_bad < new_ngas) ? first_bad : new_ngas;
                int hi = ngas_local - 1;
                while(lo < new_ngas)
                {
                    if(!host_is_dead(lo)) {lo++; continue;}
                    while(hi >= new_ngas && host_is_dead(hi)) {hi--;}
                    if(hi < new_ngas) {break;}
                    gas_dst.push_back(lo);
                    gas_src.push_back(hi);
                    lo++; hi--;
                }
            }
            /* Phase 2 pairing: free slots in [new_ngas, new_numpart) <- live non-gas slots in [max(new_numpart, ngas_local), numpart_local). */
            {
                const int ng_src_min = (new_numpart > ngas_local) ? new_numpart : ngas_local;
                int hi = numpart_local - 1;
                for(int lo = new_ngas; lo < new_numpart; lo++)
                {
                    if(lo >= ngas_local && !host_is_dead(lo)) {continue;}
                    while(hi >= ng_src_min && host_is_dead(hi)) {hi--;}
                    if(hi < ng_src_min) {break;}
                    ng_dst.push_back(lo);
                    ng_src.push_back(hi);
                    hi--;
                }
            }
            const int n_gas_mv = (int) gas_dst.size();
            const int n_ng_mv  = (int) ng_dst.size();
            const int rc_mv = gpu_domain_move_records_two_phase(
                n_gas_mv > 0 ? gas_dst.data() : NULL, n_gas_mv > 0 ? gas_src.data() : NULL, n_gas_mv,
                n_ng_mv  > 0 ? ng_dst.data()  : NULL, n_ng_mv  > 0 ? ng_src.data()  : NULL, n_ng_mv);
            if(rc_mv > 0)
            {
                for(int q = 0; q < n_meta; q++) {
                    const struct GpuDeadMeta &m = dead_meta[q];
#ifdef GALSF_RESOLVEDISM_RECORDS
                    if(m.star_idx > 0) {single_star_record_free(m.star_idx);}
#endif
                    if(m.type == 0) {
                        TimeBinCountGas[m.timebin]--;
                        count_gaselim++;
                    } else if(m.type == 5) {
                        TimeBinCountSink[m.timebin]--;
                        count_sink_elim++;
                    }
                    TimeBinCount[m.timebin]--;
                    if(TimeBinActive[m.timebin]) {NumForceUpdate--;}
                    count_elim++;
                }
                const int has_wakeup = (WakeupDirty && WakeupDirtyValid) ? 1 : 0;
                for(int q = 0; q < n_gas_mv; q++) {
                    const int d = gas_dst[q], s = gas_src[q];
                    note_shadow_write(d);
                    force_tree_swap_attachment_slots(d, s);
                    if(has_wakeup) {
                        const unsigned char w = WakeupDirty[s];
                        WakeupDirty[d] = w;
                        if(w) {wakeup_sidecar_mark_block_host(d >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                    }
                }
                for(int q = 0; q < n_ng_mv; q++) {
                    const int d = ng_dst[q], s = ng_src[q];
                    note_shadow_write(d);
                    force_tree_swap_attachment_slots(d, s);
                    if(has_wakeup) {
                        const unsigned char w = WakeupDirty[s];
                        WakeupDirty[d] = w;
                        if(w) {wakeup_sidecar_mark_block_host(d >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                    }
                }
                if(has_wakeup) {
                    for(int k = new_numpart; k < numpart_local; k++) {WakeupDirty[k] = 0;}
                }
                ngas_local = new_ngas;
                numpart_local = new_numpart;
                used_parallel_elim = 1;
                elim_on_device = true;
            }
            else if(rc_mv < 0)
            {
                /* Post-launch device failure already requested controlled stop; do not replay on host. */
                shadow_overflow = true;
                used_parallel_elim = 1;
            }
        }
    }
#endif
#if !defined(CHIMES)
    if(!used_parallel_elim && !repair_walk_links && gizmo_controlled_stop_local_reason() == NULL && first_bad < numpart_local
       && (prefer_host
#ifdef _OPENMP
           || gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) numpart_local)
#endif
          ))
    {
        /* Two-phase disjoint host compaction: matches the GPU two-phase move order exactly
         * (so Step-0 prefer_host is order-identical even without OpenMP) while keeping
         * Phase-1 (gas) and Phase-2 (non-gas) src/dst ranges strictly disjoint. */
        long long n_dead_gas = 0, n_dead_nongas = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:n_dead_gas, n_dead_nongas) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) (numpart_local - first_bad)))
#endif
        for(int k = first_bad; k < numpart_local; k++)
        {
            if(P[k].Mass <= 0 || !isfinite(P[k].Mass))
            {
                if(k < ngas_local) {n_dead_gas++;} else {n_dead_nongas++;}
            }
        }
        const long long n_dead_tot = n_dead_gas + n_dead_nongas;
        if(n_dead_tot > 0 && (prefer_host || n_dead_tot >= 64))
        {
            std::vector<int> gas_dst, gas_src, ng_dst, ng_src;
            bool vec_ok = true;
            try {
                gas_dst.reserve((size_t) n_dead_gas);
                gas_src.reserve((size_t) n_dead_gas);
                ng_dst.reserve((size_t) n_dead_tot);
                ng_src.reserve((size_t) n_dead_tot);
            } catch(const std::bad_alloc &) {
                vec_ok = false;
            }
            if(vec_ok)
            {
                const int new_ngas = ngas_local - (int) n_dead_gas;
                const int new_numpart = numpart_local - (int) n_dead_tot;
                for(int k = first_bad; k < numpart_local; k++)
                {
                    if(P[k].Mass <= 0 || !isfinite(P[k].Mass)) {elim_dead_particle_metadata(k);}
                }
                /* Phase 1 pairing: dead gas slots in [0, new_ngas) <- live gas slots in [new_ngas, ngas_local). */
                if(n_dead_gas > 0)
                {
                    int lo = (first_bad < new_ngas) ? first_bad : new_ngas;
                    int hi = ngas_local - 1;
                    while(lo < new_ngas)
                    {
                        if(P[lo].Mass > 0 && isfinite(P[lo].Mass)) {lo++; continue;}
                        while(hi >= new_ngas && (P[hi].Mass <= 0 || !isfinite(P[hi].Mass))) {hi--;}
                        if(hi < new_ngas) {break;}
                        gas_dst.push_back(lo);
                        gas_src.push_back(hi);
                        lo++; hi--;
                    }
                }
                const int n_gas_mv = (int) gas_dst.size();
                for(int q = 0; q < n_gas_mv; q++) {
                    note_shadow_write(gas_dst[q]);
                    force_tree_swap_attachment_slots(gas_dst[q], gas_src[q]);
                }
                const int has_wakeup = (WakeupDirty && WakeupDirtyValid) ? 1 : 0;
                if(n_gas_mv > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_gas_mv))
#endif
                    for(int q = 0; q < n_gas_mv; q++)
                    {
                        const int d = gas_dst[q], s = gas_src[q];
                        P[d] = P[s];
                        CellP[d] = CellP[s];
                        if(has_wakeup) {
                            const unsigned char w = WakeupDirty[s];
                            WakeupDirty[d] = w;
                            if(w) {wakeup_sidecar_mark_block_host(d >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                        }
                    }
                }
                /* Phase 2 pairing: free slots in [new_ngas, new_numpart) (all [new_ngas, ngas_local) plus dead
                 * non-gas in [ngas_local, new_numpart)) <- live non-gas slots in [max(new_numpart, ngas_local), numpart_local). */
                {
                    const int ng_src_min = (new_numpart > ngas_local) ? new_numpart : ngas_local;
                    const int lo_start = (n_dead_gas > 0) ? new_ngas : first_bad;
                    int hi = numpart_local - 1;
                    for(int lo = lo_start; lo < new_numpart; lo++)
                    {
                        if(lo >= ngas_local && P[lo].Mass > 0 && isfinite(P[lo].Mass)) {continue;}
                        while(hi >= ng_src_min && (P[hi].Mass <= 0 || !isfinite(P[hi].Mass))) {hi--;}
                        if(hi < ng_src_min) {break;}
                        ng_dst.push_back(lo);
                        ng_src.push_back(hi);
                        hi--;
                    }
                }
                const int n_ng_mv = (int) ng_dst.size();
                for(int q = 0; q < n_ng_mv; q++) {
                    note_shadow_write(ng_dst[q]);
                    force_tree_swap_attachment_slots(ng_dst[q], ng_src[q]);
                }
                if(n_ng_mv > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_ng_mv))
#endif
                    for(int q = 0; q < n_ng_mv; q++)
                    {
                        const int d = ng_dst[q], s = ng_src[q];
                        P[d] = P[s];
                        if(has_wakeup) {
                            const unsigned char w = WakeupDirty[s];
                            WakeupDirty[d] = w;
                            if(w) {wakeup_sidecar_mark_block_host(d >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                        }
                    }
                }
                if(has_wakeup) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if((numpart_local - new_numpart) >= 4096)
#endif
                    for(int k = new_numpart; k < numpart_local; k++) {WakeupDirty[k] = 0;}
                }
                ngas_local = new_ngas;
                numpart_local = new_numpart;
                used_parallel_elim = 1;
            }
        }
    }
#endif
    if(!used_parallel_elim) {
    for(i = first_bad; i < numpart_local; i++)
        if(P[i].Mass <= 0 || !isfinite(P[i].Mass))
        {
            const int is_gas = (P[i].Type == 0) ? 1 : 0;
            elim_dead_particle_metadata(i);

            if(is_gas)
            {
                if(i != ngas_local - 1) {note_shadow_write(i);}
                P[i] = P[ngas_local - 1];
                CellP[i] = CellP[ngas_local - 1];
                if(WakeupDirty && WakeupDirtyValid) {
                    const unsigned char w_gas = WakeupDirty[ngas_local - 1];
                    WakeupDirty[i] = w_gas;
                    if(w_gas) {wakeup_sidecar_mark_block_host(i >> WAKEUP_DIRTY_BLOCK_SHIFT);}
                }
                if(repair_walk_links) {tree_batch.swap(i, ngas_local - 1);}
                else {force_tree_swap_attachment_slots(i, ngas_local-1);}
                /* swap with properties of last gas particle (i-- below will force a check of this so its ok) */
#ifdef CHIMES
                free_gas_abundances_memory(&(ChimesGasVars[i]), &ChimesGlobalVars);
                ChimesGasVars[i] = ChimesGasVars[ngas_local - 1];
                ChimesGasVars[ngas_local - 1].abundances = NULL; ChimesGasVars[ngas_local - 1].isotropic_photon_density = NULL; ChimesGasVars[ngas_local - 1].G0_parameter = NULL; ChimesGasVars[ngas_local - 1].H2_dissocJ = NULL;
#endif

                if(ngas_local != numpart_local) {note_shadow_write(ngas_local - 1);}
                P[ngas_local - 1] = P[numpart_local - 1]; /* redirect the final gas pointer to go to the final particle (BH) */
                if(WakeupDirty && WakeupDirtyValid) {
                    const unsigned char w_end = WakeupDirty[numpart_local - 1];
                    WakeupDirty[ngas_local - 1] = w_end;
                    WakeupDirty[numpart_local - 1] = 0;
                    if(w_end && (ngas_local - 1) != (numpart_local - 1)) {
                        wakeup_sidecar_mark_block_host((ngas_local - 1) >> WAKEUP_DIRTY_BLOCK_SHIFT);
                    }
                }
                if(repair_walk_links) {tree_batch.swap(ngas_local - 1, numpart_local - 1); tree_batch.remove(numpart_local - 1);}
                else {force_tree_swap_attachment_slots(ngas_local - 1, numpart_local-1);}
                ngas_local--; /* shorten the total N_gas count */
            }
            else
            {
                if(i != numpart_local - 1) {note_shadow_write(i);}
                P[i] = P[numpart_local - 1]; /* re-directs pointer for this particle to pointer at final particle -- so we
                                        swap the two; note that ordering -does not- matter among the non-fluid/gas cells
                                        so its fine if this mixes up the list ordering of different particle types */
                if(WakeupDirty && WakeupDirtyValid) {
                    const unsigned char w_end = WakeupDirty[numpart_local - 1];
                    WakeupDirty[i] = w_end;
                    WakeupDirty[numpart_local - 1] = 0;
                    if(w_end && i != (numpart_local - 1)) {
                        wakeup_sidecar_mark_block_host(i >> WAKEUP_DIRTY_BLOCK_SHIFT);
                    }
                }
                if(repair_walk_links) {tree_batch.swap(i, numpart_local - 1); tree_batch.remove(numpart_local - 1);}
                else {force_tree_swap_attachment_slots(i, numpart_local - 1);}
            }

            numpart_local--;
            i--;
        }
    }
    if(repair_walk_links) {tree_batch.flush();}
    if(zc_out && !gpu_compacted_zc_exported) {
        if(post_launch_gpu_err || tree_batch.failed) {tree_batch.zc_overflow = true;}
        tree_batch.export_zc_summary();
    }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
    if(tree_batch.mfv_dead_removed) {
        tree_batch.mfv_dead_removed = false;
        if(zc_out && zc_out->ok) {let_note_particle_slots_rearranged_zc();}
        else {let_note_particle_slots_rearranged();}
    }
#endif
    NumPart = numpart_local; N_gas = ngas_local; /* publish compacted counts once */

    {
        long long local[3] = {count_elim, count_gaselim, count_sink_elim}, total[3];
        MPI_Allreduce(local, total, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        tot_elim = total[0]; tot_gaselim = total[1]; tot_sink_elim = total[2];
    }

    if(count_elim) {flag = 1;}

    if(ThisTask == 0) {if(tot_elim > 0) {printf("Rearrange: Eliminated %lld/%lld gas/star particles and merged away %lld sink particles.\n", tot_gaselim, tot_elim - tot_gaselim - tot_sink_elim, tot_sink_elim);}}

    All.TotNumPart -= tot_elim;
    All.TotN_gas -= tot_gaselim;
#ifdef SINK_PARTICLES
    All.TotSinks -= tot_sink_elim;
#endif

    if(count_elim) identity_changed = 1;
    /* Rank-local on purpose: each rank caches its own supply pool and reaches this
     * point independently, so a collective here would be both wrong and a
     * deadlock risk. The consumer decides what to rebuild; nothing is freed from
     * here. */
    if(identity_changed) {
        if(!shadow_overflow && host_walk_shadow_is_populated()) {
            host_walk_shadow_update_after_rearrange(shadow_touched.data(), (int)shadow_touched.size(), NumPart);
        } else {
            host_walk_shadow_invalidate();
        }
        ghost_exchange_supply_identity_changed("rearrange_particle_sequence");
        gpu_sidx_notify_owned_changed();
        gpu_leaf_mirror_note_slots_moved();
        mg_note_gas_slots_changed();
    } else if(shadow_overflow) {
        /* A failed GPU swap can have written slots before reporting failure. */
        host_walk_shadow_invalidate();
    }

    const int local_mutated = (flag || identity_changed || shadow_overflow || post_launch_gpu_err
                               || tree_batch.failed || orig_numpart != NumPart || orig_ngas != N_gas) ? 1 : 0;
    if(local_mutated) {
        gravity_last_ninter_invalidate();
        if(!(zc_out && zc_out->ok)) {
            gpu_topology_forget_nominal_lens();
        }
    }
    int red_in[2] = {flag, local_mutated}, red_out[2] = {0, 0};
    MPI_Allreduce(red_in, red_out, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    flag_sum = red_out[0];
    const int global_mutated = (red_out[1] > 0 || tot_elim > 0) ? 1 : 0;
    if(global_mutated) {
        sync_point_invalidate_active_gas_receipt();
        mg_free_kept_amg_hierarchy(1);
    }
    if(changed_out) {*changed_out = global_mutated;}
    int skip_particle_prefetch = gpu_loop_handled && gpu_scanned_dead
                                 && (count_elim == 0 || elim_on_device)
                                 && !had_grains_promoted && !post_launch_gpu_err && !tree_batch.failed;
    if(flag_sum) {
        const bool local_rebuild_needed = !allow_untouched_fast_path || (local_mutated != 0);
        int intact_dummy = 0;
        if(local_rebuild_needed || !step_active_timebins_intact_for_skip(&intact_dummy)) {
            ensure_host_cold_ready();
        }
        reconstruct_timebins(0, local_rebuild_needed);
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
        if(repair_walk_links) {
            ensure_host_cold_ready();
            hermite_local_sources_rebuild();   /* the indices moved under a standing tree */
            if(NTask > 1) {skip_particle_prefetch = 0;}   /* the host scanned P to rebuild the source list */
        }
#endif
    }
    /* Slots moved and the walk links were not repaired with them (no MAINTAIN_TREE_IN_REARRANGE, or a caller that
       rebuilds the tree anyway), so this tree must not be walked again.  The sink spawn already asks for a rebuild on
       its own account; every other caller that
       re-sequences a live tree needs the same thing, and the one that does not ask for it today is
       the case where the spawn reservoir was over threshold but nothing was actually spawned.  The
       reduced count is what is tested, so every rank reaches the same decision and none of them is
       left walking a tree the others rebuilt. */
    if(flag && !repair_walk_links) {mode_b_host_tree_invalidate(false);}
    if(flag || identity_changed) {nlr_mode_b_sym_step_cache_invalidate();}
    if(flag_sum && !repair_walk_links) {TreeReconstructFlag = 1;}
    wakeup_sidecar_shrink_numpart_host(orig_numpart, NumPart);
    if((flag || identity_changed) && !tree_rebuilt_before_next_walk) {
        const bool device_only_append = append_ordered_on_device && skip_particle_prefetch;
        if(gas_appended_at_tail || !skip_particle_prefetch) {
            gpu_particles_arena_prefetch_after_rearrange(device_only_append);
        }
    }
    if(repair_walk_links && !zc_out && gpu_gravity_tree_slabs_are_raw_ipc()
       && mode_b_host_tree_view_if_ready() == nullptr && !gizmo_controlled_stop_local_reason()) {
        mode_b_host_tree_ensure_for_host_fallback();
    }
}



#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
/* check if a star-star particle pair is eligible to be merged within this model context, when representing essentially degenerate kinematic information (sub-softening) */
double evaluate_starstar_merger_for_starcluster_particle_pair(int i, int j)
{
    if(evaluate_starstar_merger_for_starcluster_eligibility(j)) // already evaluated i, make sure j is also eligible
    {
        double eta_position = STARCLUSTER_MERGER_MAX_SEPARATION_IN_SOFTENINGS, eta_velocity2 = 2.; // variables for below, defined for convenience here
        
        // consider separation and relative velocities
        int k; Vec3<double> dp = P[j].Pos - P[i].Pos; // calculate separation
        nearest_xyz(dp,-1); // correct for box appropriately
        double r2 = dp.norm_sq(); // squared position difference
        
        double eps_i = ForceSoftening_KernelRadius(i), eps_j = ForceSoftening_KernelRadius(j), eps_ij = DMAX(eps_i,eps_j);
        double threshold_separation = eta_position * eps_ij; // threshold separation to consider
        if(r2 > threshold_separation*threshold_separation) {return -1;} // only allow if sufficiently close
        
        Vec3<double> dv = P[j].Vel - P[i].Vel; // calculate velocity difference
        NGB_SHEARBOX_BOUNDARY_VELCORR_(P[i].Pos,P[j].Pos,dv,-1); // correct for box appropriately
        double v2 = dv.norm_sq(); // squared velocity difference
        v2 *= All.cf_a2inv; // physical
        
        double threshold_velocity2 = eta_velocity2 * All.G*(P[i].Mass+P[j].Mass)/(All.cf_atime*sqrt(r2)); // threshold 'escape' velocity to consider
        if(v2 > threshold_velocity2) {return -1;} // only allow if relative velocity is sufficiently low (bound)
        
        return r2; // we'll use this as our threshold criterion (considering the closest pair which meets all our criteria)
    }
    return -1; // default to no merger allowed
}

/* check if a star is -potentially- eligible to enter this subroutine for looking for a merger pair companion, which can only occur if it is sufficiently old and in a very dense region, otherwise it will not be allowed */
int evaluate_starstar_merger_for_starcluster_eligibility(int i)
{
    if(All.Time <= All.TimeBegin) {return 0;} // don't allow on first timestep
    if(P[i].Type != 4) {return 0;} // only stars
    if(P[i].Mass*UNIT_MASS_IN_SOLAR > 1.e6) {return 0;} // stop merging beyond a certain point, only want to downgrade the resolution so much
    double dt_gyr = evaluate_stellar_age_Gyr(i), dt_threshold_gyr = 0.05;
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
    dt_gyr -= P[i].TimeDistribOfStarFormation*UNIT_TIME_IN_GYR; // want to be sure we're this far past the last possible star that formed
#endif
    if(dt_gyr < dt_threshold_gyr) {return 0;} // sufficiently old (don't want to do this for extremely young stars as messes up feedback and early dynamics)
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION // need to figure out if the new version of this makes sense
    double r_NGB = 1.25 * pow((All.DesNumNgb*All.G*P[i].Mass)/P[i].tidal_tensor_mag_prev , 1./3.); // kernel size enclosing some target neighbor number in a constant-density medium
    if(r_NGB > 0.5*ForceSoftening_KernelRadius(i)) {return 0;} // sufficiently dense region (need to have effective nearest-neighbor spacing approaching the minimum softening, with some arbitrary threshold we set)
#elif defined(COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)
    double h_i=ForceSoftening_KernelRadius(i), tidal_mag=0., fac_self=-P[i].Mass*kernel_gravity(0.,1.,1.,1)/(h_i*h_i*h_i); // get what's needed for tidal tensor computation
    tidal_mag -= P[i].tidal_tensorps.trace(); // want the (negative) trace, actually, and in general this -shouldn't- include the self-contribution
    if(tidal_mag > 0) {
        double ngb_dist = 1.25 * pow( (All.DesNumNgb * All.G * P[i].Mass / tidal_mag) , 1./3. ); // distance to the N'th nearest-neighbor
        if(ngb_dist > h_i) {return 0;} // sufficiently dense region (need to have effective nearest-neighbor spacing approaching the minimum softening, with some arbitrary threshold we set)
    }
#else
    if(get_particle_timestep_in_physical(i, P)*UNIT_TIME_IN_GYR*1000. > 0.01) {return 0;} // if the particle is taking a very long timestep, it's probably in a very low-density region, so don't allow it to merge (this is a crude proxy for the local density, but it's very fast to check and works well in practice) 
#endif
    return 1; // allow this particle to -consider- the possibility of a merger
}
#endif



#if defined(FIRE_SUPERLAGRANGIAN_JEANS_REFINEMENT) || defined(SINGLE_STAR_AND_SSP_NUCLEAR_ZOOM)
/* subroutine to check if too little time has passed since the last merge-split, in which case we won't allow it again */
int check_if_sufficient_mergesplit_time_has_passed(int i)
{
    return check_if_sufficient_mergesplit_time_has_passed_core(i, P);
}
#endif

#ifdef GALSF /* star-forming builds only */
/* P[j], a copy of P[i], gets a child number unique within the ID (gizmo_assign_child_identity). Cells stamped by the sink wind
   spawn carry the sink's ID in ID_generation and keep the old rule. Numbers taken from the top-bit range are counted. */
static long long ChildIdsTopBit = 0;
void assign_child_identity(int i, int j)
{
#ifdef SINK_WIND_SPAWN
    if(P[i].ID == All.SpawnedWindCellID || P[i].ID == All.SpawnedWindCellID + 1)
    {
        P[j].ID_child_number = P[i].ID_child_number + (MyIDType)(1 << ((int)P[i].ID_generation));
        P[i].ID_generation = P[i].ID_generation + 1; if(P[i].ID_generation > 30) {P[i].ID_generation = 0;}
        P[j].ID_generation = P[i].ID_generation; return;
    }
#endif
    const int state = gizmo_assign_child_identity(P[i], P[j]);
    if(state == 1) {ChildIdsTopBit++;}
    if(state == 2) {printf("Task %d: ID %llu child %llu has made 2^24 children past bit 31: no child number left\n", ThisTask, (unsigned long long) P[i].ID, (unsigned long long) P[i].ID_child_number); endrun(8889);}
}
void report_child_identity_top_bit(void)
{
    if(ChildIdsTopBit) {printf("Task %d: %lld child numbers taken from the top-bit range (no coded number left in the parent's range)\n", ThisTask, ChildIdsTopBit); ChildIdsTopBit = 0;}
}
#endif
