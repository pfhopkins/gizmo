/* Mode B local neighbor walker — host-side range-walk.
 *
 * See header for design constraints. Returns LOCAL real P[] indices in
 * [0, ghost_get_num_local()) that may be neighbours once drifted to the current
 * time: a superset, since a particle's stored position may be stale.
 * mode_b_drift_and_filter_candidates reduces it to the exact set.
 *
 * SYMMETRIC tree walk prunes internal nodes by the per-type hmax bands
 * (Extnodes[no].hmax_per_type via mode_b_node_symmetric_radius); ONEWAY
 * prunes by h_q alone.
 *
 * The three public tree walks (mode_b_local_neighbor_walk / _walk_and_export /
 * _walk_from_start_nodes) are thin wrappers over the one shared traversal body
 * mode_b_walk_impl below — the same SSOT-body/many-wrappers shape legacy uses
 * (ngb.cc's 8 ngb_treefind_* over one codeblock).
 *
 * Periodic boundaries: handled via NEAREST_XYZ on the displacement.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"   /* motion_bound_widening, particle_motion_speed_bound, drift growth */
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
#include "../gravity/ags_functions.h"     /* ags_density_isactive_P, ags_return_minsoft_P */
#endif
#include "../gravity/forcetree.h"
#include "../gravity/force_node_drift_sync.h"  /* tree_node_bring_current */
#include "ghost_writeback.h"      /* ghost_get_num_local */
#include "ghost_exchange_functions.h" /* gx_extended_overlap_wrap_and_test: canonical-wrap SSOT */
#include "gpu_neighbor_list.h"    /* gizmo_mark_kernel_radius_dirty_indices */
#include "mode_b_local_walker.h"
#include "source_reach_map.h"       /* exact routing at remote top leaves for symmetric exports */

/* Public helper: per-j symmetric radius under policy. Delegates to the SSOT
 * per-particle wrapper in nlr_radius_policy.h, which owns the
 * AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE compile-flag gate. */
double mode_b_neighbor_symmetric_radius(int j, mode_b_radius_policy_t policy)
{
    return nlr_particle_symmetric_radius(P[j], policy);
}

/* Whether P[j] can be a neighbour of this loop at all, whatever its position. */
static inline int particle_is_eligible(int j, unsigned int type_mask)
{
    return (type_mask & (1u << P[j].Type)) && (P[j].Mass > 0);
}

/* Predicate: does P[j], at its current position and radius, satisfy the query (pos, h_q) under
 * search_mode?  Applied only to particles already drifted to the current time. */
/* j_reach_scale: SYMMETRIC-mode multiplier on the j-side kernel radius
 * (1.0 = legacy). TURB_DIFF_DYNAMIC wide-filter loops pass
 * All.TurbDynamicDiffFac so the Mode B reach matches the Mode A scaled-
 * symmetric NGL. It is the TOTAL j-side scale, not one named factor: a caller
 * whose acceptance test applies further multipliers (ghost exchange folds its
 * safety factor in here) must include them, or the walk searches a smaller
 * neighbourhood than the caller then accepts from. */
static inline int particle_passes(int j,
                                  const double pos[3],
                                  double h_q,
                                  unsigned int type_mask,
                                  int search_mode,
                                  mode_b_radius_policy_t radius_policy,
                                  double j_reach_scale)
{
    if(!particle_is_eligible(j, type_mask)) return 0;
    double dx = (double)P[j].Pos[0] - pos[0];
    double dy = (double)P[j].Pos[1] - pos[1];
    double dz = (double)P[j].Pos[2] - pos[2];
    NEAREST_XYZ(dx, dy, dz, 1);
    double r2 = dx*dx + dy*dy + dz*dz;
    double cutoff = h_q;
    if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
        /* Type-aware: only use h_j when it's physically meaningful for
         * j's type under the active radius_policy. For non-gas types
         * without AGS opt-in, h_j contribution is 0 and the test
         * collapses to ONEWAY r < h_q for that j.
         */
        double hj = mode_b_neighbor_symmetric_radius(j, radius_policy) * j_reach_scale;
        if(hj > cutoff) cutoff = hj;
    }
    return r2 < cutoff * cutoff;
}

/* The rule and its input gather are nlr_particle_symmetric_radius_after_drift_P (nlr_radius_policy.h). */
double nlr_particle_symmetric_radius_after_drift(int j, struct particle_data *P_arr,
                                                 mode_b_radius_policy_t radius_policy)
{
    return nlr_particle_symmetric_radius_after_drift_P(j, P_arr, kernel_radius_drift_max_growth_factor(),
                                                       All.MinKernelRadius, radius_policy);
}

/* The leaf test: whether P[j] can satisfy the query once drifted to the current time.  A particle
 * already current (particle_is_current) is tested exactly, before anything else is computed for it, so the
 * envelope below never sees one.  For one behind, the position the drift will give it is known
 * up to a small residual (particle_motion_envelope): that box is tested against the sphere its radius
 * can reach after the drift.  A particle whose motion cannot be bounded is kept: this test may only
 * over-include, and the drift that follows either handles it or stops on the invalid clock, rather
 * than discovery quietly narrowing around it. */
static inline int particle_may_pass(int j,
                                    const double pos[3],
                                    double h_q,
                                    unsigned int type_mask,
                                    int search_mode,
                                    mode_b_radius_policy_t radius_policy,
                                    double j_reach_scale,
                                    integertime ti_now,
                                    const struct DriftKickTableView *drift_tables)
{
    /* most leaves are current, and the envelope would only copy the position before saying so */
    if(particle_is_current(j, P, ti_now)) return particle_passes(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale);
    if(!particle_is_eligible(j, type_mask)) return 0;
    double center[3], hw = 0.0;
    const int motion = particle_motion_envelope(j, P, CellP, ti_now, drift_tables, center, &hw);
    if(motion == PARTICLE_MOTION_UNBOUNDED) return 1;
    double reach = h_q;
    if(search_mode == MODE_B_SEARCH_SYMMETRIC) {
        const double hj = nlr_particle_symmetric_radius_after_drift(j, P, radius_policy) * j_reach_scale;
        if(hj > reach) reach = hj;
    }
    /* The exact point-to-box distance: unlike a node, this box bounds one particle, so the circumsphere
       slack of the node test would only admit more drifts. */
    const double w = hw + motion_envelope_test_slack(center, pos, reach);
    return gx_boxpair_overlap_wrap_and_test(center[0] - pos[0], center[1] - pos[1], center[2] - pos[2],
                                            w, w, w, reach, reach * reach);
}

/* Sphere-vs-AABB pruning test using a caller-supplied (possibly read-only predicted)
 * node box side length `node_len`. Returns 1 if the sphere of radius R centered at
 * pos overlaps the AABB defined by node center + 0.5*node_len.
 * Uses NEAREST_XYZ for periodic minimum image. */
static inline int sphere_aabb_overlap_len(const double pos[3],
                                          const struct NODE *nop,
                                          double node_len,
                                          double R)
{
    /* Node open test.  Both the box wrap (including the shearing-box straddle
     * case) and the legacy acceptance geometry live in the shared predicate, so
     * this walk and the BVH/tile walks cannot drift apart.  A cube's
     * circumradius is 0.866*len, so the shared per-axis-half-width form
     * reproduces the legacy node bound exactly. */
    const double hw = 0.5 * node_len;
    return gx_extended_overlap_wrap_and_test((double)nop->center[0] - pos[0],
                                             (double)nop->center[1] - pos[1],
                                             (double)nop->center[2] - pos[2],
                                             hw, hw, hw, R);
}

/* Mode B SYMMETRIC effective radius for an internal node. Returns
 *   max over types-in-mask of Extnodes[no].hmax_per_type[t]
 * inflated by a slack factor. Per the invariant in allvars.h, each band is
 * already a conservative upper bound across every leaf-policy-selectable
 * radius source for that type — so node-prune does not need to know the
 * caller's radius_policy. Leaf-level predicate (mode_b_neighbor_symmetric_radius)
 * applies the exact policy. Over-opening here is safe (extra candidates
 * filter at the leaf); under-opening would be a correctness bug.
 *
 * Returns 0 if no requested type has a populated band (degenerates to ONEWAY
 * pruning, which is still correct given the leaf-level filter).
 *
 * Node-open slack: none is carried. A drift grows a particle's radius by at
 * most exp(KERNEL_RADIUS_DRIFT_MAX_LOG_CHANGE/NUMDIMS), and force_drift_node
 * grows the node's hmax and bands by aggregate_radius_bound applied to divVmax,
 * the largest growth rate (divergence times dilation factor) of any member whose radius a drift advances by it
 * (particle_radius_drifts_with_divergence_P): uncapped over the node's interval,
 * since a member may drift several times inside it. Over-search is safe (extra
 * candidates filter at the leaf); under-search is a correctness bug. */
static constexpr double MODE_B_NODE_H_SLACK = 0.0;  /* no node-open drift slack; legacy has none (relies on force_update_hmax cadence + 0.866*len node term) */

/* Read-only node box-length and SYMMETRIC per-type radius prediction at ti_now.
 *
 * Phase invariant: no concurrent node writer overlaps mode_b_walk_impl() (tree
 * builds, force_update_tree, force_update_hmax, and serial drifts run in disjoint
 * phases). Reading Ti_current via tree_node_ti_current_acquire() preserves the
 * release-store publication contract of any prior force_drift_node().
 *
 * Matches force_drift_node() / node_motion_advance() / node_hmax_drift() without
 * taking drift locks, writing device-resident Nodes[]/Extnodes[], raising
 * host_lazy_drift_ti, or dirtying the device SoA mirror: node_motion_fold_kick()
 * never alters center, len, vmax, divVmax, or hmax_per_type[]. */
static inline void mode_b_predict_node_bounds(int no,
                                              integertime ti_now,
                                              int oneway,
                                              unsigned int type_mask,
                                              double j_reach_scale,
                                              integertime *last_ti,
                                              double *last_dt_widen,
                                              double *len_out,
                                              double *node_h_out)
{
    const integertime node_ti = tree_node_ti_current_acquire(no);
    double len_now = (double) Nodes[no].len;
    double dt_widen = 0.0;
    if(node_ti != ti_now) {
        if(node_ti != *last_ti) {
            *last_ti = node_ti;
            *last_dt_widen = get_drift_factor_undilated(node_ti, ti_now);
        }
        dt_widen = *last_dt_widen;
        len_now = (double)(MyFloat)(len_now + TREE_NODE_WIDENING_DELTA((double)Extnodes[no].vmax, dt_widen));
    }
    *len_out = len_now;
    if(oneway) {
        *node_h_out = 0.0;
        return;
    }
    const double max_kr = (double) All.MaxKernelRadius;
    const double divvmax = (node_ti != ti_now) ? (double) Extnodes[no].divVmax : 0.0;
    double rmax = 0.0;
    int invalid = 0;
    for(int t = 0; t < 6; t++) {
        if(!(type_mask & (1u << t))) continue;
        double v = (double) Extnodes[no].hmax_per_type[t];
        if(node_ti != ti_now) {
            if(!(v >= 0.0)) { invalid = 1; v = max_kr; }
            else if(v > 0.0) { v = (double)(MyFloat) aggregate_radius_bound(v, divvmax, dt_widen, max_kr, &invalid); }
        }
        if(v > rmax) rmax = v;
    }
    if(invalid) {
        printf("Task=%d node %d: its kernel-length bounds could not be grown (divVmax=%g over dt=%g); set to the ceiling\n",
               ThisTask, no, divvmax, dt_widen);
        fflush(stdout);
        endrun(90000103);
    }
    *node_h_out = rmax * (1.0 + MODE_B_NODE_H_SLACK) * j_reach_scale;
}

/* SYMMETRIC node-open reach: a SINGLE per-type band for BOTH candidate traversal
 * and targeted export (predicted read-only by mode_b_predict_node_bounds() from
 * Extnodes[no].hmax_per_type[t]).  ONEWAY uses h_q (no band).
 *
 * Post-substrate (sink-radius cap + DomainNODE per-type exchange +
 * force_update_hmax post-density per-type exchange), this band is:
 *   - a conservative UPPER BOUND over every leaf-policy-selectable source per type
 *     (allvars.h invariant; the seed is capped at MaxKernelRadius and every kernel/
 *     AGS radius is <= MaxKernelRadius by construction, ForceSoftening seeded
 *     uncapped), so it DOMINATES every radius_policy -- the exact policy filter
 *     lives at the leaf (mode_b_neighbor_symmetric_radius), never the node band;
 *   - cross-rank-correct AND fresh on exactly the nodes the export walk descends:
 *     remote topleaves (DomainNODE pack/apply + force_update_hmax) and their
 *     INTERNAL_TOPLEVEL ancestors (gpu_topnode_moment_resum + post-density
 *     up-propagation) -- so it bounds every loop's j-side reach on remote peers
 *     and the sender never under-routes.
 * Box nesting (box_A superset box_child) + monotone band (band_A = max children)
 * => opening a remote topleaf T opens every ancestor of T, so no export is missed
 * (same strict-refinement guarantee as the LET cover tree).  Hence traversal
 * reach == export reach: ONE open predicate, no scalar/per-type dual path.  The
 * cand_out / export_out sinks choose WHERE a reached node is recorded (local
 * candidate vs remote-topleaf export).  They change the reach in one way only: a
 * walk with no candidate sink does not descend an opened LOCAL topleaf, since
 * nothing below it can export (the walk is read-only and never drifts Nodes[]).
 *
 * (Historically the export decision used the gas-biased cross-rank SCALAR hmax and
 * a fused walk re-tested exports against it; the non-gas SYMMETRIC loops could not
 * be bounded by scalar hmax and stayed on broadcast.  The per-type band above now
 * covers them.) */

/* Build the topleaf reverse map from the DomainNodeIndex SSOT (never from a
 * slot-layout assumption). Sized to the max observed offset; entries outside
 * any topleaf stay -1. O(NTopleaves). */
void ModeBTopleafMap::build(void)
{
    const int tree_base = All.TreeNodeIndexBase;
    int max_off = -1;
    for(int i = 0; i < NTopleaves; i++) {
        const int off = DomainNodeIndex[i] - tree_base;
        if(off < 0) { topnode_map_size = 0; return; }   /* malformed map: disable topleaf detection (walk still exports via pseudo branch) */
        if(off > max_off) max_off = off;
    }
    topnode_map_size = max_off + 1;
    leaf_of_topnode.assign(topnode_map_size, -1);
    for(int i = 0; i < NTopleaves; i++) {
        leaf_of_topnode[DomainNodeIndex[i] - tree_base] = i;
    }
}

/* DomainNodeIndex is written only by a tree build, and every successful build advances
 * force_treebuild_generation(), so the map is rebuilt once per build instead of on every call. */
const ModeBTopleafMap &mode_b_topleaf_map_current(void)
{
    static ModeBTopleafMap map;
    static long built_generation = -1;
    static int built_ntopleaves = -1, built_tree_base = -1;
    const long generation = force_treebuild_generation();
    if(generation != built_generation || NTopleaves != built_ntopleaves || All.TreeNodeIndexBase != built_tree_base) {
        map.build();
        built_generation = generation;
        built_ntopleaves = NTopleaves;
        built_tree_base = All.TreeNodeIndexBase;
    }
    source_reach_map_prepare();
    return map;
}

/* Shared traversal body (SSOT for all three public tree walks).
 *
 * Walks from `start_no`. Local real-particle matches are appended to `cand_out`
 * (nullptr = do not collect). At every remote pseudo-node reached, if
 * `export_out != nullptr` the owner peer + node's DomainNodeIndex is recorded
 * (legacy mode==0 targeted export, ngb_codeblock_after_condition_unthreaded.h:
 * 19-67; modern symbol form matches gravity/forcetree.cc:2173-2210). If
 * `stop_at_toplevel` (legacy mode==1 receiver), the walk returns when it
 * re-enters the top-level tree — the exported subtree is exhausted
 * (after_condition_unthreaded.h:74-81).
 *
 * SYMMETRIC internal-node pruning uses the per-type hmax bands
 * (mode_b_node_symmetric_radius); ONEWAY prunes by h_q alone. A remote top
 * leaf is opened on this rank's copy of its owner's bands, which
 * force_update_hmax exchanges; the shipped query is answered with the owner's
 * own bands. */
static void mode_b_walk_impl(const double pos[3],
                             double h_q,
                             unsigned int type_mask,
                             int search_mode,
                             mode_b_radius_policy_t radius_policy,
                             double j_reach_scale,
                             int start_no,
                             bool stop_at_toplevel,
                             std::vector<int>* cand_out,
                             const ModeBTopleafMap* topleaf_map,
                             ModeBExportSink* export_out)
{
    if(All.TreeNodeIndexBase <= 0 || Nodes == NULL || Nextnode == NULL) return;
    const int num_local = ghost_get_num_local();
    const int tree_base  = All.TreeNodeIndexBase;
    const int tree_slots = All.TreeParticleSlots;
    const int pseudo_start = tree_base + MaxNodes + MaxForeignNodes;
    const int oneway = (search_mode == MODE_B_SEARCH_ONEWAY);
    const integertime ti_now = All.Ti_Current;
    const struct DriftKickTableView drift_tables = drift_kick_table_view_host();
    /* A symmetric export decision consults the source-reach map, keyed by the query's own top leaf. */
    const int reach_map_leaf = (export_out && !oneway) ? source_reach_map_query_leaf(pos) : -1;
    integertime last_node_ti = ti_now;
    double last_dt_widen = 0.0;

    int no = start_no;

    while(no >= 0) {
        if(no >= tree_slots && no < tree_base) {/* An index between the particle slots and the node base belongs to neither, so the tree is
             * malformed; stop rather than read a side array or Nodes[] out of bounds. */
            endrun(90001024); no = -1; continue;}
        if(no < tree_slots) {
            /* Particle leaf. Only return domain-owned local particles (not a
             * ghost import). cand_out==nullptr on a pure export-discovery walk.
             * Recorded if it may be a neighbour once drifted; the exact test
             * waits for the drift. */
            if(cand_out && no < num_local &&
               particle_may_pass(no, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale, ti_now, &drift_tables)) {
                cand_out->push_back(no);
            }
            no = Nextnode[no];
        } else if(no < pseudo_start) {
            /* Internal node. */
            struct NODE *nop = &Nodes[no];
            /* Receiver (legacy mode==1): re-entering the top-level tree means
             * the exported branch is done. */
            if(stop_at_toplevel && (nop->u.d.bitflags & (1 << BITFLAG_TOPLEVEL))) return;
            /* Read-only prediction of box length and (for SYMMETRIC) per-type bands at ti_now. */
            double node_len = 0.0, node_h = 0.0;
            mode_b_predict_node_bounds(no, ti_now, oneway, type_mask, j_reach_scale,
                                       &last_node_ti, &last_dt_widen, &node_len, &node_h);
            /* Single open predicate for traversal AND export: the per-type band
             * for SYMMETRIC (dominant + cross-rank-fresh -> bounds every loop's
             * remote reach), h_q for ONEWAY.  No scalar/per-type dual path. */
            const double R_open = (!oneway && node_h > h_q) ? node_h : h_q;
            int do_open = sphere_aabb_overlap_len(pos, nop, node_len, R_open);
            /* SENDER export event (legacy pseudo-hit equivalence): the walk OPENED
             * a remote-owned TOPLEAF. Legacy would descend to its pseudo child
             * (export + skip); post-LET that child may be the imported foreign
             * subtree, which holds NO owned-local candidates and must NOT be
             * descended in source-export semantics. Export on the SAME predicate
             * that opened it (traversal reach == export reach) and skip to the
             * sibling REGARDLESS (no owned-local candidates below a remote topleaf).
             * A walk that collects no candidates also skips an opened LOCAL topleaf:
             * below it are only this rank's nodes and particles -- no top-level node,
             * so no remote topleaf and no pseudo-node -- and nothing there can export. */
            if(do_open && export_out) {
                const int leaf = topleaf_map->topleaf_of(no, tree_base);
                if(leaf >= 0) {
                    if(DomainTask[leaf] != ThisTask) {
                        /* the node bound opened it; the source-reach map may show no member can pair with this query */
                        if(oneway || source_reach_map_verdict(reach_map_leaf, leaf, no, node_len, pos, h_q, type_mask, j_reach_scale) != 0) {
                            export_out->add(DomainTask[leaf], DomainNodeIndex[leaf]);
                        }
                        no = nop->u.d.sibling;
                        continue;
                    }
                    if(cand_out == nullptr) {
                        no = nop->u.d.sibling;
                        continue;
                    }
                }
            }
            if(do_open) {
                const int child = nop->u.d.nextnode;
                /* Legacy foreign-subtree skip (ALL walk modes): an imported
                 * foreign subtree (post-LET rewire; nodes in [TreeNodeIndexBase+MaxNodes,
                 * pseudo_start)) holds NO owned-local P[] candidates and NO
                 * pseudo-nodes (probe-verified), so no walk mode can gain
                 * anything by descending it — legacy never descends remote
                 * subtrees. Take the sibling. Normally dead code for export-
                 * capable walks (the topleaf branch above skips first); it
                 * covers the malformed-topleaf-map fallback and the plain
                 * local-candidate walk. */
                if(child >= tree_base + MaxNodes && child < pseudo_start) {
                    no = nop->u.d.sibling;
                } else {
                    no = child;
                }
            } else {
                no = nop->u.d.sibling;
            }
        } else {
            /* Pseudo-particle node (cross-rank subtree root; reached only for
             * remote topleaves the LET did not ship/redirect — with the
             * topleaf-boundary export above this branch is normally never hit,
             * but it keeps non-LET / unshipped-leaf / malformed-topleaf-map
             * configs correct). Gate the export on the open predicate against the
             * topleaf node's own geometry (per-type reach for SYMMETRIC), then
             * skip forward exactly as the legacy
             * force walkers: the pseudo index is shifted by the local-node +
             * foreign-node reservation (Phase-9 layout). */
            if(export_out) {
                const int leaf = no - pseudo_start;
                if(leaf >= 0 && leaf < NTopleaves && DomainTask[leaf] != ThisTask) {
                    int do_export = 1;
                    if(!oneway) {   /* re-test at the topleaf's OWN box + per-type reach */
                        const int tl_node = DomainNodeIndex[leaf];
                        if(tl_node >= tree_base && tl_node < pseudo_start) {
                            double tl_len = 0.0, node_h = 0.0;
                            mode_b_predict_node_bounds(tl_node, ti_now, /*oneway=*/0, type_mask, j_reach_scale,
                                                       &last_node_ti, &last_dt_widen, &tl_len, &node_h);
                            const double R_exp_tl = (node_h > h_q) ? node_h : h_q;
                            do_export = sphere_aabb_overlap_len(pos, &Nodes[tl_node], tl_len, R_exp_tl);
                            if(do_export && source_reach_map_verdict(reach_map_leaf, leaf, tl_node, tl_len, pos, h_q, type_mask, j_reach_scale) == 0) {do_export = 0;}
                        }
                    }
                    if(do_export) export_out->add(DomainTask[leaf], DomainNodeIndex[leaf]);
                }
            }
            no = Nextnode[tree_slots + (no - tree_base - MaxNodes - MaxForeignNodes)];
        }
    }
}

/* LOCAL-candidates walk (legacy-mode==0 without export): from root, collect
 * local matches, skip pseudo-nodes. Behavior byte-identical to the prior broadcast-only
 * walker (export_out=nullptr, stop_at_toplevel=false). */
void mode_b_local_neighbor_walk(const double pos[3],
                                double h_q,
                                unsigned int type_mask,
                                int search_mode,
                                mode_b_radius_policy_t radius_policy,
                                std::vector<int>& out,
                                double j_reach_scale)
{
    mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                     /*start_no=*/All.TreeNodeIndexBase, /*stop_at_toplevel=*/false,
                     &out, /*topleaf_map=*/nullptr, /*export_out=*/nullptr);
}

/* SENDER walk: from root, record targeted exports at reached remote topleaves
 * / pseudo-nodes; optionally ALSO collect local candidates in the same
 * traversal (cand_out != nullptr = the FUSED legacy-mode==0 walk: one
 * traversal, two sinks, each gated by its own predicate — see the
 * ModeBWalkReach table). Export decisions always use the cross-rank scalar
 * hmax reach so targeting covers remote h_j. */
void mode_b_walk_and_export(const double pos[3],
                            double h_q,
                            unsigned int type_mask,
                            int search_mode,
                            mode_b_radius_policy_t radius_policy,
                            std::vector<int>* cand_out,
                            const ModeBTopleafMap& topleaf_map,
                            ModeBExportSink& sink,
                            double j_reach_scale)
{
    mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                     /*start_no=*/All.TreeNodeIndexBase, /*stop_at_toplevel=*/false,
                     cand_out, &topleaf_map, &sink);
}

/* RECEIVER walk: resume from each exported start-node (open its children like
 * legacy density.cc:272), stop at the top-level boundary. Multiple entries
 * (legacy NodeList) cover disjoint exported subtrees. */
void mode_b_walk_from_start_nodes(const double pos[3],
                                  double h_q,
                                  unsigned int type_mask,
                                  int search_mode,
                                  mode_b_radius_policy_t radius_policy,
                                  const int *node_list,
                                  int n_nodes,
                                  std::vector<int>& out,
                                  double j_reach_scale)
{
    if(All.TreeNodeIndexBase <= 0 || Nodes == NULL || Nextnode == NULL) return;
    const int tree_base      = All.TreeNodeIndexBase;
    const int foreign_start = tree_base + MaxNodes;
    for(int k = 0; k < n_nodes; k++) {
        const int nl = node_list[k];
        if(nl < 0) break;   /* -1 terminator (legacy NodeList convention) */
        /* Defensive: a start-node arrives over MPI; it is a top leaf this rank owns, so it must be a
         * node of the LOCAL tree.  Skip a corrupt entry rather than walk imported nodes or read past
         * their storage. */
        if(nl < tree_base || nl >= foreign_start) continue;
        const int start = Nodes[nl].u.d.nextnode;   /* open the exported node */
        mode_b_walk_impl(pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale,
                         start, /*stop_at_toplevel=*/true,
                         &out, /*topleaf_map=*/nullptr, /*export_out=*/nullptr);
    }
}

/* Drift a walk's candidates to the current time, then keep exactly those that satisfy the query at
 * their current position and radius, in walk order.  Called only once no walk is running (callers run
 * their walks to completion first), since the walker reads a particle's clock and position plainly. */
void mode_b_drift_and_filter_candidates(const double pos[3],
                                        double h_q,
                                        unsigned int type_mask,
                                        int search_mode,
                                        mode_b_radius_policy_t radius_policy,
                                        double j_reach_scale,
                                        std::vector<int>& cands)
{
    if(cands.empty()) return;
    const int num_local = ghost_get_num_local();
    const integertime time1 = All.Ti_Current;
    /* Fixed stack buffer avoids heap allocation after mutating P[j], so this helper is
     * guaranteed noexcept on the OOM fallback path from mode_b_drift_and_filter_candidates_batch. */
    int drifted_buf[256];
    int n_drifted = 0;
    for(size_t k = 0; k < cands.size(); k++) {
        const int j = cands[k];
        /* drift_particle returns at once for a particle already current, so a j that several
         * queries reached is drifted once. */
        if(j >= 0 && j < num_local && P[j].Ti_current != time1) {
            drift_particle(j, time1);
            drifted_buf[n_drifted++] = j;
            if(n_drifted == 256) {
                gizmo_mark_kernel_radius_dirty_indices(drifted_buf, n_drifted);
                n_drifted = 0;
            }
        }
    }
    /* drift_particle moves the KernelRadius of the particles it advanced, so the spatial index
     * must refresh those rows; a particle already current kept its own. */
    if(n_drifted > 0) {gizmo_mark_kernel_radius_dirty_indices(drifted_buf, n_drifted);}
    size_t n_kept = 0;
    for(size_t k = 0; k < cands.size(); k++) {
        const int j = cands[k];
        if(particle_passes(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale)) {cands[n_kept++] = j;}
    }
    cands.resize(n_kept);
}

void mode_b_drift_and_filter_candidates_batch(const double *queries_4xN,
                                              size_t n_queries,
                                              unsigned int type_mask,
                                              int search_mode,
                                              mode_b_radius_policy_t radius_policy,
                                              double j_reach_scale,
                                              std::vector<std::vector<int>>& per_active_cands)
{
    if(n_queries == 0) {return;}
    if(n_queries < 64) {
        for(size_t aa = 0; aa < n_queries; aa++) {
            std::vector<int>& v = per_active_cands[aa];
            if(v.empty()) {continue;}
            mode_b_drift_and_filter_candidates(&queries_4xN[4 * aa], queries_4xN[4 * aa + 3], type_mask,
                                               search_mode, radius_policy, j_reach_scale, v);
        }
        return;
    }

    const int num_local = ghost_get_num_local();
    const integertime time1 = All.Ti_Current;
    /* Process in bounded query chunks so transient per-thread undrifted-candidate buffers stay
     * bounded even on dense overlapping queries; catch std::bad_alloc inside the OpenMP region
     * and fall back cleanly to the serial per-query helper before any drift in the failed chunk. */
    static constexpr size_t MODE_B_BATCH_CHUNK_QUERIES = 2048;

    for(size_t chunk_beg = 0; chunk_beg < n_queries; chunk_beg += MODE_B_BATCH_CHUNK_QUERIES) {
        const size_t chunk_end = (chunk_beg + MODE_B_BATCH_CHUNK_QUERIES < n_queries)
                                 ? (chunk_beg + MODE_B_BATCH_CHUNK_QUERIES) : n_queries;
        const size_t chunk_n = chunk_end - chunk_beg;
        bool chunk_oom = false;
        std::vector<int> uniq_drift;
        try {
#ifdef _OPENMP
            const int collect_omp = gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, (long long) chunk_n);
            if(collect_omp) {
                const int max_t = omp_get_max_threads();
                std::vector<std::vector<int>> thr_drift((size_t) max_t);
                int oom_flag = 0;
                #pragma omp parallel num_threads(max_t)
                {
                    const int tid = omp_get_thread_num();
                    std::vector<int>& loc = thr_drift[(size_t) tid];
                    #pragma omp for schedule(dynamic, 32)
                    for(size_t aa = chunk_beg; aa < chunk_end; aa++) {
                        if(__atomic_load_n(&oom_flag, __ATOMIC_RELAXED)) {continue;}
                        const std::vector<int>& v = per_active_cands[aa];
                        try {
                            for(size_t k = 0; k < v.size(); k++) {
                                const int j = v[k];
                                if(j >= 0 && j < num_local && P[j].Ti_current != time1) {loc.push_back(j);}
                            }
                        } catch(const std::bad_alloc &) {
                            __atomic_store_n(&oom_flag, 1, __ATOMIC_RELAXED);
                        }
                    }
                }
                if(oom_flag) {
                    chunk_oom = true;
                } else {
                    size_t tot = 0;
                    for(int t = 0; t < max_t; t++) {
                        std::vector<int>& loc = thr_drift[(size_t) t];
                        if(loc.size() > 1) {
                            std::sort(loc.begin(), loc.end());
                            loc.erase(std::unique(loc.begin(), loc.end()), loc.end());
                        }
                        tot += loc.size();
                    }
                    uniq_drift.reserve(tot);
                    for(int t = 0; t < max_t; t++) {
                        uniq_drift.insert(uniq_drift.end(), thr_drift[(size_t) t].begin(), thr_drift[(size_t) t].end());
                        std::vector<int>().swap(thr_drift[(size_t) t]);
                    }
                }
            } else
#endif
            {
                for(size_t aa = chunk_beg; aa < chunk_end; aa++) {
                    const std::vector<int>& v = per_active_cands[aa];
                    for(size_t k = 0; k < v.size(); k++) {
                        const int j = v[k];
                        if(j >= 0 && j < num_local && P[j].Ti_current != time1) {uniq_drift.push_back(j);}
                    }
                }
            }
        } catch(const std::bad_alloc &) {
            chunk_oom = true;
        }

        if(chunk_oom) {
            std::vector<int>().swap(uniq_drift);
            for(size_t aa = chunk_beg; aa < chunk_end; aa++) {
                std::vector<int>& v = per_active_cands[aa];
                if(v.empty()) {continue;}
                mode_b_drift_and_filter_candidates(&queries_4xN[4 * aa], queries_4xN[4 * aa + 3], type_mask,
                                                   search_mode, radius_policy, j_reach_scale, v);
            }
            continue;
        }

        /* Phase 2: deduplicate and drift unique local candidates in parallel OpenMP, then mark
         * kernel-radius dirty once. Preserves the Mode B corridor invariant (no global drift, no
         * arena acquire, no Kokkos fence). */
        if(!uniq_drift.empty()) {
            std::sort(uniq_drift.begin(), uniq_drift.end());
            uniq_drift.erase(std::unique(uniq_drift.begin(), uniq_drift.end()), uniq_drift.end());
            const size_t n_drift = uniq_drift.size();
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 128) if(gizmo_host_threads_take(HOST_THREAD_PARTICLE_LOOP, (long long) n_drift))
#endif
            for(size_t k = 0; k < n_drift; k++) {
                drift_particle(uniq_drift[k], time1);
            }
            gizmo_mark_kernel_radius_dirty_indices(uniq_drift.data(), (int) n_drift);
        }

        /* Phase 3: filter every query's candidate vector in parallel in exact walk order (P[] is now
         * strictly read-only at time1). */
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 32) if(gizmo_host_threads_take(HOST_THREAD_NEIGHBOUR_WORK, (long long) chunk_n))
#endif
        for(size_t aa = chunk_beg; aa < chunk_end; aa++) {
            std::vector<int>& v = per_active_cands[aa];
            if(v.empty()) {continue;}
            const double *pos = &queries_4xN[4 * aa];
            const double h_q  = queries_4xN[4 * aa + 3];
            size_t n_kept = 0;
            for(size_t k = 0; k < v.size(); k++) {
                const int j = v[k];
                if(particle_passes(j, pos, h_q, type_mask, search_mode, radius_policy, j_reach_scale)) {v[n_kept++] = j;}
            }
            v.resize(n_kept);
        }
    }
}
