#ifndef GIZMO_LET_WIRE_SOURCE_H
#define GIZMO_LET_WIRE_SOURCE_H

#include "let_wire_codec.h"
#include "gravtree_moment_kernel.h"
#include "gravtree_moment_sources.h"
#include "gravtree_treecol_pixels.h"

/* Point a moment_node_ref at a wire's own payload storage.  Shared by the single-particle leaf
 * and by the multi-particle leaf's aggregate so both accumulate through the same field wiring;
 * the zeroed wire is the fresh accumulator in either case. */
KOKKOS_INLINE_FUNCTION static void let_wire_moment_ref(struct LETNodeWire *w, moment_node_ref<MyFloat> *ref_out)
{
    moment_node_ref<MyFloat> &ref = *ref_out;
    ref = moment_node_ref<MyFloat>();
    ref.mass     = &w->node.u.d.mass;
    ref.s        = &w->node.u.d.s;
    ref.vs       = &w->extnode.vs;
    ref.Npart    = &w->node.N_part;
    ref.hmax     = &w->extnode.hmax;
    ref.vmax     = &w->extnode.vmax;
    ref.divVmax  = &w->extnode.divVmax;
    ref.maxsoft  = &w->node.maxsoft;
    ref.bitflags = NULL;   /* multiple-particles bit forced below, after finalize */
#ifdef GRAVTREE_CALCULATE_GAS_MASS_IN_NODE
    ref.gasmass  = &w->node.gasmass;
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    ref.dustmass = &w->node.dustmass;
#endif
#ifdef RT_USE_GRAVTREE
    ref.stellar_lum = &w->node.stellar_lum[0];
#ifdef CHIMES_STELLAR_FLUXES
    ref.chimes_G0  = &w->node.chimes_stellar_lum_G0[0];
    ref.chimes_ion = &w->node.chimes_stellar_lum_ion[0];
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    ref.rt_s  = &w->node.rt_source_lum_s;
    ref.rt_vs = &w->extnode.rt_source_lum_vs;
#endif
#ifdef SINK_PHOTONMOMENTUM
    ref.sink_lum      = &w->node.sink_lum;
    ref.sink_lum_grad = &w->node.sink_lum_grad;
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    ref.cr_inject = &w->node.cr_injection;
#endif
#ifdef SINK_CALC_DISTANCES
    ref.sink_mass = &w->node.sink_mass;
    ref.sink_pos  = &w->node.sink_pos;
#if defined(SINK_NODE_MOTION_TRACKED)
    ref.N_SINK   = &w->node.N_SINK;
    ref.sink_vel = &w->node.sink_vel;
#endif
#if defined(SPECIAL_POINT_MOTION)
    ref.sink_acc = &w->node.sink_acc;
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    ref.max_fbvel = &w->node.MaxFeedbackVel;
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    ref.tidal = &w->node.tidal_tensorps_prevstep.data[0];
#endif
#ifdef DM_SCALARFIELD_SCREENING
    ref.mass_dm = &w->node.mass_dm;
    ref.s_dm    = &w->node.s_dm;
    ref.vs_dm   = &w->extnode.vs_dm;
#endif

}

/* Gather ONE particle's source POD.  Split from the emit half below so a multi-particle leaf can
 * gather each member once and then either accumulate the leaf's aggregate or emit that member's
 * own wire from the same gathered copy.  What the two halves together produce for a single
 * particle is what the one function produced before. */
KOKKOS_INLINE_FUNCTION static void let_fill_particle_src(int p_idx, struct particle_data *particles,
                                                         struct gas_cell_data *cells,
                                                         moment_particle_src<MyFloat> *src_out)
{
    const struct particle_data *pa = &particles[p_idx];

    /* Geometry and bounds are read from the caller's arena. Emissivity uses
     * the source gates shared by the tree moment build and the gravity walk. */
    memset(src_out, 0, sizeof(*src_out));
    moment_particle_src<MyFloat> &src = *src_out;
    src.mass              = pa->GravitatingMass();
    src.pos[0] = (double) pa->Pos[0]; src.pos[1] = (double) pa->Pos[1]; src.pos[2] = (double) pa->Pos[2];
    src.vel[0] = (double) pa->Vel[0]; src.vel[1] = (double) pa->Vel[1]; src.vel[2] = (double) pa->Vel[2];
    src.motion_bound      = particle_motion_speed_bound(p_idx, particles, cells);
    src.type              = pa->Type;
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    src.dustmass          = treecol_pixels_dust_mass(p_idx, pa->Mass, particles, cells);
#endif
    /* hmax and divVmax are not sent on the LET wire (let_wire_codec.h), so only sink maxsoft
     * under SINGLE_STAR_SINK_DYNAMICS reads kernel_radius; particle_divvel and radius_drifts stay 0. */
#ifdef SINGLE_STAR_SINK_DYNAMICS
    if(pa->Type == 5) {src.kernel_radius = (double) pa->KernelRadius;}
#endif
    src.force_softening   = ForceSoftening_KernelRadius_P(p_idx, particles);
#if defined(SINK_ALPHADISK_ACCRETION) && defined(RT_USE_TREECOL_FOR_NH)
    src.sink_mass_reservoir = (double) pa->Sink_Mass_Reservoir;
#endif
#if defined(SPECIAL_POINT_MOTION)
    src.acc_prevstep[0] = (double) pa->Acc_Total_PrevStep[0];
    src.acc_prevstep[1] = (double) pa->Acc_Total_PrevStep[1];
    src.acc_prevstep[2] = (double) pa->Acc_Total_PrevStep[2];
#endif
#if defined(SINK_CALC_DISTANCES) && defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    src.max_feedback_vel = (double) pa->MaxFeedbackVel;
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    for(int k = 0; k < 6; k++) { src.tidal_prevstep[k] = (double) pa->tidal_tensorps_prevstep.data[k]; }
#endif
#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM) || defined(COSMIC_RAY_SUBGRID_LEBRON)
    {
        struct gravtree_source_inputs_t in;
        gravtree_fill_particle_source_inputs(p_idx, particles, cells, &in);
#ifdef RT_USE_GRAVTREE
        if(in.rt_active) {
            for(int k = 0; k < N_RT_FREQ_BINS; k++) { src.src_lum[k] = (double) in.src_lum[k]; }
#ifdef CHIMES_STELLAR_FLUXES
            for(int k = 0; k < CHIMES_LOCAL_UV_NBINS; k++) {
                src.src_lum_G0[k]  = in.src_lum_G0[k];
                src.src_lum_ion[k] = in.src_lum_ion[k];
            }
#endif
        }
#endif
#ifdef SINK_PHOTONMOMENTUM
        if(in.bh_active) {
            src.bh_lum      = (double) in.bh_lum;
            src.bh_angle[0] = (double) in.bh_angle[0];
            src.bh_angle[1] = (double) in.bh_angle[1];
            src.bh_angle[2] = (double) in.bh_angle[2];
        }
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        src.cr_inject = (double) in.cr_inject;
#endif
    }
#endif
}

#ifdef LET_FOREIGN_LEAF_IDS
#ifdef KETJU_REGULARIZATION
/* stars made from one gas cell, or from cells split from one, share the ID and differ in the child number */
KOKKOS_INLINE_FUNCTION static MyIDType let_ketju_leaf_key(MyIDType id, MyIDType child)
{
    return (MyIDType) gizmo_rng_particle_identity((uint64_t) id, (uint64_t) child, 0);
}
#endif
/* the identity a single-particle leaf carries to other tasks */
KOKKOS_INLINE_FUNCTION static MyIDType let_leaf_identity(const struct particle_data *pa)
{
#ifdef KETJU_REGULARIZATION
    if(pa->Type == 4) {return let_ketju_leaf_key(pa->ID, pa->ID_child_number);}
#endif
    return pa->ID;
}
#endif

/* This is the pure particle softening; the wire node maximum may also include
 * a sink kernel radius. Foreign-leaf reciprocity uses this identity sidecar. */
KOKKOS_INLINE_FUNCTION static void let_fill_leaf_identity(const struct particle_data &pa, MyFloat softening,
                                                         struct LETNodeWire *w)
{
    w->leaf_type     = pa.Type;
#ifdef LET_FOREIGN_LEAF_IDS
    w->leaf_id       = let_leaf_identity(&pa);
#endif
    w->leaf_force_softening = softening;
    w->leaf_ags_zeta = 0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS)
    if(pa.Type == 0) { w->leaf_ags_zeta = (MyFloat) pa.AGS_zeta; }
#elif defined(ADAPTIVE_GRAVSOFT_FORALL)
    w->leaf_ags_zeta = (MyFloat) pa.AGS_zeta;
#endif
}

/* Emit ONE particle's leaf wire from an already-gathered source POD. */
KOKKOS_INLINE_FUNCTION static void let_emit_particle_leaf_from_src(
    int p_idx, const struct particle_data &pa, const moment_particle_src<MyFloat> *src_in,
    integertime ti_build, int sib_terminator_sentinel, struct LETNodeWire *w)
{
    const moment_particle_src<MyFloat> &src = *src_in;
    Vec3<MyFloat> pos = {(MyFloat) src.pos[0], (MyFloat) src.pos[1], (MyFloat) src.pos[2]};

    memset(w, 0, sizeof(struct LETNodeWire));

    w->remote_id = -1 - p_idx;  /* Negative encoding: this wire stands for a PARTICLE, so RELABEL
                                  * keys it by that particle's index (-1 - rid) and a sibling
                                  * continuation naming the particle resolves to this wire.  Real
                                  * internal nodes carry their own index instead.  What the wire IS
                                  * -- leaf, aggregate, truncated -- is carried by leaf_tag alone;
                                  * the receiver does not reconstruct sender indices and never
                                  * branches on this sign. */

    /* Point a moment_node_ref at the wire's payload storage and run the shared
     * add_particle + finalize (zero == the memset above for a fresh leaf). */
    moment_node_ref<MyFloat> ref;
    let_wire_moment_ref(w, &ref);
    moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, src);
    moment_finalize<MyFloat>(ref, pos);

    /* wire topology + the forced multiple-particles bit (finalize left bitflags
     * untouched since ref.bitflags was null). */
    w->node.center       = pos;
    w->node.u.d.sibling  = sib_terminator_sentinel;
    w->node.u.d.nextnode = sib_terminator_sentinel;
    w->node.u.d.father   = -1;  /* foreign nodes have no father in OUR tree */
    let_leaf_assign set;
    let_leaf_constant_fields(set, *w, ti_build);   /* tag, size, flags, count, build time */
    w->extnode.Ti_lastkicked = ti_build;
    w->extnode.Flag = 0;

    let_fill_leaf_identity(pa, (MyFloat) src.force_softening, w);
}

#endif
