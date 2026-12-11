/* let_wire_codec.h -- the encoding of one shipped LET node record (struct LETNodeWire), shared by the pack (let_pack.cc), the
 * host install (let_pack.cc) and the device install (gpu_pseudo_update.cc): one field list, one decoder, one link rule.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
#ifndef LET_WIRE_CODEC_H
#define LET_WIRE_CODEC_H

#include <string.h>
#include "../declarations/allvars.h"
#include "let_data.h"
#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#define LET_WIRE_EXIT  (-2)

/* What a single-particle leaf's own values determine.  The constants are written here by the pack for
 * every synthesized leaf; the full list is what a compact LEAF record leaves out and its receiver restores,
 * and what the sender checks before sending a leaf compact.  apply(field, value) assigns (the pack, the
 * decoder) or compares (the sender's check); the one list serves all three, so they cannot drift apart. */
template <class V, class R>
KOKKOS_INLINE_FUNCTION void let_leaf_constant_fields(V &v, R &w, integertime ti_build)
{
    v.apply(w.leaf_tag, (int) LET_LEAF_TAG_REAL_LEAF);
    v.apply(w.node.len, (MyFloat) 0);   /* zero size -- never opens, always treated as multipole */
    v.apply(w.node.u.d.bitflags, (unsigned int)(1u << BITFLAG_MULTIPLEPARTICLES));
    v.apply(w.node.N_part, (long) 1);
    v.apply(w.node.Ti_current, ti_build);
}
template <class V, class R>
KOKKOS_INLINE_FUNCTION void let_leaf_derived_fields(V &v, R &w, integertime ti_build)
{
    let_leaf_constant_fields(v, w, ti_build);
    /* the centre of mass, as the moment computes it for one particle at the leaf's position */
    const MyFloat m = w.node.u.d.mass;
    const Vec3<MyFloat> c = w.node.center;
    v.apply(w.node.u.d.s, (m > 0) ? (Vec3<MyFloat>)((m * c) / m) : c);
    /* the sink fields of a particle that carries no sink, as the moment leaves them */
#ifdef SINK_PHOTONMOMENTUM
    v.apply(w.node.sink_lum, (MyFloat) 0);
    v.apply(w.node.sink_lum_grad, Vec3<MyFloat>{0, 0, 1});
#endif
#ifdef SINK_CALC_DISTANCES
    v.apply(w.node.sink_mass, (MyFloat) 0);
    v.apply(w.node.sink_pos, Vec3<MyFloat>{0, 0, 0});
#if defined(SINK_NODE_MOTION_TRACKED)
    v.apply(w.node.sink_vel, Vec3<MyFloat>{0, 0, 0});
#endif
#if defined(SPECIAL_POINT_MOTION)
    v.apply(w.node.sink_acc, Vec3<MyFloat>{0, 0, 0});
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    v.apply(w.node.N_SINK, (int) 0);
#endif
#endif
}
struct let_leaf_assign {
    template <class T> KOKKOS_INLINE_FUNCTION void apply(T &field, const T &value) {field = value;}
};
struct let_leaf_matches {
    int ok;
    template <class T> KOKKOS_INLINE_FUNCTION void apply(const T &field, const T &value) {if(memcmp(&field, &value, sizeof(T)) != 0) {ok = 0;}}
};

enum {LET_WIRE_KIND_FULL = 1, LET_WIRE_KIND_LEAF = 2};

struct let_wire_writer {
    unsigned char *p;
    template <class T> KOKKOS_INLINE_FUNCTION void field(const T &x) {memcpy(p, &x, sizeof(T)); p += sizeof(T);}
};
struct let_wire_sizer {
    size_t n;
    template <class T> KOKKOS_INLINE_FUNCTION void field(const T &) {n += sizeof(T);}
};
struct let_wire_reader {
    const unsigned char *p, *end;
    int bad;
    template <class T> KOKKOS_INLINE_FUNCTION void field(T &x)
    {
        if(bad || (size_t)(end - p) < sizeof(T)) {bad = 1; return;}
        memcpy(&x, p, sizeof(T)); p += sizeof(T);
    }
};

/* The fields a record of this kind carries, in wire order. */
template <class C, class R>
KOKKOS_INLINE_FUNCTION void let_wire_fields(C &c, R &w, int kind)
{
    const int full = (kind == LET_WIRE_KIND_FULL);
    c.field(w.node.center);
    if(full) {c.field(w.node.len); c.field(w.node.u.d.s);}
    c.field(w.node.u.d.mass);
    if(full) {c.field(w.node.u.d.bitflags);}
    c.field(w.node.u.d.sibling);
    c.field(w.node.u.d.nextnode);
    if(full) {c.field(w.node.Ti_current); c.field(w.node.N_part);}
    c.field(w.node.maxsoft);
#if defined(GRAVTREE_CALCULATE_GAS_MASS_IN_NODE)
    c.field(w.node.gasmass);
#endif
#ifdef GALSF_RESOLVEDISM_TREECOL_PIXELS
    c.field(w.node.dustmass);
#endif
#ifdef RT_USE_GRAVTREE
    c.field(w.node.stellar_lum);
#ifdef CHIMES_STELLAR_FLUXES
    c.field(w.node.chimes_stellar_lum_G0);
    c.field(w.node.chimes_stellar_lum_ion);
#endif
#endif
#ifdef RT_SEPARATELY_TRACK_LUMPOS
    c.field(w.node.rt_source_lum_s);
    c.field(w.extnode.rt_source_lum_vs);
#endif
#ifdef SINK_PHOTONMOMENTUM
    if(full) {c.field(w.node.sink_lum); c.field(w.node.sink_lum_grad);}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
    c.field(w.node.cr_injection);
#endif
#ifdef SINK_CALC_DISTANCES
    if(full) {c.field(w.node.sink_mass); c.field(w.node.sink_pos);}
#if defined(SINK_NODE_MOTION_TRACKED)
    if(full) {c.field(w.node.sink_vel);}
#endif
#if defined(SPECIAL_POINT_MOTION)
    if(full) {c.field(w.node.sink_acc);}
#endif
#if defined(SINK_NODE_MOTION_TRACKED)
    if(full) {c.field(w.node.N_SINK);}
#endif
#if defined(SINGLE_STAR_TIMESTEPPING) && defined(SINGLE_STAR_FB_TIMESTEPLIMIT)
    c.field(w.node.MaxFeedbackVel);
#endif
#endif
#ifdef ADAPTIVE_GRAVSOFT_FROM_TIDAL_CRITERION
    c.field(w.node.tidal_tensorps_prevstep);
#endif
#ifdef DM_SCALARFIELD_SCREENING
    c.field(w.node.s_dm);
    c.field(w.node.mass_dm);
    c.field(w.extnode.vs_dm);
#endif
    c.field(w.extnode.vs);
    c.field(w.extnode.vmax);
    if(full) {c.field(w.leaf_tag); c.field(w.remote_id);}
    c.field(w.leaf_type);
    c.field(w.leaf_ags_zeta);
    c.field(w.leaf_force_softening);
#ifdef HERMITE_FOREIGN_SOURCE_TABLE
    c.field(w.leaf_id);
#endif
}

struct let_wire_link_offset_finder {
    const void *sib_ptr, *next_ptr;
    size_t n, sib_off, next_off;
    template <class T> KOKKOS_INLINE_FUNCTION void field(const T &x)
    {
        if((const void *) &x == sib_ptr)  {sib_off  = n;}
        if((const void *) &x == next_ptr) {next_off = n;}
        n += sizeof(T);
    }
};

KOKKOS_INLINE_FUNCTION size_t let_wire_record_bytes(int kind)
{
    struct LETNodeWire dummy;
    memset(&dummy, 0, sizeof(dummy));
    let_wire_sizer s = {0};
    let_wire_fields(s, dummy, kind);
    return s.n;
}

/* Exact byte offsets of node.u.d.sibling and node.u.d.nextnode inside a compact LEAF wire record,
 * derived from let_wire_fields() so all #ifdef payload layouts stay single-source-of-truth. */
KOKKOS_INLINE_FUNCTION void let_wire_leaf_link_offsets(size_t *sib_off, size_t *next_off)
{
    struct LETNodeWire dummy;
    memset(&dummy, 0, sizeof(dummy));
    let_wire_link_offset_finder f = {&dummy.node.u.d.sibling, &dummy.node.u.d.nextnode, 0, (size_t) -1, (size_t) -1};
    let_wire_fields(f, dummy, LET_WIRE_KIND_LEAF);
    *sib_off  = f.sib_off;
    *next_off = f.next_off;
}

/* Decode one record into the form it is installed in: the whole record zeroed, padding included,
 * then the sent fields read back, then the values that are not sent (a leaf's build time is ti_build, the
 * receiver's current time).  Returns 0 on an unknown kind or a record that runs past the end of its stream. */
KOKKOS_INLINE_FUNCTION int let_wire_decode(int kind, let_wire_reader &rd, struct LETNodeWire *w, integertime ti_build)
{
    memset(w, 0, sizeof(*w));
    if(kind != LET_WIRE_KIND_FULL && kind != LET_WIRE_KIND_LEAF) {return 0;}
    let_wire_fields(rd, *w, kind);
    if(rd.bad) {return 0;}
    /* Not sent, because no reader of an imported node uses them: father (an imported node has no
     * father here); the momentum gathered since a kick and the kick time (read only behind the
     * kicked bit, which no shipped record carries); the kernel-length and divergence bounds (drifted,
     * read by nothing); Flag.  FULL records carry the sender's remote_id so targeted shortfall
     * patching can request missing children in place; compact LEAF records leave remote_id = -1
     * and restore derived leaf fields here. */
    w->node.u.d.father = -1;
    if(kind == LET_WIRE_KIND_LEAF) {w->remote_id = -1; let_leaf_assign set; let_leaf_derived_fields(set, *w, ti_build);}
    return 1;
}

/* Turn a decoded record's wire links into node slots: a link inside its subtree's records [lo, hi) becomes slot_base + link, and
 * LET_WIRE_EXIT becomes exit_to (the subtree's local topleaf continuation).  Returns 0, leaving the record as decoded, when a link
 * is neither. */
KOKKOS_INLINE_FUNCTION int let_wire_link_record(struct LETNodeWire &rec, int lo, int hi, int exit_to, int slot_base)
{
    int &sib = rec.node.u.d.sibling, &next = rec.node.u.d.nextnode;
    const int sib_ok  = (sib == LET_WIRE_EXIT)  || (sib >= lo && sib < hi);
    const int next_ok = (next == LET_WIRE_EXIT) || (next >= lo && next < hi);
    if(!sib_ok || !next_ok) {return 0;}
    sib  = (sib == LET_WIRE_EXIT)  ? exit_to : slot_base + sib;
    next = (next == LET_WIRE_EXIT) ? exit_to : slot_base + next;
    return 1;
}

/* One planned block of a received stream, as offsets into the receive buffer (the form the device install takes): the sender's
 * kind bytes, this block's first record and the end of the sender's stream; records [j0, j1) of the sender's rcount; their slots
 * start at slot_base; their links stay in [lo, hi) and an exit becomes exit_to. */
struct let_install_block {
    long long kinds_off, payload_off, end_off;
    int sender, rcount, j0, j1, slot_base, lo, hi, exit_to;
};

#endif /* LET_WIRE_CODEC_H */
