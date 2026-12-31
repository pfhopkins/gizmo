#ifndef GIZMO_GPU_LET_SOURCE_H
#define GIZMO_GPU_LET_SOURCE_H

/* The LET source pack takes the same device-callable emission inputs as the
 * gravity walk. Tabulated cosmologies keep those callbacks on the host. */
#if defined(GRAVTREE_SOURCE_LAZY_SUPPORTED) || (!defined(RT_USE_GRAVTREE) && \
    !defined(SINK_PHOTONMOMENTUM) && !defined(COSMIC_RAY_SUBGRID_LEBRON))
#define GIZMO_GPU_LET_NATIVE_SOURCE 1
#endif

#ifdef GIZMO_GPU_LET_NATIVE_SOURCE

#if defined(RT_USE_GRAVTREE) || defined(SINK_PHOTONMOMENTUM)
#include "../mesh/kernel.h"
#endif
#define GRAVTREE_SOURCE_DEVICE_TU
#ifdef RT_USE_GRAVTREE
#include "../radiation/rt_functions.h"
#endif
#ifdef SINK_PHOTONMOMENTUM
#include "../sinks/sink_functions.h"
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
#include "../eos/cosmic_ray_fluid/cosmic_ray_functions.h"
#endif
#include "let_wire_source.h"
#undef GRAVTREE_SOURCE_DEVICE_TU

#include "gpu_let_pack.h"
#include "gpu_tree_soa_moments.h"

/* A value copy of the finalized tree and particle arena views. All source
 * node indices are absolute; the TreeSoA arrays themselves start at node_base. */
struct GpuLetSource {
    gpu_gravity_tree_soa_t tree;
    struct particle_data *particles;
    struct gas_cell_data *cells;
    integertime ti_build;
    int node_base, live_nodes, particle_slots, npart;

    KOKKOS_INLINE_FUNCTION void emit_zero_tombstone(LETNodeWire &wire) const
    {
        memset(&wire, 0, sizeof(wire));
        wire.remote_id = INT_MIN;
        wire.node.Ti_current = ti_build;
        wire.node.u.d.bitflags = 1u << BITFLAG_MULTIPLEPARTICLES;
        wire.leaf_tag = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
    }

    KOKKOS_INLINE_FUNCTION void fill_split_pair_geometry(int p, int q, LETNodeWire &wire) const
    {
        Vec3<double> sep = {(double) particles[q].Pos[0] - (double) particles[p].Pos[0],
                            (double) particles[q].Pos[1] - (double) particles[p].Pos[1],
                            (double) particles[q].Pos[2] - (double) particles[p].Pos[2]};
        nearest_xyz(sep, -1);
        double max_abs = fabs(sep[0]);
        if(fabs(sep[1]) > max_abs) {max_abs = fabs(sep[1]);}
        if(fabs(sep[2]) > max_abs) {max_abs = fabs(sep[2]);}
        wire.node.center = Vec3<MyFloat>{
            (MyFloat)((double) particles[p].Pos[0] + 0.5 * sep[0]),
            (MyFloat)((double) particles[p].Pos[1] + 0.5 * sep[1]),
            (MyFloat)((double) particles[p].Pos[2] + 0.5 * sep[2])};
        wire.node.len = (MyFloat)(2.0 * max_abs);
        wire.node.u.d.bitflags = 1u << BITFLAG_MULTIPLEPARTICLES;
#ifdef STELLAR_DILATION_LOCAL_FRAME
        if(particles[p].Type == 4 && particles[q].Type == 4) {
            wire.node.u.d.bitflags |= 1u << BITFLAG_PURE_TYPE4_NODE;
        }
#endif
        wire.node.Ti_current = ti_build;
        wire.leaf_tag = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
    }

    KOKKOS_INLINE_FUNCTION bool materialize_split_pair(int p, int q, LETNodeWire &wire) const
    {
        if(!is_particle(p) || !is_particle(q)) {return false;}
        memset(&wire, 0, sizeof(wire));
        wire.remote_id = INT_MIN;
        moment_node_ref<MyFloat> ref;
        let_wire_moment_ref(&wire, &ref);
        moment_particle_src<MyFloat> sp, sq;
        let_fill_particle_src(p, particles, cells, &sp);
        let_fill_particle_src(q, particles, cells, &sq);
        moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, sp);
        moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, sq);
        fill_split_pair_geometry(p, q, wire);
        moment_finalize<MyFloat>(ref, wire.node.center);
        return true;
    }

    KOKKOS_INLINE_FUNCTION bool is_particle(int p) const
    {
        return p >= 0 && p < particle_slots && p < npart;
    }

    KOKKOS_INLINE_FUNCTION bool is_node(int no) const
    {
        return no >= node_base && no - node_base < live_nodes;
    }

#if TREE_LEAF_BUCKET_SIZE > 1
    KOKKOS_INLINE_FUNCTION int bucket_slot(int parent, int head, int &boundary) const
    {
        const int *suns = tree.suns_backup + (long)(parent - node_base) * 8;
        int slot = 0;
        while(slot < 8 && suns[slot] != head) {++slot;}
        if(slot == 8) {return -1;}
        for(int k = slot + 1; k < 8; ++k) {
            if(suns[k] >= 0) {boundary = suns[k]; break;}
        }
        return slot;
    }

    KOKKOS_INLINE_FUNCTION int bucket_members(int parent, int head, int sib_terminator,
                                             int &slot, int &boundary, int *members) const
    {
        boundary = sib_terminator;
        slot = bucket_slot(parent, head, boundary);
        if(slot < 0) {return 0;}
        int n = 0;
        for(int p = head; p != boundary; p = tree.nextnode_aux[p]) {
            if(!is_particle(p) || p >= tree.nextnode_aux_size || n == LET_BUCKET_MAX_REFIT_MEMBERS) {return -1;}
            if(members) {members[n] = p;}
            ++n;
        }
        return n > 0 ? n : -1;
    }

    KOKKOS_INLINE_FUNCTION void bucket_geometry(int parent, int slot, bool parent_cube,
                                                double *cen, double &len) const
    {
        const int k = parent - node_base;
        len = (double) tree.len[k];
        const double off = 0.25 * len;
        for(int d = 0; d < 3; ++d) {
            cen[d] = (double) tree.center[k][d];
            if(!parent_cube) {cen[d] += (slot & (1 << d)) ? off : -off;}
        }
        if(!parent_cube) {len *= 0.5;}
    }

    KOKKOS_INLINE_FUNCTION bool bucket_member_outside(int parent, int slot, int p) const
    {
        double cen[3], len;
        bucket_geometry(parent, slot, false, cen, len);
        const double half = 0.25 * (double) tree.len[parent - node_base];
        Vec3<double> sep = {(double) particles[p].Pos[0] - cen[0],
                            (double) particles[p].Pos[1] - cen[1],
                            (double) particles[p].Pos[2] - cen[2]};
        nearest_xyz(sep, -1);
        return fabs(sep[0]) > half || fabs(sep[1]) > half || fabs(sep[2]) > half;
    }

    /* The opening fold accumulates in tree order, matching add_particle and finalize. */
    KOKKOS_INLINE_FUNCTION void bucket_opening_member(int p, GpuLetBucketOpeningMember &out) const
    {
        const particle_data &pa = particles[p];
        const double m = pa.GravitatingMass();
        const Vec3<MyFloat> weighted = moment_weighted_vec3<MyFloat>(m, pa.Pos[0], pa.Pos[1], pa.Pos[2]);
        for(int d = 0; d < 3; ++d) {out.weighted[d] = (double) weighted[d];}
        out.mass = (MyFloat) m;
        MyFloat soft = (MyFloat) ForceSoftening_KernelRadius_P(p, particles);
#ifdef SINGLE_STAR_SINK_DYNAMICS
        if(pa.Type == 5 && (MyFloat) pa.KernelRadius > soft) {soft = (MyFloat) pa.KernelRadius;}
#endif
        out.soft = (double) soft;
        out.vmax = (MyFloat) particle_motion_speed_bound(p, particles, cells);
        out.nsink = 0;
#if (defined(SINGLE_STAR_TIMESTEPPING) || defined(SINGLE_STAR_FIND_BINARIES)) && defined(SINGLE_STAR_DIRECT_GRAVITY_RADIUS)
        out.nsink = pa.Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES;
#endif
    }

    KOKKOS_INLINE_FUNCTION void bucket_opening(int head, int n, const double *cen,
                                               Vec3<double> &com, double &mass, double &soft,
                                               double &vmax, int &nsink) const
    {
        Vec3<MyFloat> weighted = {};
        MyFloat m = 0, maxsoft = 0, vmax_bound = 0;
        nsink = 0;
        for(int j = 0, p = head; j < n; ++j, p = tree.nextnode_aux[p]) {
            GpuLetBucketOpeningMember member;
            bucket_opening_member(p, member);
            m += (MyFloat) member.mass;
            for(int d = 0; d < 3; ++d) {weighted[d] += (MyFloat) member.weighted[d];}
            if(member.soft > maxsoft) {maxsoft = (MyFloat) member.soft;}
            if(member.vmax > vmax_bound) {vmax_bound = (MyFloat) member.vmax;}
            nsink += member.nsink;
        }
        const Vec3<MyFloat> center = {(MyFloat) cen[0], (MyFloat) cen[1], (MyFloat) cen[2]};
        const Vec3<MyFloat> cm = m > 0 ? weighted / m : center;
        com = Vec3<double>{(double) cm[0], (double) cm[1], (double) cm[2]};
        mass = (double) m;
        soft = (double) maxsoft;
        vmax = (double) vmax_bound;
    }

    KOKKOS_INLINE_FUNCTION bool materialize_bucket(int parent, int head, LETNodeWire &wire) const
    {
        if(!is_node(parent)) {return false;}
        int boundary = tree.sibling[parent - node_base];
        const int slot = bucket_slot(parent, head, boundary);
        if(slot < 0) {return false;}

        moment_node_ref<MyFloat> ref;
        let_wire_moment_ref(&wire, &ref);
        int n = 0;
        bool parent_cube = false;
#ifdef STELLAR_DILATION_LOCAL_FRAME
        bool all_type4 = true;
#endif
        for(int p = head; p != boundary; p = tree.nextnode_aux[p]) {
            if(!is_particle(p) || p >= tree.nextnode_aux_size || ++n > LET_BUCKET_MAX_REFIT_MEMBERS) {return false;}
            if(!parent_cube) {parent_cube = bucket_member_outside(parent, slot, p);}
            moment_particle_src<MyFloat> source;
            let_fill_particle_src(p, particles, cells, &source);
            moment_accum_add_particle<moment_plain_ops, MyFloat>(ref, source);
#ifdef STELLAR_DILATION_LOCAL_FRAME
            all_type4 = all_type4 && particles[p].Type == 4;
#endif
        }
        if(n == 0) {
            emit_zero_tombstone(wire);
            return true;
        }

        double cen[3], len;
        bucket_geometry(parent, slot, parent_cube, cen, len);
        wire.node.center = Vec3<MyFloat>{(MyFloat) cen[0], (MyFloat) cen[1], (MyFloat) cen[2]};
        moment_finalize<MyFloat>(ref, wire.node.center);
        wire.node.len = (MyFloat) len;
        wire.node.u.d.bitflags = 1u << BITFLAG_MULTIPLEPARTICLES;
#ifdef STELLAR_DILATION_LOCAL_FRAME
        if(all_type4) {wire.node.u.d.bitflags |= 1u << BITFLAG_PURE_TYPE4_NODE;}
#endif
        wire.node.Ti_current = ti_build;
        wire.leaf_tag = LET_LEAF_TAG_TRUNCATED_AGGREGATE;
        return true;
    }
#endif

    KOKKOS_INLINE_FUNCTION bool materialize(const GpuLetSelection &selection, LETNodeWire &wire) const
    {
        const int source = selection.source;
        const int aux = selection.aux;
        if(source == INT_MIN && aux < 0) {
            emit_zero_tombstone(wire);
        } else if(source < 0 && aux <= -2) {
            if(!materialize_split_pair(~source, -(aux + 2), wire)) {return false;}
        } else if(source < 0 && aux < 0) {
            const int p = ~source;
            if(!is_particle(p)) {return false;}
            moment_particle_src<MyFloat> particle_src;
            let_fill_particle_src(p, particles, cells, &particle_src);
            let_emit_particle_leaf_from_src(p, particles[p], &particle_src, ti_build, LET_WIRE_EXIT, &wire);
        } else {
            memset(&wire, 0, sizeof(wire));
            wire.remote_id = source;
            if(source < 0) {
#if TREE_LEAF_BUCKET_SIZE > 1
                if(!materialize_bucket(aux, ~source, wire)) {return false;}
#else
                return false;
#endif
            } else {
                if(!is_node(source)) {return false;}
                const int k = source - node_base;
                wire.node.center = tree.center[k];
                wire.node.len = tree.len[k];
                wire.node.Ti_current = tree.node_ti[k];
                gpu_tree_soa_moments_to_aos(tree, wire.node, wire.extnode, k);
#ifdef STELLAR_DILATION_LOCAL_FRAME
                if(!(wire.node.u.d.bitflags & (1u << BITFLAG_INTERNAL_TOPLEVEL)) &&
                   NODE_TYPE_PRESENCE(wire.node.u.d.bitflags) == (1u << 4)) {
                    wire.node.u.d.bitflags |= 1u << BITFLAG_PURE_TYPE4_NODE;
                }
#endif
                wire.node.u.d.bitflags &= ~BITFLAG_TYPEPRESENT_MASK;
                wire.leaf_tag = aux;
                if(aux == LET_LEAF_TAG_REAL_LEAF) {
                    const int p = tree.nextnode[k];
                    if(!is_particle(p)) {return false;}
                    let_fill_leaf_identity(particles[p], (MyFloat) ForceSoftening_KernelRadius_P(p, particles), &wire);
                    wire.node.u.d.bitflags |= 1u << BITFLAG_MULTIPLEPARTICLES;
                }
            }
        }
        wire.node.u.d.father = -1;
        wire.node.u.d.sibling = selection.sibling;
        wire.node.u.d.nextnode = selection.nextnode;
        return true;
    }

    KOKKOS_INLINE_FUNCTION int classify_node_selection(const GpuLetSelection &selection) const
    {
        /* Fast O(1) classifier for non-real-leaf selections (NODE, TRUNC_NODE, TRUNC_BUCKET)
         * matching let_wire_classify_leaf_ex() bit-for-bit without full record materialization. */
        if(selection.source >= 0) {
            if(!is_node(selection.source)) {return LET_WIRE_KIND_FULL;}
#ifdef SINK_CALC_DISTANCES
            const int k = selection.source - node_base;
            const MyFloat zero_f = (MyFloat) 0;
            const Vec3<MyFloat> zero_v = {(MyFloat) 0, (MyFloat) 0, (MyFloat) 0};
            const MyFloat sm = (MyFloat) tree.sink_mass[k];
            if(!let_bytes_equal(&sm, &zero_f, sizeof(MyFloat))) {return LET_WIRE_KIND_FULL;}
            const Vec3<MyFloat> sp = {(MyFloat) tree.sink_pos[k][0], (MyFloat) tree.sink_pos[k][1], (MyFloat) tree.sink_pos[k][2]};
            if(!let_bytes_equal(&sp, &zero_v, sizeof(Vec3<MyFloat>))) {return LET_WIRE_KIND_FULL;}
#ifdef SINK_NODE_MOTION_TRACKED
            const Vec3<MyFloat> sv = {(MyFloat) tree.sink_vel[k][0], (MyFloat) tree.sink_vel[k][1], (MyFloat) tree.sink_vel[k][2]};
            if(!let_bytes_equal(&sv, &zero_v, sizeof(Vec3<MyFloat>))) {return LET_WIRE_KIND_FULL;}
            const int ns = tree.N_SINK[k];
            if(ns != 0) {return LET_WIRE_KIND_FULL;}
#endif
#ifdef SPECIAL_POINT_MOTION
            const Vec3<MyFloat> sa = {(MyFloat) tree.sink_acc[k][0], (MyFloat) tree.sink_acc[k][1], (MyFloat) tree.sink_acc[k][2]};
            if(!let_bytes_equal(&sa, &zero_v, sizeof(Vec3<MyFloat>))) {return LET_WIRE_KIND_FULL;}
#endif
#endif
            return LET_WIRE_KIND_NODE_COMPACT;
        }
#if TREE_LEAF_BUCKET_SIZE > 1
        if(selection.aux >= 0 && is_node(selection.aux)) {
#ifdef SINK_CALC_DISTANCES
            const int head = ~selection.source;
            int boundary = tree.sibling[selection.aux - node_base];
            const int slot = bucket_slot(selection.aux, head, boundary);
            if(slot < 0) {return LET_WIRE_KIND_FULL;}
            int n = 0;
            for(int p = head; p != boundary; p = tree.nextnode_aux[p]) {
                if(!is_particle(p) || p >= tree.nextnode_aux_size || ++n > LET_BUCKET_MAX_REFIT_MEMBERS) {return LET_WIRE_KIND_FULL;}
                if(particles[p].Type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) {return LET_WIRE_KIND_FULL;}
            }
#endif
            return LET_WIRE_KIND_NODE_COMPACT;
        }
#endif
        return LET_WIRE_KIND_FULL;
    }

    KOKKOS_INLINE_FUNCTION int classify_plain_leaf_fast(const GpuLetSelection &selection) const
    {
        /* Fast O(1) classifier for synthesized non-emitting single-particle leaves
         * (source < 0, aux < 0, nextnode == LET_WIRE_EXIT), matching materialize() +
         * let_wire_classify_leaf_ex() bit-for-bit across all Config.sh flags, float/double
         * MyFloat, and -0.0/underflow corners. Returns -1 to fall back to full materialize(). */
        if(selection.source >= 0 || selection.aux != -1 || selection.nextnode != LET_WIRE_EXIT) {return -1;}
        const int p = ~selection.source;
        if(!is_particle(p)) {return -1;}
        const int type = particles[p].Type;
        if(type < 0 || type >= 6 || type == 5) {return -1;}
#ifdef SINK_CALC_DISTANCES
        if(type == SPECIAL_POINT_TYPE_FOR_NODE_DISTANCES) {return -1;}
#endif
#ifdef RT_USE_GRAVTREE
        if(((1 << type) & (RT_SOURCES)) != 0) {return -1;}
#endif
#ifdef COSMIC_RAY_SUBGRID_LEBRON
        if(type == 4) {return -1;}
#endif
        /* Mirror moment_accum_apply (0 + (MyFloat)(m*x)) / m vs let_leaf_derived_fields
         * ((m*c) / m) unconditionally so -0.0 and float-MyFloat 1-ULP corners stay bit-exact. */
        const double m_d = particles[p].GravitatingMass();
        const MyFloat m = (MyFloat) m_d;
        if(m > (MyFloat) 0) {
            for(int d = 0; d < 3; ++d) {
                const double x_d = (double) particles[p].Pos[d];
                const MyFloat c = (MyFloat) x_d;
                const MyFloat s_acc = ((MyFloat) 0 + (MyFloat)(m_d * x_d)) / m;
                const MyFloat s_ref = (m * c) / m;
                if(!let_bytes_equal(&s_acc, &s_ref, sizeof(MyFloat))) {return -1;}
            }
        }
        return LET_WIRE_KIND_LEAF_PLAIN;
    }

    KOKKOS_INLINE_FUNCTION int classify(const LETNodeWire &wire) const
    {
        Vec3<MyFloat> raw_v = {};
        int has_raw_v = 0;
#ifdef RT_USE_GRAVTREE
        if(wire.remote_id < 0 && wire.leaf_tag == LET_LEAF_TAG_REAL_LEAF) {
            const int p = ~wire.remote_id;
            if(is_particle(p)) {
                raw_v = Vec3<MyFloat>{(MyFloat) particles[p].Vel[0], (MyFloat) particles[p].Vel[1],
                                      (MyFloat) particles[p].Vel[2]};
                has_raw_v = 1;
            }
        }
#endif
        return let_wire_classify_leaf_ex(&wire, ti_build, raw_v, has_raw_v);
    }

    KOKKOS_INLINE_FUNCTION void encode(LETNodeWire &wire, int kind, unsigned char *destination) const
    {
#ifdef RT_USE_GRAVTREE
        if(kind == LET_WIRE_KIND_LEAF_RT) {
            const int p = ~wire.remote_id;
            wire.extnode.vs = Vec3<MyFloat>{(MyFloat) particles[p].Vel[0], (MyFloat) particles[p].Vel[1],
                                            (MyFloat) particles[p].Vel[2]};
        }
#endif
        let_wire_writer writer{destination};
        let_wire_fields(writer, wire, kind);
    }
};

#endif
#endif
