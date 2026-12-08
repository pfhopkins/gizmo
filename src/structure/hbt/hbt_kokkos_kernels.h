#ifndef HBT_KOKKOS_KERNELS_H
#define HBT_KOKKOS_KERNELS_H
/* Kokkos backend of hbt_offload_potential (hbt_kokkos.h) for any execution space: the tree walk and the direct sum over
   the targets and the binding energies of the members as Kokkos::parallel_for / parallel_reduce over
   KOKKOS_INLINE_FUNCTION kernels. Input arrays are host memory: used in place when the execution space can read host
   memory, copied to a View of its memory space otherwise; results come back the same way.
   Include after <Kokkos_Core.hpp> (so KOKKOS_INLINE_FUNCTION is Kokkos's own in the kernel headers). */
#include <Kokkos_Core.hpp>
#include <math.h>
#include "hbt_kokkos.h"

/* read-only host array as seen by the kernels of Exec; ok is set false on allocation/copy failure */
template <typename T, typename Exec>
struct hbt_kk_in
{
    Kokkos::View<T *, typename Exec::memory_space> v;
    const T *p;
    bool ok;
    hbt_kk_in(const T *host, long n, const char *label) : p(host), ok(true)
    {
        if(Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible || n <= 0) {return;}
        try {
            v = Kokkos::View<T *, typename Exec::memory_space>(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), (size_t)n);
            Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> > h(host, (size_t)n);
            Kokkos::deep_copy(v, h);
            p = v.data();
        } catch(...) {
            v = Kokkos::View<T *, typename Exec::memory_space>();
            p = nullptr;
            ok = false;
        }
    }
};

/* host result array the kernels of Exec write; fetch() after the loop; ok is set false on failure */
template <typename T, typename Exec>
struct hbt_kk_out
{
    Kokkos::View<T *, typename Exec::memory_space> v;
    T *p, *host; long n;
    bool ok;
    hbt_kk_out(T *host_, long n_, const char *label) : p(host_), host(host_), n(n_), ok(true)
    {
        if(Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible || n <= 0) {return;}
        try {
            v = Kokkos::View<T *, typename Exec::memory_space>(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), (size_t)n);
            p = v.data();
        } catch(...) {
            v = Kokkos::View<T *, typename Exec::memory_space>();
            p = nullptr;
            ok = false;
        }
    }
    bool fetch()
    {
        if(!ok) {return false;}
        if(p == host || n <= 0) {return true;}
        try {
            Kokkos::View<T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> > h(host, (size_t)n);
            Kokkos::deep_copy(h, v);
            return true;
        } catch(...) {
            ok = false;
            return false;
        }
    }
};

struct hbt_kk_frame {double cm[3], vcm[3];};

template <typename Kernel, typename Exec = Kokkos::DefaultExecutionSpace>
struct hbt_kokkos_backend
{
    Kernel phi;
    typedef Kokkos::RangePolicy<Exec, Kokkos::IndexType<long> > range;

    void tree_sum(const hbt_tree_view &t, long nsrc, const double *xt, const double *ht, const long *self, long ntgt, double theta2, double *res) const
    {
        if(ntgt <= 0) {return;}
        const long nn = t.nnodes;
        hbt_kk_in<double, Exec> com(t.com, 3 * nn, "hbt_com"), cen(t.cen, 3 * nn, "hbt_cen"), mass(t.mass, nn, "hbt_mass"), hmax(t.hmax, nn, "hbt_hmax"), len(t.len, nn, "hbt_len"), rmax(t.rmax, nn, "hbt_rmax");
        hbt_kk_in<long, Exec> skip(t.skip, nn, "hbt_skip"), first(t.first, nn, "hbt_first"), count(t.count, nn, "hbt_count"), id(t.id, nsrc, "hbt_id");
        hbt_kk_in<double, Exec> x(t.x, 3 * nsrc, "hbt_x"), m(t.m, nsrc, "hbt_m"), h(t.h, nsrc, "hbt_h");
        hbt_kk_in<double, Exec> txt(xt, 3 * ntgt, "hbt_xt"), tht(ht, ntgt, "hbt_ht"); hbt_kk_in<long, Exec> tself(self, ntgt, "hbt_self");
        hbt_kk_out<double, Exec> out(res, ntgt, "hbt_res");
        const bool alloc_ok = com.ok && cen.ok && mass.ok && hmax.ok && len.ok && rmax.ok &&
                              skip.ok && first.ok && count.ok && id.ok &&
                              x.ok && m.ok && h.ok && txt.ok && tht.ok && tself.ok && out.ok;
        if(!alloc_ok) {printf("SUBFIND_HBT: Kokkos device allocation failed in tree_sum\n"); for(long i = 0; i < ntgt; i++) {res[i] = NAN;} return;}
        hbt_tree_view d; d.nnodes = nn; d.com = com.p; d.cen = cen.p; d.mass = mass.p; d.hmax = hmax.p; d.len = len.p; d.rmax = rmax.p;
        d.skip = skip.p; d.first = first.p; d.count = count.p; d.npart = 0; d.x = x.p; d.m = m.p; d.h = h.p; d.id = id.p;   /* npart: not read by the walk */
        for(int k = 0; k < 3; k++) {d.ref[k] = t.ref[k];}
        const Kernel k = phi; const double *xp = txt.p, *hp = tht.p; const long *sp = tself.p; double *rp = out.p;
        /* One lane per target: stackless preorder octree walk is serial per target, and only large sets (above direct_below) reach here. */
        try {
            Kokkos::parallel_for("hbt_tree_sum", range(0, ntgt), KOKKOS_LAMBDA(const long i) {rp[i] = hbt_tree_walk(d, xp + 3 * i, hp[i], sp[i], theta2, k);});
            Exec().fence();
        } catch(...) {
            for(long i = 0; i < ntgt; i++) {res[i] = NAN;}
            return;
        }
        if(!out.fetch()) {for(long i = 0; i < ntgt; i++) {res[i] = NAN;}}
    }

    void direct_sum(const double *sx, const double *sm, const double *sh, const long *sid, long nsrc, const double *xt, const double *ht, const long *self, long ntgt, double box, double *res) const
    {
        if(ntgt <= 0) {return;}
        hbt_kk_in<double, Exec> x(sx, 3 * nsrc, "hbt_sx"), m(sm, nsrc, "hbt_sm"), h(sh, nsrc, "hbt_sh"); hbt_kk_in<long, Exec> id(sid, nsrc, "hbt_sid");
        hbt_kk_in<double, Exec> txt(xt, 3 * ntgt, "hbt_xt"), tht(ht, ntgt, "hbt_ht"); hbt_kk_in<long, Exec> tself(self, ntgt, "hbt_self");
        hbt_kk_out<double, Exec> out(res, ntgt, "hbt_res");
        const bool alloc_ok = x.ok && m.ok && h.ok && id.ok && txt.ok && tht.ok && tself.ok && out.ok;
        if(!alloc_ok) {printf("SUBFIND_HBT: Kokkos device allocation failed in direct_sum\n"); for(long i = 0; i < ntgt; i++) {res[i] = NAN;} return;}
        const Kernel k = phi; const double *xs = x.p, *ms = m.p, *hs_p = h.p, *xp = txt.p, *hp = tht.p; const long *is = id.p, *sp = tself.p; double *rp = out.p;
        /* Host execution spaces keep sequential source-order summation to preserve bitwise CPU rank-count invariance;
           device execution spaces use two-level TeamPolicy (one team per target, TeamThreadRange over sources). */
        try {
            if constexpr (Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible) {
                Kokkos::parallel_for("hbt_direct_sum", range(0, ntgt), KOKKOS_LAMBDA(const long i) {
                    rp[i] = hbt_potential_row_compact(xp + 3 * i, hp[i], sp[i], xs, ms, hs_p, is, nsrc, box, k);
                });
            } else {
                using team_policy = Kokkos::TeamPolicy<Exec>;
                using team_member = typename team_policy::member_type;
                Kokkos::parallel_for("hbt_direct_sum", team_policy((int)ntgt, Kokkos::AUTO), KOKKOS_LAMBDA(const team_member &team)
                {
                    const long i = (long)team.league_rank();
                    const double x0 = xp[3 * i], y0 = xp[3 * i + 1], z0 = xp[3 * i + 2], ht_i = hp[i];
                    const long self_i = sp[i];
                    double sum = 0.0;
                    Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, nsrc), [=](const long j, double &lsum)
                    {
                        if(is[j] == self_i) {return;}
                        const double dx = hbt_nearest(x0 - xs[3 * j], box), dy = hbt_nearest(y0 - xs[3 * j + 1], box), dz = hbt_nearest(z0 - xs[3 * j + 2], box);
                        const double hs = hs_p[j];
                        lsum += ms[j] * k(sqrt(dx * dx + dy * dy + dz * dz), (ht_i > hs) ? ht_i : hs);
                    }, sum);
                    Kokkos::single(Kokkos::PerTeam(team), [=]() {rp[i] = sum;});
                });
            }
            Exec().fence();
        } catch(...) {
            for(long i = 0; i < ntgt; i++) {res[i] = NAN;}
            return;
        }
        if(!out.fetch()) {for(long i = 0; i < ntgt; i++) {res[i] = NAN;}}
    }

    long energies(const double *pos, const double *vel, const double *utherm, const double *pot, long n, const double *cm, const double *vcm, const hbt_unbind_params &par, double *energy) const
    {
        if(n <= 0) {return 0;}
        hbt_kk_in<double, Exec> x(pos, 3 * n, "hbt_epos"), v(vel, 3 * n, "hbt_evel"), u(utherm, n, "hbt_eu"), w(pot, n, "hbt_epot");
        hbt_kk_out<double, Exec> out(energy, n, "hbt_energy");
        if(!(x.ok && v.ok && u.ok && w.ok && out.ok)) {printf("SUBFIND_HBT: Kokkos device allocation failed in energies\n"); return n;}
        hbt_particles qq; qq.pos = x.p; qq.vel = v.p; qq.mass = 0; qq.h = 0; qq.utherm = u.p;
        hbt_kk_frame fr; for(int j = 0; j < 3; j++) {fr.cm[j] = cm[j]; fr.vcm[j] = vcm[j];}
        const hbt_unbind_params pp = par; const double *wp = w.p; double *ep = out.p;
        long nbad = 0;
        try {
            Kokkos::parallel_reduce("hbt_energies", range(0, n), KOKKOS_LAMBDA(const long i, long &bad)
            {
                const double e = hbt_binding_energy(i, qq, wp[i], fr.cm, fr.vcm, pp);
                ep[i] = e; if(!Kokkos::isfinite(e)) {bad++;}
            }, nbad);
            Exec().fence();
        } catch(...) {
            return n;
        }
        if(!out.fetch()) {return n;}
        return nbad;
    }
};

#endif
