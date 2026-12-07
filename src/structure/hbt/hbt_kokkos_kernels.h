#ifndef HBT_KOKKOS_KERNELS_H
#define HBT_KOKKOS_KERNELS_H
/* Kokkos backend of hbt_offload_potential (hbt_kokkos.h) for any execution space: the tree walk and the direct sum over
   the targets and the binding energies of the members as Kokkos::parallel_for / parallel_reduce over
   KOKKOS_INLINE_FUNCTION kernels. Input arrays are host memory: used in place when the execution space can read host
   memory, copied to a View of its memory space otherwise; results come back the same way.
   Include after <Kokkos_Core.hpp> (so KOKKOS_INLINE_FUNCTION is Kokkos's own in the kernel headers). */
#include <Kokkos_Core.hpp>
#include "hbt_kokkos.h"

/* read-only host array as seen by the kernels of Exec */
template <typename T, typename Exec>
struct hbt_kk_in
{
    Kokkos::View<T *, typename Exec::memory_space> v;
    const T *p;
    hbt_kk_in(const T *host, long n, const char *label) : p(host)
    {
        if(Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible || n <= 0) {return;}
        v = Kokkos::View<T *, typename Exec::memory_space>(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), (size_t)n);
        Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> > h(host, (size_t)n);
        Kokkos::deep_copy(v, h);
        p = v.data();
    }
};

/* host result array the kernels of Exec write; fetch() after the loop */
template <typename T, typename Exec>
struct hbt_kk_out
{
    Kokkos::View<T *, typename Exec::memory_space> v;
    T *p, *host; long n;
    hbt_kk_out(T *host_, long n_, const char *label) : p(host_), host(host_), n(n_)
    {
        if(Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible || n <= 0) {return;}
        v = Kokkos::View<T *, typename Exec::memory_space>(Kokkos::view_alloc(std::string(label), Kokkos::WithoutInitializing), (size_t)n);
        p = v.data();
    }
    void fetch()
    {
        if(p == host || n <= 0) {return;}
        Kokkos::View<T *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> > h(host, (size_t)n);
        Kokkos::deep_copy(h, v);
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
        hbt_tree_view d; d.nnodes = nn; d.com = com.p; d.cen = cen.p; d.mass = mass.p; d.hmax = hmax.p; d.len = len.p; d.rmax = rmax.p;
        d.skip = skip.p; d.first = first.p; d.count = count.p; d.npart = 0; d.x = x.p; d.m = m.p; d.h = h.p; d.id = id.p;   /* npart: not read by the walk */
        for(int k = 0; k < 3; k++) {d.ref[k] = t.ref[k];}
        const Kernel k = phi; const double *xp = txt.p, *hp = tht.p; const long *sp = tself.p; double *rp = out.p;
        Kokkos::parallel_for("hbt_tree_sum", range(0, ntgt), KOKKOS_LAMBDA(const long i) {rp[i] = hbt_tree_walk(d, xp + 3 * i, hp[i], sp[i], theta2, k);});
        Exec().fence();
        out.fetch();
    }

    void direct_sum(const double *sx, const double *sm, const double *sh, const long *sid, long nsrc, const double *xt, const double *ht, const long *self, long ntgt, double box, double *res) const
    {
        if(ntgt <= 0) {return;}
        hbt_kk_in<double, Exec> x(sx, 3 * nsrc, "hbt_sx"), m(sm, nsrc, "hbt_sm"), h(sh, nsrc, "hbt_sh"); hbt_kk_in<long, Exec> id(sid, nsrc, "hbt_sid");
        hbt_kk_in<double, Exec> txt(xt, 3 * ntgt, "hbt_xt"), tht(ht, ntgt, "hbt_ht"); hbt_kk_in<long, Exec> tself(self, ntgt, "hbt_self");
        hbt_kk_out<double, Exec> out(res, ntgt, "hbt_res");
        const Kernel k = phi; const double *xs = x.p, *ms = m.p, *hs = h.p, *xp = txt.p, *hp = tht.p; const long *is = id.p, *sp = tself.p; double *rp = out.p;
        Kokkos::parallel_for("hbt_direct_sum", range(0, ntgt), KOKKOS_LAMBDA(const long i) {rp[i] = hbt_potential_row_compact(xp + 3 * i, hp[i], sp[i], xs, ms, hs, is, nsrc, box, k);});
        Exec().fence();
        out.fetch();
    }

    long energies(const double *pos, const double *vel, const double *utherm, const double *pot, long n, const double *cm, const double *vcm, const hbt_unbind_params &par, double *energy) const
    {
        if(n <= 0) {return 0;}
        hbt_kk_in<double, Exec> x(pos, 3 * n, "hbt_epos"), v(vel, 3 * n, "hbt_evel"), u(utherm, n, "hbt_eu"), w(pot, n, "hbt_epot");
        hbt_kk_out<double, Exec> out(energy, n, "hbt_energy");
        hbt_particles qq; qq.pos = x.p; qq.vel = v.p; qq.mass = 0; qq.h = 0; qq.utherm = u.p;
        hbt_kk_frame fr; for(int j = 0; j < 3; j++) {fr.cm[j] = cm[j]; fr.vcm[j] = vcm[j];}
        const hbt_unbind_params pp = par; const double *wp = w.p; double *ep = out.p;
        long nbad = 0;
        Kokkos::parallel_reduce("hbt_energies", range(0, n), KOKKOS_LAMBDA(const long i, long &bad)
        {
            const double e = hbt_binding_energy(i, qq, wp[i], fr.cm, fr.vcm, pp);
            ep[i] = e; if(!Kokkos::isfinite(e)) {bad++;}
        }, nbad);
        Exec().fence();
        out.fetch();
        return nbad;
    }
};

#endif
