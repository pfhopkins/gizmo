#ifndef SUBCLUSTER_CORE_H
#define SUBCLUSTER_CORE_H
/* SUBCLUSTER: star clusters inside one host (a galaxy found by SUBFIND, or a FOF group's unbound stars).
   Kernels: stars-only friends-of-friends, bound multiples (binaries, then hierarchies) replaced by their centres of
   mass, Jacobi radius. Plain functions over flat arrays (hbt_particles of structure/hbt/hbt_unbind_core.h), no GIZMO
   globals, no MPI. The neighbour grid, union-find and sorts run on the host for now; the pair kernels
   (subcluster_pair_orbit, subcluster_jacobi_radius) are device-callable.
   Units: coordinates and kernel radii comoving, lengths in subcluster_params physical; energies physical
   (hbt_unbind_params carries G and the cosmological factors). */
#include <math.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include "../hbt/hbt_unbind_core.h"

typedef struct
{
    double link_length;        /* physical linking length of the stars-only FOF */
    long min_stars;            /* smallest cluster, in FOF members and in bound stars */
    int find_multiples;        /* 1: bound multiples are found first and unbound as their centres of mass */
    double multiple_isolation; /* a bound mutually-nearest pair is a multiple if the next node is farther than this times max(separation, semi-major axis) */
    int gas_in_binding_energy; /* 1: gas near the candidate's stars adds to the potential (never a member) */
    double gas_attach_length;  /* physical: gas within this distance of a candidate star counts */
    double star_softening;     /* physical Plummer-equivalent star softening, used if star_softening_override */
    int star_softening_override; /* 0: every star's kernel radius is taken as given (the run's own; 0 = unsoftened); 1: all stars get kernel_radius_per_softening * star_softening */
    double kernel_radius_per_softening; /* kernel radius of compact support per Plummer-equivalent softening (2.8 for the cubic spline) */
    double jacobi_factor;      /* r_J = R (M_cl / (jacobi_factor * M_host(<R)))^(1/3); 3 for a point-mass host */
    long unbind_min_removed;   /* per-pass minimum of the unbinding (hbt_unbind_params.min_removed_per_pass) */
    long min_host_stars;       /* a host with fewer stars is not searched */
    double min_host_stellar_mass; /* a host with less stellar mass is not searched (0: off) */
    int chains_unsoftened;     /* reported: 1 if stars of one KETJU chain interact unsoftened (set by the caller with hbt_particles.chain) */
    int search_per_host;       /* 0: one star search over each FOF group, host = subhalo with most member mass; 1: each subhalo and each group's unbound stars by themselves */
    int track_previous;        /* 1: previous clusters without descendant are tried again from their own surviving stars (subcluster_track.h) */
} subcluster_params;
/* Stated, not parameters: min_stars is both the FOF and the bound-star threshold; the half-mass radius holds half the
   stellar mass about the node at the potential minimum; a multiple's kernel radius is the larger of its members';
   the isolation size is max(separation, semi-major axis); the semi-major axis and eccentricity are Kepler values
   from the two-body energy and are not orbital elements for pairs inside the kernel radius; a candidate with two
   coincident unsoftened stars, or one that reaches the iteration limit, is counted as invalid and skipped. */

/* provisional defaults (study 11, Uli 2026-11-23); pc = one parsec in the caller's physical length unit */
static inline subcluster_params subcluster_params_default(double pc)
{
    subcluster_params p;
    p.link_length = 1.0 * pc; p.min_stars = 10; p.find_multiples = 1; p.multiple_isolation = 3.0;
    p.gas_in_binding_energy = 1; p.gas_attach_length = 1.0 * pc; p.star_softening = 0.1 * pc; p.star_softening_override = 0; p.kernel_radius_per_softening = 2.8; p.jacobi_factor = 3.0; p.unbind_min_removed = 1;
    p.min_host_stars = p.min_stars; p.min_host_stellar_mass = 0.; p.track_previous = 1; p.search_per_host = 0; p.chains_unsoftened = 0;   /* Q8 (Uli 2026-11-23): host threshold = cluster minimum, mass threshold off */
    return p;
}

/* r_J = R (M_cl / (factor M_enc))^(1/3), M_enc = host mass inside the cluster's distance R (factor 3: point-mass host);
   0 = undefined (no host mass inside R, e.g. the cluster at the host centre) */
KOKKOS_INLINE_FUNCTION double subcluster_jacobi_radius(double mcl, double R, double menc, double factor)
{
    return (menc > 0 && mcl > 0 && factor > 0) ? R * cbrt(mcl / (factor * menc)) : 0.;
}

/* Two-body orbit of nodes 1 and 2 (comoving separation dx, code velocity difference dv, kernel radius hh):
   E = kinetic energy in the pair frame (with Hubble flow) + G m1 m2 phi(r, hh) / a, physical;
   sma = -G m1 m2 / 2E (physical, 0 if unbound), ecc from the angular momentum. Returns 0 if E is not finite. */
template <typename Kernel>
KOKKOS_INLINE_FUNCTION int subcluster_pair_orbit(const double *dx, const double *dv, double m1, double m2, double hh, const hbt_unbind_params &par, const Kernel &phi,
                                                 double *E, double *sma, double *ecc)
{
    const double r = sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]), gmm = par.G * m1 * m2, mu = m1 * m2 / (m1 + m2);
    double x[3], v[3], v2 = 0;
    for(int k = 0; k < 3; k++) {x[k] = par.fac_comov_to_phys * dx[k]; v[k] = par.fac_vel_to_phys * dv[k] + par.fac_hubbleflow * x[k]; v2 += v[k] * v[k];}
    *E = 0.5 * mu * v2 + gmm * phi(r, hh) / par.fac_comov_to_phys;
    *sma = 0; *ecc = 0;
    if(!isfinite(*E)) {return 0;}
    if(*E < 0)
    {
        const double lx = x[1] * v[2] - x[2] * v[1], ly = x[2] * v[0] - x[0] * v[2], lz = x[0] * v[1] - x[1] * v[0];
        const double e2 = 1. + 2. * (*E) * mu * (lx * lx + ly * ly + lz * lz) / (gmm * gmm);
        *sma = -gmm / (2. * (*E)); *ecc = (e2 > 0) ? sqrt(e2) : 0.;
    }
    return 1;
}

/* Friends-of-friends over the particles idx[0..n) with comoving linking length ll (pairs with r < ll are linked).
   group[i] = group number of idx[i]; groups are numbered by decreasing size, ties by the smallest particle index;
   sizes[g] = members of group g. Returns the number of groups, -1 if the set spans half a period or more on an axis
   (not handled), -2 if the cell grid would overflow. */
static inline long subcluster_fof(const double *pos, const long *idx, long n, double box, double ll, std::vector<long> &group, std::vector<long> &sizes)
{
    group.assign(n, -1); sizes.clear();
    if(n <= 0) {return 0;}
    if(!(ll > 0)) {for(long i = 0; i < n; i++) {group[i] = i;} sizes.assign(n, 1); return n;}
    std::vector<double> x(3 * n); double lo[3], hi[3];
    for(long i = 0; i < n; i++) {for(int k = 0; k < 3; k++) {x[3 * i + k] = hbt_nearest(pos[3 * idx[i] + k] - pos[3 * idx[0] + k], box);}}
    for(int k = 0; k < 3; k++) {lo[k] = hi[k] = 0;}
    for(long i = 0; i < n; i++) {for(int k = 0; k < 3; k++) {if(x[3 * i + k] < lo[k]) {lo[k] = x[3 * i + k];} if(x[3 * i + k] > hi[k]) {hi[k] = x[3 * i + k];}}}
    double ncell[3], tot = 1;
    for(int k = 0; k < 3; k++) {if(box > 0 && hi[k] - lo[k] >= 0.5 * box) {return -1;} ncell[k] = floor((hi[k] - lo[k]) / ll) + 1; tot *= ncell[k];}
    if(!(tot <= 4e18)) {return -2;}
    const int64_t nx = (int64_t)ncell[0], ny = (int64_t)ncell[1], nz = (int64_t)ncell[2];
    std::vector<int64_t> cell(3 * n), key(n), skey(n); std::vector<long> ord(n), parent(n);
    for(long i = 0; i < n; i++)
    {
        for(int k = 0; k < 3; k++) {cell[3 * i + k] = (int64_t)floor((x[3 * i + k] - lo[k]) / ll);}
        key[i] = cell[3 * i] + nx * (cell[3 * i + 1] + ny * cell[3 * i + 2]); ord[i] = i; parent[i] = i;
    }
    std::sort(ord.begin(), ord.end(), [&key](long a, long b) {return (key[a] != key[b]) ? (key[a] < key[b]) : (a < b);});
    for(long j = 0; j < n; j++) {skey[j] = key[ord[j]];}
    auto find = [&parent](long a) {while(parent[a] != a) {parent[a] = parent[parent[a]]; a = parent[a];} return a;};
    const double ll2 = ll * ll;
    for(long j = 0; j < n; j++)
    {
        const long i = ord[j];
        /* own cell (later entries) and the 13 cells of the forward half-space */
        for(int dz = 0; dz <= 1; dz++) {for(int dy = (dz ? -1 : 0); dy <= 1; dy++) {for(int dx = ((dz || dy) ? -1 : 0); dx <= 1; dx++)
        {
            const int64_t cx = cell[3 * i] + dx, cy = cell[3 * i + 1] + dy, cz = cell[3 * i + 2] + dz;
            if(cx < 0 || cx >= nx || cy < 0 || cy >= ny || cz >= nz) {continue;}
            const int64_t nk = cx + nx * (cy + ny * cz);
            long s = (dx == 0 && dy == 0 && dz == 0) ? j + 1 : (long)(std::lower_bound(skey.begin(), skey.end(), nk) - skey.begin());
            for(; s < n && skey[s] == nk; s++)
            {
                const long o = ord[s];
                const double ex = x[3 * i] - x[3 * o], ey = x[3 * i + 1] - x[3 * o + 1], ez = x[3 * i + 2] - x[3 * o + 2];
                if(ex * ex + ey * ey + ez * ez < ll2) {const long ra = find(i), rb = find(o); if(ra != rb) {if(ra < rb) {parent[rb] = ra;} else {parent[ra] = rb;}}}
            }
        }}}
    }
    /* number the groups by size, equal sizes by their smallest particle index (independent of the list order) */
    std::vector<long> count(n, 0), minp(n, -1), roots;
    for(long i = 0; i < n; i++) {const long r = find(i); count[r]++; if(minp[r] < 0 || idx[i] < minp[r]) {minp[r] = idx[i];}}
    for(long i = 0; i < n; i++) {if(count[i] > 0) {roots.push_back(i);}}
    std::sort(roots.begin(), roots.end(), [&count, &minp](long a, long b) {return (count[a] != count[b]) ? (count[a] > count[b]) : (minp[a] < minp[b]);});
    std::vector<long> number(n, -1);
    for(size_t g = 0; g < roots.size(); g++) {number[roots[g]] = (long)g; sizes.push_back(count[roots[g]]);}
    for(long i = 0; i < n; i++) {group[i] = number[find(i)];}
    return (long)roots.size();
}

/* nodes of a candidate: the stars (0..n-1, list positions) and the multiples built from them (n + row) */
struct subcluster_nodes
{
    std::vector<double> pos, vel, mass, h; /* per node; positions comoving, unwrapped about the first star */
    std::vector<long long> chain;          /* per node: chain number (hbt_particles); a multiple has its members' common chain, else 0 */
    std::vector<long> parent;              /* per node: the multiple it belongs to, -1 for a top node */
    std::vector<long> a, b;                /* per multiple (row): its two member nodes */
    std::vector<double> sma, ecc, ebind;   /* per multiple: semi-major axis (physical), eccentricity, two-body energy (physical, negative) */
    long nstar;
    long top(long node) const {while(parent[node] >= 0) {node = parent[node];} return node;}
};

/* Fills the nodes of the stars idx[0..n) and, if isolation > 0, merges bound isolated mutually-nearest pairs into
   multiples until none is left (see subcluster_params.multiple_isolation). hstar >= 0 replaces the stars' kernel radii.
   Two remaining nodes merge if bound (nothing else to be isolated from). Returns the number of multiples. */
template <typename Kernel>
static inline long subcluster_find_multiples(const hbt_particles &q, const long *idx, long n, const hbt_unbind_params &par, double isolation, double hstar, const Kernel &phi,
                                             subcluster_nodes &nd)
{
    nd.pos.resize(3 * n); nd.vel.resize(3 * n); nd.mass.resize(n); nd.h.resize(n); nd.chain.assign(n, 0); nd.parent.assign(n, -1); nd.nstar = n;
    nd.a.clear(); nd.b.clear(); nd.sma.clear(); nd.ecc.clear(); nd.ebind.clear();
    for(long i = 0; i < n; i++)
    {
        for(int k = 0; k < 3; k++) {nd.pos[3 * i + k] = hbt_nearest(q.pos[3 * idx[i] + k] - q.pos[3 * idx[0] + k], par.box); nd.vel[3 * i + k] = q.vel[3 * idx[i] + k];}
        nd.mass[i] = q.mass[idx[i]]; nd.h[i] = (hstar >= 0) ? hstar : q.h[idx[i]]; if(q.chain) {nd.chain[i] = q.chain[idx[i]];}
    }
    if(!(isolation > 0) || n < 2) {return 0;}
    std::vector<long> active(n), nearest; std::vector<double> d1, d2;
    for(long i = 0; i < n; i++) {active[i] = i;}
    for(;;)
    {
        const long m = (long)active.size();
        if(m < 2) {break;}
        nearest.assign(m, -1); d1.assign(m, 1e300); d2.assign(m, 1e300);
        for(long u = 0; u < m; u++)   /* parallel_for over u */
        {
            const long i = active[u];
            for(long w = 0; w < m; w++)
            {
                if(w == u) {continue;}
                const long j = active[w];
                const double ex = nd.pos[3 * i] - nd.pos[3 * j], ey = nd.pos[3 * i + 1] - nd.pos[3 * j + 1], ez = nd.pos[3 * i + 2] - nd.pos[3 * j + 2], r2 = ex * ex + ey * ey + ez * ez;
                if(r2 < d1[u]) {d2[u] = d1[u]; d1[u] = r2; nearest[u] = w;} else if(r2 < d2[u]) {d2[u] = r2;}
            }
        }
        std::vector<long> next; std::vector<char> gone(m, 0); long nmerged = 0;
        for(long u = 0; u < m; u++)
        {
            const long w = nearest[u];
            if(w <= u || nearest[w] != u) {continue;}   /* each mutually nearest pair once */
            const long i = active[u], j = active[w];
            double dx[3], dv[3], E, sma, ecc;
            for(int k = 0; k < 3; k++) {dx[k] = nd.pos[3 * i + k] - nd.pos[3 * j + k]; dv[k] = nd.vel[3 * i + k] - nd.vel[3 * j + k];}
            const double hmax = (nd.h[i] > nd.h[j]) ? nd.h[i] : nd.h[j], hh = hbt_pair_radius(nd.h[i], nd.h[j], nd.chain[i], nd.chain[j]);   /* the pair's own orbit: unsoftened within a chain */
            if(!subcluster_pair_orbit(dx, dv, nd.mass[i], nd.mass[j], hh, par, phi, &E, &sma, &ecc) || !(E < 0)) {continue;}
            const double r = sqrt(d1[u]), size = (sma / par.fac_comov_to_phys > r) ? sma / par.fac_comov_to_phys : r;   /* comoving */
            const double third = sqrt((d2[u] < d2[w]) ? d2[u] : d2[w]);
            if(!(third > isolation * size)) {continue;}
            const long node = (long)nd.mass.size(); const double mt = nd.mass[i] + nd.mass[j];
            for(int k = 0; k < 3; k++)
            {
                nd.pos.push_back((nd.mass[i] * nd.pos[3 * i + k] + nd.mass[j] * nd.pos[3 * j + k]) / mt);
                nd.vel.push_back((nd.mass[i] * nd.vel[3 * i + k] + nd.mass[j] * nd.vel[3 * j + k]) / mt);
            }
            nd.mass.push_back(mt); nd.h.push_back(hmax); nd.chain.push_back(nd.chain[i] == nd.chain[j] ? nd.chain[i] : 0); nd.parent.push_back(-1); nd.parent[i] = node; nd.parent[j] = node;
            nd.a.push_back(i); nd.b.push_back(j); nd.sma.push_back(sma); nd.ecc.push_back(ecc); nd.ebind.push_back(E);
            gone[u] = gone[w] = 1; next.push_back(node); nmerged++;
        }
        if(nmerged == 0) {break;}
        for(long u = 0; u < m; u++) {if(!gone[u]) {next.push_back(active[u]);}}
        std::sort(next.begin(), next.end());
        active.swap(next);
    }
    return (long)nd.a.size();
}

#endif
