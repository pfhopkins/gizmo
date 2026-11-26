#ifndef SUBCLOUD_CORE_H
#define SUBCLOUD_CORE_H
/* SUBCLOUD: molecular clouds = linked sets of selected gas cells. Kernels: selection, friends-of-friends with a
   per-cell linking radius (k-d tree + union-find; the fixed-length mode calls subcluster_fof), properties of one cloud.
   Plain functions over flat arrays, no GIZMO globals, no MPI. Boundness is recorded, no cell is removed.
   Units: coordinates and kernel radii comoving, lengths in subcloud_params physical, energies physical
   (hbt_unbind_params carries G and the cosmological factors). */
#include <math.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include "../hbt/hbt_unbind_core.h"
#include "../hbt/hbt_tree_potential.h"
#include "../subcluster/subcluster_core.h"

typedef struct
{
    double min_nh;               /* selection: n_H [cm^-3] at least this (0: no cut) */
    double min_fh2;              /* selection: mass fraction of H in H2 at least this (0: no cut) */
    double max_temp;             /* selection: temperature [K] at most this (0: no cut) */
    int link_mode;               /* 1: pair length = min(link_factor x larger hydro kernel radius, link_max); 0: fixed link_length */
    double link_factor, link_max, link_length; /* lengths physical */
    long min_cells;              /* smallest cloud in cells */
    double min_mass;             /* smallest cloud in mass (code units) */
    int whole_group;             /* 0: every subhalo's gas and every group's unbound gas searched separately; 1: all gas of a FOF group at once */
    double min_shared_fraction;  /* a link between outputs needs this fraction of the smaller cloud's mass shared */
    int lineage;                 /* 1: a key absent from the previous catalogue is looked up through its ancestors */
    double cluster_min_fraction; /* a star cluster is inside a cloud that holds at least this fraction of its stars */
} subcloud_params;

/* agreed defaults (study section 14, C1-C6); pc, msun = one parsec, one solar mass in the caller's physical units */
static inline subcloud_params subcloud_params_default(double pc, double msun)
{
    subcloud_params p;
    p.min_nh = 100.; p.min_fh2 = 0.5; p.max_temp = 0.; p.link_mode = 1; p.link_factor = 1.0; p.link_max = 10. * pc; p.link_length = 1. * pc;
    p.min_cells = 32; p.min_mass = 100. * msun; p.whole_group = 0; p.min_shared_fraction = 0.1; p.lineage = 1; p.cluster_min_fraction = 0.5;
    return p;
}

KOKKOS_INLINE_FUNCTION int subcloud_selected(const subcloud_params &p, double nh, double fh2, double temp)
{
    return (!(p.min_nh > 0) || nh >= p.min_nh) && (!(p.min_fh2 > 0) || fh2 >= p.min_fh2) && (!(p.max_temp > 0) || temp <= p.max_temp);
}

/* comoving linking radius of one cell with comoving hydro kernel radius hsml; a pair links below the larger of its two radii */
KOKKOS_INLINE_FUNCTION double subcloud_link_radius(const subcloud_params &p, double hsml, double a)
{
    if(p.link_mode == 0) {return p.link_length / a;}
    const double l = p.link_factor * hsml, cap = p.link_max / a;
    return (l < cap) ? l : cap;
}

/* k-d tree over n points x[3 i + k] (not periodic): all points within a radius, nearest point. Median splits with
   index tie-break, so the tree and every answer are fixed by the point order. */
struct subcloud_kdtree
{
    struct node {long start, end, left, right; double lo[3], hi[3];};
    const double *x = 0; long n = 0; int leaf = 8;
    std::vector<long> perm; std::vector<node> nodes;
    long build_node(long s, long e)
    {
        const long id = (long)nodes.size(); nodes.push_back(node());
        node nd; nd.start = s; nd.end = e; nd.left = nd.right = -1;
        for(int k = 0; k < 3; k++) {nd.lo[k] = 1e300; nd.hi[k] = -1e300;}
        for(long j = s; j < e; j++) {for(int k = 0; k < 3; k++) {const double v = x[3 * perm[j] + k]; if(v < nd.lo[k]) {nd.lo[k] = v;} if(v > nd.hi[k]) {nd.hi[k] = v;}}}
        if(e - s > leaf)
        {
            int ax = 0; for(int k = 1; k < 3; k++) {if(nd.hi[k] - nd.lo[k] > nd.hi[ax] - nd.lo[ax]) {ax = k;}}
            const long mid = s + (e - s) / 2; const double *xx = x;
            std::nth_element(perm.begin() + s, perm.begin() + mid, perm.begin() + e, [xx, ax](long a, long b) {const double va = xx[3 * a + ax], vb = xx[3 * b + ax]; return (va != vb) ? (va < vb) : (a < b);});
            nd.left = build_node(s, mid); nd.right = build_node(mid, e);
        }
        nodes[id] = nd;
        return id;
    }
    void build(const double *xx, long nn, int leaf_size = 8)
    {
        x = xx; n = nn; leaf = (leaf_size > 0) ? leaf_size : 1; perm.resize(n > 0 ? n : 0); nodes.clear();
        for(long i = 0; i < n; i++) {perm[i] = i;}
        if(n > 0) {nodes.reserve(2 * (size_t)n / leaf + 16); build_node(0, n);}
    }
    static double box_dist2(const node &nd, const double *c)
    {
        double d2 = 0;
        for(int k = 0; k < 3; k++) {const double d = (c[k] < nd.lo[k]) ? nd.lo[k] - c[k] : ((c[k] > nd.hi[k]) ? c[k] - nd.hi[k] : 0.); d2 += d * d;}
        return d2;
    }
    /* f(j, r2) for every point j with r2 = |x_j - c|^2 < r^2 */
    template <typename F> void ball(const double *c, double r, F f) const
    {
        if(n <= 0) {return;}
        const double r2max = r * r; long stack[128]; int ns = 0; stack[ns++] = 0;
        while(ns > 0)
        {
            const node &nd = nodes[stack[--ns]];
            if(!(box_dist2(nd, c) < r2max)) {continue;}
            if(nd.left < 0)
            {
                for(long j = nd.start; j < nd.end; j++)
                {
                    const long p = perm[j]; const double ex = x[3 * p] - c[0], ey = x[3 * p + 1] - c[1], ez = x[3 * p + 2] - c[2], r2 = ex * ex + ey * ey + ez * ez;
                    if(r2 < r2max) {f(p, r2);}
                }
            }
            else {stack[ns++] = nd.left; stack[ns++] = nd.right;}
        }
    }
    /* nearest point to c (equal distances: the lowest index); -1 if the tree is empty */
    long nearest(const double *c, double *r2out) const
    {
        long best = -1; double b2 = 1e300;
        if(n <= 0) {*r2out = b2; return -1;}
        long stack[128]; int ns = 0; stack[ns++] = 0;
        while(ns > 0)
        {
            const node &nd = nodes[stack[--ns]];
            if(box_dist2(nd, c) > b2) {continue;}
            if(nd.left < 0)
            {
                for(long j = nd.start; j < nd.end; j++)
                {
                    const long p = perm[j]; const double ex = x[3 * p] - c[0], ey = x[3 * p + 1] - c[1], ez = x[3 * p + 2] - c[2], r2 = ex * ex + ey * ey + ez * ez;
                    if(r2 < b2 || (r2 == b2 && p < best)) {b2 = r2; best = p;}
                }
            }
            else
            {   /* the nearer child is popped first */
                const double dl = box_dist2(nodes[nd.left], c), dr = box_dist2(nodes[nd.right], c);
                if(dl <= dr) {stack[ns++] = nd.right; stack[ns++] = nd.left;} else {stack[ns++] = nd.left; stack[ns++] = nd.right;}
            }
        }
        *r2out = b2;
        return best;
    }
};

/* coordinates of idx[0..n) unwrapped about idx[0] into x (3 n values); returns 0, or -1 if they span half a period or more on an axis */
static inline int subcloud_unwrap(const double *pos, const long *idx, long n, double box, std::vector<double> &x)
{
    x.resize(3 * (size_t)(n > 0 ? n : 0));
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    for(long i = 0; i < n; i++) {for(int k = 0; k < 3; k++) {const double v = hbt_nearest(pos[3 * idx[i] + k] - pos[3 * idx[0] + k], box); x[3 * i + k] = v; if(v < lo[k]) {lo[k] = v;} if(v > hi[k]) {hi[k] = v;}}}
    for(int k = 0; k < 3; k++) {if(box > 0 && hi[k] - lo[k] >= 0.5 * box) {return -1;}}
    return 0;
}

/* Friends-of-friends over the particles idx[0..n): i and j are linked if r_ij < max(len[idx[i]], len[idx[j]]) (comoving).
   group[i] = group number of idx[i]; groups are numbered by decreasing size, ties by the smallest particle index;
   sizes[g] = members of group g. Returns the number of groups, -1 if the set spans half a period or more. */
static inline long subcloud_fof(const double *pos, const double *len, const long *idx, long n, double box, std::vector<long> &group, std::vector<long> &sizes)
{
    group.assign(n > 0 ? n : 0, -1); sizes.clear();
    if(n <= 0) {return 0;}
    std::vector<double> x;
    if(subcloud_unwrap(pos, idx, n, box, x) != 0) {return -1;}
    subcloud_kdtree tree; tree.build(x.data(), n);
    std::vector<long> parent(n);
    for(long i = 0; i < n; i++) {parent[i] = i;}
    auto find = [&parent](long a) {while(parent[a] != a) {parent[a] = parent[parent[a]]; a = parent[a];} return a;};
    for(long i = 0; i < n; i++)
    {   /* every pair is found from its member with the larger radius */
        const double l = len[idx[i]];
        if(!(l > 0)) {continue;}
        tree.ball(x.data() + 3 * i, l, [&](long j, double) {if(j != i) {const long ra = find(i), rb = find(j); if(ra != rb) {if(ra < rb) {parent[rb] = ra;} else {parent[ra] = rb;}}}});
    }
    std::vector<long> count(n, 0), minp(n, -1), roots;
    for(long i = 0; i < n; i++) {const long r = find(i); count[r]++; if(minp[r] < 0 || idx[i] < minp[r]) {minp[r] = idx[i];}}
    for(long i = 0; i < n; i++) {if(count[i] > 0) {roots.push_back(i);}}
    std::sort(roots.begin(), roots.end(), [&count, &minp](long a, long b) {return (count[a] != count[b]) ? (count[a] > count[b]) : (minp[a] < minp[b]);});
    std::vector<long> number(n, -1);
    for(size_t g = 0; g < roots.size(); g++) {number[roots[g]] = (long)g; sizes.push_back(count[roots[g]]);}
    for(long i = 0; i < n; i++) {group[i] = number[find(i)];}
    return (long)roots.size();
}

/* gas cells as flat arrays (index = particle): the hbt_particles fields (h = gravitational kernel radius, utherm) plus
   hydro kernel radius (comoving), n_H [cm^-3], H2 mass fraction of H, temperature [K], metal mass fraction */
typedef struct {hbt_particles q; const double *hsml, *nh, *fh2, *temp, *metal;} subcloud_cells;

struct subcloud_props
{
    double mass, mass_h2, pos[3], cm[3], vel[3]; /* pos: densest cell; cm: centre of mass (both comoving, wrapped); vel: code units, mass-weighted */
    double rrms, rhalf;                           /* comoving: mass-weighted rms distance from cm; radius about cm holding half the mass */
    double sigma;                                 /* physical 3D velocity dispersion about vel, with Hubble flow, mass-weighted */
    double ekin, etherm, epot, alpha;             /* physical: 0.5 M sigma^2; sum m u; 0.5 sum m_i Phi_i of the members alone; 2 (ekin + etherm) / |epot| */
    double nh_mean, nh_max, temp_mean, metal_mean;/* mass-weighted means */
    int bound;                                    /* ekin + etherm + epot < 0 */
};

/* Properties of the cloud with members mem[0..n) (order: densest first). xh = hydrogen mass fraction for the H2 mass.
   Sums run in member order. */
template <typename Kernel>
static inline void subcloud_properties(const subcloud_cells &c, const long *mem, long n, const hbt_unbind_params &up, const hbt_tree_params &tp, const Kernel &phi, double xh, subcloud_props &o)
{
    const hbt_particles &q = c.q; const double a = up.fac_comov_to_phys;
    std::vector<double> x;
    subcloud_unwrap(q.pos, mem, n, up.box, x);   /* a cloud is a linked subset of a set that passed the half-period check */
    double m = 0, mh2 = 0, sx[3] = {0, 0, 0}, sv[3] = {0, 0, 0}, snh = 0, st = 0, sz = 0, su = 0, nhmax = 0;
    for(long i = 0; i < n; i++)
    {
        const long p = mem[i]; const double mi = q.mass[p];
        m += mi; mh2 += mi * xh * c.fh2[p]; snh += mi * c.nh[p]; st += mi * c.temp[p]; sz += mi * c.metal[p]; su += mi * q.utherm[p]; if(c.nh[p] > nhmax) {nhmax = c.nh[p];}
        for(int k = 0; k < 3; k++) {sx[k] += mi * x[3 * i + k]; sv[k] += mi * q.vel[3 * p + k];}
    }
    double r2s = 0, v2s = 0; std::vector<std::pair<double, double> > rm(n);
    for(int k = 0; k < 3; k++) {sx[k] /= m; sv[k] /= m;}
    for(long i = 0; i < n; i++)
    {
        const long p = mem[i]; double r2 = 0, v2 = 0;
        for(int k = 0; k < 3; k++)
        {
            const double dx = x[3 * i + k] - sx[k], dv = up.fac_vel_to_phys * (q.vel[3 * p + k] - sv[k]) + up.fac_hubbleflow * a * dx;
            r2 += dx * dx; v2 += dv * dv;
        }
        r2s += q.mass[p] * r2; v2s += q.mass[p] * v2; rm[i] = std::make_pair(sqrt(r2), q.mass[p]);
    }
    std::sort(rm.begin(), rm.end());
    double macc = 0; o.rhalf = 0;
    for(long i = 0; i < n; i++) {macc += rm[i].second; if(macc >= 0.5 * m) {o.rhalf = rm[i].first; break;}}
    /* self-gravity of the members: local unwrapped copy, the halo finder's potential provider */
    std::vector<double> lm(n), lh(n), lz(3 * (size_t)n, 0.), lu(n, 0.), pot(n, 0.); std::vector<long> all(n);
    for(long i = 0; i < n; i++) {lm[i] = q.mass[mem[i]]; lh[i] = q.h[mem[i]]; all[i] = i;}
    hbt_particles lq; lq.pos = x.data(); lq.vel = lz.data(); lq.mass = lm.data(); lq.h = lh.data(); lq.utherm = lu.data();
    hbt_tree_potential<Kernel> prov; prov.q = lq; prov.box = 0; prov.phi = phi; prov.par = tp;
    prov.sum(all.data(), n, all.data(), n, pot.data());
    double w = 0;
    for(long i = 0; i < n; i++) {w += lm[i] * pot[i];}
    o.mass = m; o.mass_h2 = mh2; o.rrms = sqrt(r2s / m); o.sigma = sqrt(v2s / m);
    o.ekin = 0.5 * v2s; o.etherm = su; o.epot = 0.5 * up.G / a * w;
    o.alpha = (o.epot < 0) ? 2. * (o.ekin + o.etherm) / (-o.epot) : 0.; o.bound = (o.ekin + o.etherm + o.epot < 0);
    o.nh_mean = snh / m; o.nh_max = nhmax; o.temp_mean = st / m; o.metal_mean = sz / m;
    for(int k = 0; k < 3; k++)
    {
        double xc = sx[k] + q.pos[3 * mem[0] + k];
        if(up.box > 0) {if(xc < 0) {xc += up.box;} else if(xc >= up.box) {xc -= up.box;}}
        o.cm[k] = xc; o.vel[k] = sv[k]; o.pos[k] = q.pos[3 * mem[0] + k];
    }
}

#endif
