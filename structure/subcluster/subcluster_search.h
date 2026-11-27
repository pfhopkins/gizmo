#ifndef SUBCLUSTER_SEARCH_H
#define SUBCLUSTER_SEARCH_H
/* SUBCLUSTER search of one host (host code, no MPI, no GIZMO globals): stars-only FOF, then per candidate group:
   multiples, gas near its stars as a constant external potential, unbinding of the candidate's nodes (single stars and
   centres of mass of multiples) with hbt_unbind_ext, expansion to stars, properties. See subcluster_core.h.
   The catalogue is appended to, so several hosts (and the tracking pass of subcluster_track.h) fill one catalogue. */
#include <utility>
#include "subcluster_core.h"
#include "../hbt/hbt_tree_potential.h"

struct subcluster_catalogue
{
    /* per cluster */
    std::vector<long> nstar, nmultiple, member_offset, host;
    std::vector<long> fof_nstar; std::vector<double> fof_mass;   /* the star FOF group (candidate) the cluster was unbound from: stars, stellar mass */
    std::vector<double> mass, pos, vel, rhalf, sigma, gas_mass; /* pos: comoving, of the member at the potential minimum; vel: code units, mass-weighted;
                                                                  rhalf: physical, half the stellar mass about pos; sigma: physical, 3D, of the bound
                                                                  nodes; gas_mass: gas counted in the potential */
    std::vector<long> member;                                   /* particle indices of the bound stars, most bound first, cluster after cluster */
    /* per multiple of a cluster: members as particle index (>= 0) or -(row + 1) of an earlier row of this table */
    std::vector<long> mult_cluster, mult_a, mult_b;
    std::vector<double> mult_sma, mult_ecc, mult_ebind;
    /* counts over all hosts */
    long nfof = 0, ncandidate = 0, ndissolved = 0, ninvalid = 0; /* FOF groups, groups of at least min_stars, candidates left below min_stars, candidates with invalid input */
    long nhost_searched = 0, nhost_skipped = 0;                 /* hosts searched / below the host thresholds */
    int status = 0;                                             /* 0, or the negative return value of subcluster_fof of the last failing host */
    long ncluster() const {return (long)nstar.size();}
    long member_end(long c) const {return (c + 1 < ncluster()) ? member_offset[c + 1] : (long)member.size();}
};

/* host of a cluster found in a search over a whole FOF group: the subhalo holding the largest share of the members' mass; sub[p]: subhalo of
   particle p, -1: bound to none. Equal mass: a subhalo before -1, then the lower number. No member: -1. */
static inline long long subcluster_majority_host(const long *member, long n, const double *mass, const long long *sub)
{
    std::vector<std::pair<long long, double> > v((size_t)(n > 0 ? n : 0));
    for(long j = 0; j < n; j++) {v[j] = std::make_pair(sub[member[j]], mass[member[j]]);}
    std::sort(v.begin(), v.end());   /* by subhalo, then by mass: the sums do not depend on the member order */
    long long best = -1; double mbest = -1;
    for(size_t i = 0; i < v.size();)
    {
        size_t j = i; double m = 0;
        for(; j < v.size() && v[j].first == v[i].first; j++) {m += v[j].second;}
        if(m > mbest || (m == mbest && best < 0)) {best = v[i].first; mbest = m;}   /* ascending numbers: an equal later one does not replace a subhalo */
        i = j;
    }
    return best;
}

/* mass of the particles list[0..n) within comoving distance R of centre */
static inline double subcluster_enclosed_mass(const hbt_particles &q, const long *list, long n, const double *centre, double box, double R)
{
    double m = 0;
    for(long i = 0; i < n; i++)
    {
        double r2 = 0;
        for(int k = 0; k < 3; k++) {const double dx = hbt_nearest(q.pos[3 * list[i] + k] - centre[k], box); r2 += dx * dx;}
        if(r2 <= R * R) {m += q.mass[list[i]];}
    }
    return m;
}

/* One candidate: the stars idx[0..n) (any order; sorted here). Appends a cluster to cat if at least sp.min_stars stars
   are bound. Returns 1 (cluster), 0 (dissolved), -1 (invalid input or iteration limit). */
template <typename Kernel>
static inline int subcluster_process_candidate(const subcluster_params &sp, const hbt_unbind_params &up, const hbt_tree_params &tp, const hbt_particles &q,
                                               std::vector<long> idx, const long *gas, long ngas, const Kernel &phi, long host, subcluster_catalogue &cat)
{
    const long n = (long)idx.size();
    if(n <= 0) {cat.ndissolved++; return 0;}
    const double a = up.fac_comov_to_phys, lgas = sp.gas_attach_length / a;
    std::sort(idx.begin(), idx.end());   /* by particle index: the result does not depend on the order of the star list */
    subcluster_nodes nd;
    const double hstar = sp.star_softening_override ? sp.kernel_radius_per_softening * sp.star_softening / a : -1.;
    subcluster_find_multiples(q, idx.data(), n, up, sp.find_multiples ? sp.multiple_isolation : 0., hstar, phi, nd);
    const long nnode = (long)nd.mass.size();
    /* gas within lgas of a star of the candidate (box prefilter, then exact) */
    std::vector<long> gl; double gmass = 0;
    if(sp.gas_in_binding_energy && ngas > 0 && lgas > 0)
    {
        double lo[3], hi[3];
        for(int k = 0; k < 3; k++) {lo[k] = hi[k] = 0;}
        for(long i = 0; i < n; i++) {for(int k = 0; k < 3; k++) {if(nd.pos[3 * i + k] < lo[k]) {lo[k] = nd.pos[3 * i + k];} if(nd.pos[3 * i + k] > hi[k]) {hi[k] = nd.pos[3 * i + k];}}}
        for(long c = 0; c < ngas; c++)
        {
            double x[3]; int in = 1;
            for(int k = 0; k < 3; k++) {x[k] = hbt_nearest(q.pos[3 * gas[c] + k] - q.pos[3 * idx[0] + k], up.box); if(x[k] < lo[k] - lgas || x[k] > hi[k] + lgas) {in = 0;}}
            if(!in) {continue;}
            for(long i = 0; i < n; i++)
            {
                const double ex = x[0] - nd.pos[3 * i], ey = x[1] - nd.pos[3 * i + 1], ez = x[2] - nd.pos[3 * i + 2];
                if(ex * ex + ey * ey + ez * ez < lgas * lgas) {gl.push_back(c); gmass += q.mass[gas[c]]; break;}
            }
        }
    }
    /* local particle set: the nodes, then the attached gas (sources of the external term only) */
    const long ngl = (long)gl.size(), nloc = nnode + ngl;
    std::vector<double> lpos(3 * nloc), lvel(3 * nloc, 0.), lmass(nloc), lh(nloc), lu(nloc, 0.), pext(nloc, 0.), pot(nloc), energy(nloc), work(nloc); std::vector<long long> lchain(nloc, 0);
    for(long i = 0; i < nnode; i++) {for(int k = 0; k < 3; k++) {lpos[3 * i + k] = nd.pos[3 * i + k]; lvel[3 * i + k] = nd.vel[3 * i + k];} lmass[i] = nd.mass[i]; lh[i] = nd.h[i]; lchain[i] = nd.chain[i];}
    for(long c = 0; c < ngl; c++)
    {
        const long p = gas[gl[c]], i = nnode + c;
        for(int k = 0; k < 3; k++) {lpos[3 * i + k] = hbt_nearest(q.pos[3 * p + k] - q.pos[3 * idx[0] + k], up.box);}
        lmass[i] = q.mass[p]; lh[i] = q.h[p];
    }
    hbt_particles lq; lq.pos = lpos.data(); lq.vel = lvel.data(); lq.mass = lmass.data(); lq.h = lh.data(); lq.utherm = lu.data(); if(q.chain) {lq.chain = lchain.data();}
    hbt_unbind_params lpar = up; lpar.min_removed_per_pass = sp.unbind_min_removed; lpar.min_len = 2; lpar.box = 0;   /* local coordinates are unwrapped */
    hbt_tree_potential<Kernel> prov; prov.q = lq; prov.box = 0; prov.phi = phi; prov.par = tp;
    std::vector<long> d, removed, gsrc(ngl);
    for(long i = 0; i < nnode; i++) {if(nd.parent[i] < 0) {d.push_back(i);}}
    removed.resize(d.size());
    if(ngl > 0)
    {
        for(long c = 0; c < ngl; c++) {gsrc[c] = nnode + c;}
        prov.sum(d.data(), (long)d.size(), gsrc.data(), ngl, pext.data());
    }
    hbt_unbind_info info;
    const long nb = hbt_unbind_ext(lpar, lq, prov, pext.data(), d.data(), (long)d.size(), pot.data(), energy.data(), removed.data(), work.data(), &info);
    if(info.status != 0) {cat.ninvalid++; return -1;}
    /* bound stars: those whose top node is bound; order by the top node's binding energy, then list position */
    std::vector<char> bound(nnode, 0);
    for(long i = 0; i < nb; i++) {bound[d[i]] = 1;}
    std::vector<long> ms;
    for(long i = 0; i < n; i++) {if(bound[nd.top(i)]) {ms.push_back(i);}}
    if(nb <= 0 || (long)ms.size() < sp.min_stars) {cat.ndissolved++; return 0;}
    std::sort(ms.begin(), ms.end(), [&](long x, long y) {const double ex = energy[nd.top(x)], ey = energy[nd.top(y)]; return (ex != ey) ? (ex < ey) : (x < y);});
    /* properties */
    long pmin = d[0];
    for(long i = 1; i < nb; i++) {if(pot[d[i]] < pot[pmin]) {pmin = d[i];}}
    double mtot = 0, vb[3] = {0, 0, 0};
    for(long i : ms) {mtot += nd.mass[i]; for(int k = 0; k < 3; k++) {vb[k] += nd.mass[i] * nd.vel[3 * i + k];}}
    for(int k = 0; k < 3; k++) {vb[k] /= mtot;}
    std::vector<std::pair<double, double> > rm; double s2 = 0;
    for(long i : ms)
    {
        double r2 = 0;
        for(int k = 0; k < 3; k++) {const double dx = nd.pos[3 * i + k] - nd.pos[3 * pmin + k]; r2 += dx * dx;}
        rm.push_back(std::make_pair(sqrt(r2), nd.mass[i]));
    }
    double xb[3] = {0, 0, 0};
    for(long j = 0; j < nb; j++) {for(int k = 0; k < 3; k++) {xb[k] += nd.mass[d[j]] * nd.pos[3 * d[j] + k];}}
    for(int k = 0; k < 3; k++) {xb[k] /= mtot;}
    for(long j = 0; j < nb; j++)   /* 3D dispersion of the bound nodes about their centre of mass: a multiple counts with its centre-of-mass velocity, not its orbital motion */
    {
        const long i = d[j]; double v2 = 0;
        for(int k = 0; k < 3; k++) {const double dv = up.fac_vel_to_phys * (nd.vel[3 * i + k] - vb[k]) + up.fac_hubbleflow * a * (nd.pos[3 * i + k] - xb[k]); v2 += dv * dv;}
        s2 += nd.mass[i] * v2;
    }
    std::sort(rm.begin(), rm.end());
    double macc = 0, rhalf = 0;
    for(size_t i = 0; i < rm.size(); i++) {macc += rm[i].second; if(macc >= 0.5 * mtot) {rhalf = rm[i].first; break;}}
    const long cl = cat.ncluster();
    cat.member_offset.push_back((long)cat.member.size());
    for(long i : ms) {cat.member.push_back(idx[i]);}
    cat.nstar.push_back((long)ms.size()); cat.mass.push_back(mtot); cat.rhalf.push_back(a * rhalf); cat.sigma.push_back(sqrt(s2 / mtot)); cat.gas_mass.push_back(gmass); cat.host.push_back(host);
    {double mf = 0; for(long i = 0; i < n; i++) {mf += q.mass[idx[i]];} cat.fof_nstar.push_back(n); cat.fof_mass.push_back(mf);}
    for(int k = 0; k < 3; k++)
    {
        double x = nd.pos[3 * pmin + k] + q.pos[3 * idx[0] + k];
        if(up.box > 0) {if(x < 0) {x += up.box;} else if(x >= up.box) {x -= up.box;}}
        cat.pos.push_back(x); cat.vel.push_back(vb[k]);
    }
    /* multiples whose top node is bound; rows are in creation order, so members come before the multiples built from them */
    std::vector<long> row(nd.a.size(), -1); long nm = 0;
    for(size_t r = 0; r < nd.a.size(); r++)
    {
        if(!bound[nd.top(n + (long)r)]) {continue;}
        row[r] = (long)cat.mult_a.size(); nm++;
        const long ma = nd.a[r], mb = nd.b[r];
        cat.mult_cluster.push_back(cl);
        cat.mult_a.push_back(ma < n ? idx[ma] : -(row[ma - n] + 1)); cat.mult_b.push_back(mb < n ? idx[mb] : -(row[mb - n] + 1));
        cat.mult_sma.push_back(nd.sma[r]); cat.mult_ecc.push_back(nd.ecc[r]); cat.mult_ebind.push_back(nd.ebind[r]);
    }
    cat.nmultiple.push_back(nm);
    return 1;
}

/* Clusters among the stars[0..nstars) of one host; gas[0..ngas) is the host's gas (may be empty). Appends to cat with
   the given host number. A host with fewer than sp.min_host_stars stars or less than sp.min_host_stellar_mass in
   stars is not searched (returns 0). Returns 1 if searched, a negative subcluster_fof value on failure.
   up: G, cosmological factors, box and the unbinding fractions (per-pass minimum and minimum length are set per candidate);
   tp: tree parameters of the potential provider (small candidates are summed directly). */
template <typename Kernel>
static inline int subcluster_search(const subcluster_params &sp, const hbt_unbind_params &up, const hbt_tree_params &tp, const hbt_particles &q,
                                    const long *stars, long nstars, const long *gas, long ngas, const Kernel &phi, long host, subcluster_catalogue &cat)
{
    double mstars = 0;
    for(long i = 0; i < nstars; i++) {mstars += q.mass[stars[i]];}
    if(nstars < sp.min_host_stars || mstars < sp.min_host_stellar_mass) {cat.nhost_skipped++; return 0;}
    std::vector<long> group, sizes;
    const long ng = subcluster_fof(q.pos, stars, nstars, up.box, sp.link_length / up.fac_comov_to_phys, group, sizes);
    if(ng < 0) {cat.status = (int)ng; return (int)ng;}
    cat.nhost_searched++; cat.nfof += ng;
    /* list positions of the stars by group */
    std::vector<long> start(ng + 1, 0), fill(ng), bygroup(nstars);
    for(long g = 0; g < ng; g++) {start[g + 1] = start[g] + sizes[g]; fill[g] = start[g];}
    for(long i = 0; i < nstars; i++) {bygroup[fill[group[i]]++] = i;}
    for(long g = 0; g < ng && sizes[g] >= sp.min_stars; g++)
    {
        cat.ncandidate++;
        std::vector<long> idx(sizes[g]);
        for(long i = 0; i < sizes[g]; i++) {idx[i] = stars[bygroup[start[g] + i]];}
        subcluster_process_candidate(sp, up, tp, q, idx, gas, ngas, phi, host, cat);
    }
    return 1;
}

#endif
