#ifndef SUBCLOUD_TRACK_H
#define SUBCLOUD_TRACK_H
/* SUBCLOUD between two outputs: links by shared gas mass through the (ID, child) lineage (structure/hbt/hbt_key.h).
   No GIZMO globals, no MPI.
   Table of the previous catalogue: member key -> (previous cloud, mass then, generation then), sorted by key.
   A current particle belongs to the table entry of its own key or, with the lineage rule, of its nearest ancestor in
   the table, the latter only if the particle was born after the previous output: a split or spawn sets child bit g of
   the newborn, g = generation of the parent before the event, so every child bit cleared on the walk must be at or
   above the entry's generation then (subcloud_lookup). A sibling that split off earlier, or a star spawned earlier,
   existed outside the cloud at the previous output and gets no entry. A cell that became a star keeps its key; a
   merged-away cell has no carrier. Not covered: generation rollover (child bit 30 set; counted by the caller).
   Gas: a cell i of entry e passes on w_i = m_i min(1, m_e / S_e), S_e = summed current mass of the gas cells of e:
   the children of a split share m_e, the survivor of a merge passes on m_e only, mass gained since is not counted.
   Shared mass S(p, c) = sum of w_i over the member cells of current cloud c whose entry belongs to previous cloud p,
   summed in (p, c, particle index) order. A link needs S >= min_shared_fraction x min(M_p, M_c) and S > 0.
   Descendant of p: the c with the largest S (equal: larger M_c, then lower number); main progenitor of c: the p with
   the largest S (equal: larger M_p, then lower number). Chains as in GADGET-4: FirstProg / NextProg over the previous
   clouds with the same descendant, FirstDesc / NextDesc over the current clouds with the same main progenitor, in
   increasing number.
   Stars: a star born after the previous output whose entry belongs to p counts with its whole current mass for the
   stellar mass formed from p (a sampled star gathers mass from several cells, so it is not part of S_e). */
#include <stdio.h>
#include <string>
#include "subcloud_core.h"
#include "../hbt/hbt_key.h"
#include "../hbt/hbt_history_core.h"

struct subcloud_link_result
{
    std::vector<long long> desc, first_desc, next_prog;          /* per previous cloud; HBT_NONE where empty */
    std::vector<double> desc_shared, gas_surviving, stars_formed; /* per previous cloud: S with the descendant; passed-on mass still in gas; mass of the stars born from it since */
    std::vector<long long> prog, first_prog, next_desc;          /* per current cloud */
    std::vector<double> prog_shared;
    long long nexact = 0, nlineage = 0;                          /* current cloud members linked by their own key / through an ancestor */
    int status = 0;                                              /* 1: the table names a cloud outside 0 .. nprev-1 (nothing done) */
};

/* table entry of k (see the header); -1 if none; *exact = 1 if k itself is in the table */
KOKKOS_INLINE_FUNCTION long subcloud_lookup(const hbt_key_t *tkey, const long long *tgen, long n, hbt_key_t k, int lineage, int *exact)
{
    long idx = hbt_key_find(tkey, n, k);
    *exact = (idx >= 0);
    if(idx >= 0 || !lineage) {return idx;}
    for(int step = 0; step <= 64; step++)
    {
        if(k.child == 0) {return -1;}
        const int b = hbt_top_bit(k.child);   /* bits are cleared from the top, so b is the lowest cleared so far */
        k.child ^= ((uint64_t)1) << b;
        idx = hbt_key_find(tkey, n, k);
        if(idx >= 0) {return ((long long)b >= tgen[idx]) ? idx : -1;}
    }
    return -1;
}

/* tkey (sorted), tcloud, tmass, tgen: the ntable previous members; mprev[nprev], mcur[ncur]: cloud masses;
   key, type (0 gas, 4 star), mass, birth (formation time of a star), cloud (current cloud of a gas cell, -1: none) of
   the n current particles; tprev: time of the previous catalogue */
static inline void subcloud_links(const subcloud_params &sp, const hbt_key_t *tkey, const long long *tcloud, const double *tmass, const long long *tgen, long ntable, long long nprev,
                                  const double *mprev, const hbt_key_t *key, const int *type, const double *mass, const double *birth, const long long *cloud, long n, long long ncur,
                                  const double *mcur, double tprev, subcloud_link_result &r)
{
    r = subcloud_link_result();
    std::vector<long> entry(n > 0 ? n : 0, -1); std::vector<double> S(ntable > 0 ? ntable : 0, 0.);
    for(long i = 0; i < n; i++)
    {
        if(!(type[i] == 0 || (type[i] == 4 && birth[i] >= tprev))) {continue;}   /* star formation at the output time runs after the output */
        int exact = 0; const long e = subcloud_lookup(tkey, tgen, ntable, key[i], sp.lineage, &exact);
        if(e < 0) {continue;}
        if(tcloud[e] < 0 || tcloud[e] >= nprev) {r.status = 1; return;}
        entry[i] = e;
        if(type[i] == 0) {S[e] += mass[i]; if(cloud[i] >= 0) {if(exact) {r.nexact++;} else {r.nlineage++;}}}
    }
    r.desc.assign(nprev, HBT_NONE); r.first_desc.assign(nprev, HBT_NONE); r.next_prog.assign(nprev, HBT_NONE);
    r.desc_shared.assign(nprev, 0.); r.gas_surviving.assign(nprev, 0.); r.stars_formed.assign(nprev, 0.);
    r.prog.assign(ncur, HBT_NONE); r.first_prog.assign(ncur, HBT_NONE); r.next_desc.assign(ncur, HBT_NONE); r.prog_shared.assign(ncur, 0.);
    struct row {long long p, c; long i; double w;};
    std::vector<row> rows;
    for(long i = 0; i < n; i++)
    {
        const long e = entry[i];
        if(e < 0) {continue;}
        if(type[i] != 0) {r.stars_formed[tcloud[e]] += mass[i]; continue;}
        const double w = mass[i] * ((S[e] > tmass[e]) ? tmass[e] / S[e] : 1.);
        r.gas_surviving[tcloud[e]] += w;
        if(cloud[i] >= 0) {row x; x.p = tcloud[e]; x.c = cloud[i]; x.i = i; x.w = w; rows.push_back(x);}
    }
    std::sort(rows.begin(), rows.end(), [](const row &x, const row &y) {return (x.p != y.p) ? (x.p < y.p) : ((x.c != y.c) ? (x.c < y.c) : (x.i < y.i));});
    for(size_t j = 0; j < rows.size();)
    {
        const long long p = rows[j].p, c = rows[j].c; double s = 0;
        for(; j < rows.size() && rows[j].p == p && rows[j].c == c; j++) {s += rows[j].w;}
        const double msmall = (mprev[p] < mcur[c]) ? mprev[p] : mcur[c];
        if(!(s > 0) || !(s >= sp.min_shared_fraction * msmall)) {continue;}
        const long long d = r.desc[p], g = r.prog[c];
        if(d == HBT_NONE || s > r.desc_shared[p] || (s == r.desc_shared[p] && (mcur[c] > mcur[d] || (mcur[c] == mcur[d] && c < d)))) {r.desc[p] = c; r.desc_shared[p] = s;}
        if(g == HBT_NONE || s > r.prog_shared[c] || (s == r.prog_shared[c] && (mprev[p] > mprev[g] || (mprev[p] == mprev[g] && p < g)))) {r.prog[c] = p; r.prog_shared[c] = s;}
    }
    for(long long p = nprev - 1; p >= 0; p--) {if(r.desc[p] != HBT_NONE) {r.next_prog[p] = r.first_prog[r.desc[p]]; r.first_prog[r.desc[p]] = p;}}
    for(long long c = ncur - 1; c >= 0; c--) {if(r.prog[c] != HBT_NONE) {r.next_desc[c] = r.first_desc[r.prog[c]]; r.first_desc[r.prog[c]] = c;}}
}

#endif
