#ifndef SUBCLUSTER_TRACK_H
#define SUBCLUSTER_TRACK_H
/* SUBCLUSTER between two outputs (host code, no MPI, no GIZMO globals):
   - links between the previous and the current clusters by GADGET-4's scores over the member keys
     (structure/hbt/hbt_history_core.h): main progenitor of every current cluster, descendant of every previous one
     (subcluster_link: the links written to the link files; the catalogue's ClusterPrevNr is their main progenitor);
     a star is looked up by its own key only (no lineage rule, whatever hbt_history_params.lineage says): stars neither
     split nor spawn, so a key that descends from a member's key belongs to another particle, which was no member;
   - recovery (subcluster_params.track_previous): the stars of a previous cluster that are in no current cluster are
     tried again as a candidate, in the host that holds most of them, if they are at least min_stars and more than
     the cluster's stars inside its descendant (none if it has no descendant; the descendant is decided by its 16
     most-bound stars alone, so a count over all members is used here); if at least min_stars of them are bound the
     cluster is appended to the catalogue and flagged as tracked. This keeps a cluster that FOF linked to another one
     (fly-by) or no longer links. Outer stars of a cluster whose core is found with most of its stars are not added
     back.
   - per-cluster statistics of a per-star quantity (age, metallicity). */
#include "subcluster_search.h"
#include "../hbt/hbt_history_core.h"

struct subcluster_stats {std::vector<double> mean, std, min, max;};

/* mass-weighted mean and standard deviation, minimum and maximum of value[] over the members of every cluster */
static inline void subcluster_member_stats(const subcluster_catalogue &cat, const double *mass, const double *value, subcluster_stats &s)
{
    const long nc = cat.ncluster();
    s.mean.assign(nc, 0.); s.std.assign(nc, 0.); s.min.assign(nc, 0.); s.max.assign(nc, 0.);
    for(long c = 0; c < nc; c++)
    {
        double m = 0, mv = 0, lo = 1e300, hi = -1e300;
        for(long j = cat.member_offset[c]; j < cat.member_end(c); j++) {const long p = cat.member[j]; m += mass[p]; mv += mass[p] * value[p]; if(value[p] < lo) {lo = value[p];} if(value[p] > hi) {hi = value[p];}}
        if(!(m > 0)) {continue;}
        const double mean = mv / m; double var = 0;
        for(long j = cat.member_offset[c]; j < cat.member_end(c); j++) {const long p = cat.member[j]; var += mass[p] * (value[p] - mean) * (value[p] - mean);}
        s.mean[c] = mean; s.std[c] = sqrt(var / m); s.min[c] = lo; s.max[c] = hi;
    }
}

/* tree links between the previous and the current clusters (subcluster_link, below) */
struct subcluster_links
{
    std::vector<long long> desc, first_desc, next_prog;   /* per previous cluster (HBT_NONE: none) */
    std::vector<long long> prog, first_prog, next_desc;   /* per current cluster */
    std::vector<char> desc_fallback, prog_fallback, dissolved;
    long long nrows = 0; int status = 0;
};
static inline void subcluster_link(const hbt_history_params &hp, const hbt_key_t *key, const double *mass, const subcluster_catalogue &cat,
                                   const hbt_key_t *tk, const long long *tsub, const long long *trank, long ntable, long long nprev, subcluster_links &L);

struct subcluster_track_result
{
    std::vector<long long> prev_nr;  /* per current cluster: main progenitor in the previous catalogue = links.prog (the catalogue and the link file name the same cluster), HBT_NONE if none */
    std::vector<long long> desc;     /* per previous cluster: descendant by its tracked members alone (the rule the recovery uses), HBT_NONE if none */
    subcluster_links links;          /* the links for the link files, of the catalogue as it is after the recovery */
    std::vector<char> tracked;       /* per current cluster: 1 if it was recovered from the previous members */
    long nrecovered = 0, ntried = 0; /* previous clusters recovered / tried */
    long nmatched = 0;               /* current stars that were members of a previous cluster */
    int status = 0;                  /* 1: the table names a previous cluster outside 0 .. nprev-1 (nothing done, or no links) */
};

/* table (tkeys sorted, tsub = previous cluster, trank = rank in it; hbt_history_build) of the previous catalogue's
   nprev clusters; pkey = key of every particle; host_stars / host_gas = particle lists of every host (the host
   numbers used in cat.host index these). Appends recovered clusters to cat. */
template <typename Kernel>
static inline void subcluster_track(const subcluster_params &sp, const hbt_unbind_params &up, const hbt_tree_params &tp, const hbt_history_params &hp, const hbt_particles &q,
                                    const hbt_key_t *pkey, long npart, const std::vector<std::vector<long> > &host_stars, const std::vector<std::vector<long> > &host_gas,
                                    const hbt_key_t *tkeys, const long long *tsub, const long long *trank, long ntable, long long nprev, const Kernel &phi,
                                    subcluster_catalogue &cat, subcluster_track_result &res)
{
    res = subcluster_track_result();
    /* previous cluster, rank and table entry of every star of every host */
    std::vector<long long> psub(npart, HBT_NONE), prank(npart, HBT_NONE); std::vector<long> pidx(npart, -1);
    for(size_t h = 0; h < host_stars.size(); h++)
    {
        for(long p : host_stars[h])
        {
            int exact; long idx = hbt_history_lookup(tkeys, ntable, pkey[p], 0, &exact);   /* own key only */
            if(idx >= 0 && tsub[idx] == HBT_NONE) {idx = -1;}
            if(idx >= 0 && (tsub[idx] < 0 || tsub[idx] >= nprev)) {res.status = 1; return;}   /* table does not belong to a catalogue of nprev clusters */
            if(idx >= 0) {psub[p] = tsub[idx]; prank[p] = trank[idx]; pidx[p] = idx; res.nmatched++;}
        }
    }
    std::vector<long long> first_desc(nprev), next_prog(nprev), first_prog, next_desc;
    auto links = [&]()
    {
        const long nc = cat.ncluster();
        std::vector<long long> ps, pr, cs, cr, carriers, count(ntable + 1); std::vector<long> ridx, work;
        for(long c = 0; c < nc; c++) {for(long j = cat.member_offset[c]; j < cat.member_end(c); j++)
        {
            const long p = cat.member[j];
            if(psub[p] != HBT_NONE) {ps.push_back(psub[p]); pr.push_back(prank[p]); cs.push_back(c); cr.push_back(j - cat.member_offset[c]); ridx.push_back(pidx[p]);}
        }}
        carriers.resize(ridx.size() + 1); work.resize(ridx.size() + 1);
        hbt_history_carrier_counts(ridx.data(), (long)ridx.size(), ntable, count.data(), carriers.data());
        res.desc.assign(nprev, HBT_NONE); res.prev_nr.assign(nc, HBT_NONE); first_prog.assign(nc, HBT_NONE); next_desc.assign(nc, HBT_NONE);
        hbt_descendant_links(hp, ps.data(), pr.data(), cs.data(), cr.data(), carriers.data(), (long)ps.size(), nprev, nc, res.desc.data(), first_desc.data(), next_prog.data(),
                             res.prev_nr.data(), first_prog.data(), next_desc.data(), work.data());
    };
    links();
    res.tracked.assign(cat.ncluster(), 0);
    if(sp.track_previous && nprev > 0)
    {
        /* stars of each previous cluster that are members of its descendant */
        std::vector<long> cluster_of(npart, -1), in_desc(nprev, 0);
        for(long c = 0; c < cat.ncluster(); c++) {for(long j = cat.member_offset[c]; j < cat.member_end(c); j++) {cluster_of[cat.member[j]] = c;}}
        for(long p : cat.member) {if(psub[p] != HBT_NONE && res.desc[psub[p]] == cluster_of[p]) {in_desc[psub[p]]++;}}
        /* surviving stars of previous clusters that are in no cluster: (previous cluster, host, particle) */
        struct row {long long prev; long host, p;};
        std::vector<row> rows;
        for(size_t h = 0; h < host_stars.size(); h++) {for(long p : host_stars[h]) {if(psub[p] != HBT_NONE && cluster_of[p] < 0) {row r; r.prev = psub[p]; r.host = (long)h; r.p = p; rows.push_back(r);}}}
        std::sort(rows.begin(), rows.end(), [](const row &x, const row &y) {return (x.prev != y.prev) ? (x.prev < y.prev) : ((x.host != y.host) ? (x.host < y.host) : (x.p < y.p));});
        size_t i = 0;
        while(i < rows.size())
        {
            size_t e = i; while(e < rows.size() && rows[e].prev == rows[i].prev) {e++;}
            /* the host with most of them (the lowest number among equals) */
            size_t best = i, bestn = 0, s = i;
            while(s < e) {size_t t = s; while(t < e && rows[t].host == rows[s].host) {t++;} if(t - s > bestn) {bestn = t - s; best = s;} s = t;}
            if((long)bestn >= sp.min_stars && (long)bestn > in_desc[rows[i].prev])
            {
                std::vector<long> idx; for(size_t t = best; t < best + bestn; t++) {idx.push_back(rows[t].p);}
                const long h = rows[best].host, nd0 = cat.ndissolved, ni0 = cat.ninvalid;
                res.ntried++;
                if(subcluster_process_candidate(sp, up, tp, q, idx, host_gas[h].data(), (long)host_gas[h].size(), phi, h, cat) == 1) {res.nrecovered++; res.tracked.push_back(1);}
                cat.ndissolved = nd0; cat.ninvalid = ni0;   /* failed recovery attempts are counted in ntried - nrecovered, not as candidates */
            }
            i = e;
        }
        if(res.nrecovered > 0) {links();}
    }
    /* the links of the link files, once; their main progenitor (with the fallback over all shared members, equal scores to the pair sharing more mass) is the catalogue's previous number */
    subcluster_link(hp, pkey, q.mass, cat, tkeys, tsub, trank, ntable, nprev, res.links);
    if(res.links.status != 0) {res.status = 1; return;}
    for(long c = 0; c < cat.ncluster(); c++) {res.prev_nr[c] = res.links.prog[c];}
}

/* Tree links between the previous clusters and the current catalogue, by the rules of the subhalo trees
   (hbt_descendant_links_ext): a previous cluster's descendant is the current cluster with the largest score of its
   16 most bound members (weight falling with rank); equal scores go to the pair sharing more mass, then to the lower
   number; a cluster none of whose tracked members is in a cluster is linked through all its shared members (flagged);
   without any shared member it has no descendant: dissolved. Progenitors the same way from the current side.
   Table tk, tsub, trank: the previous clusters' member keys, sorted (hbt_history_build), rank = position in the
   member list (most bound first). key, mass: per particle. Rank of a current member: its position in cat.member. */
static inline void subcluster_link(const hbt_history_params &hp, const hbt_key_t *key, const double *mass, const subcluster_catalogue &cat,
                                   const hbt_key_t *tk, const long long *tsub, const long long *trank, long ntable, long long nprev, subcluster_links &L)
{
    const long long nc = cat.ncluster();
    std::vector<long long> ps, pr, cs, cr; std::vector<double> ms; std::vector<long> ridx;
    for(long long c = 0; c < nc; c++)
    {
        for(long j = cat.member_offset[c]; j < cat.member_end(c); j++)
        {
            int exact = 0; const long ix = (ntable > 0) ? hbt_history_lookup(tk, ntable, key[cat.member[j]], 0, &exact) : -1;   /* own key only */
            if(ix < 0 || tsub[ix] == HBT_NONE) {continue;}
            ps.push_back(tsub[ix]); pr.push_back(trank[ix]); cs.push_back(c); cr.push_back(j - cat.member_offset[c]); ms.push_back(mass[cat.member[j]]); ridx.push_back(ix);
        }
    }
    L.nrows = (long long)ps.size();
    L.desc.assign((size_t)nprev + 1, HBT_NONE); L.first_desc.assign((size_t)nprev + 1, HBT_NONE); L.next_prog.assign((size_t)nprev + 1, HBT_NONE);
    L.prog.assign((size_t)nc + 1, HBT_NONE); L.first_prog.assign((size_t)nc + 1, HBT_NONE); L.next_desc.assign((size_t)nc + 1, HBT_NONE);
    L.desc_fallback.assign((size_t)nprev + 1, 0); L.prog_fallback.assign((size_t)nc + 1, 0); L.dissolved.assign((size_t)nprev + 1, 0);
    std::vector<long long> carriers(ps.size() + 1), count((size_t)ntable + 1); std::vector<long> work(ps.size() + 1);
    hbt_history_carrier_counts(ridx.data(), (long)ridx.size(), ntable, count.data(), carriers.data());
    L.status = hbt_descendant_links_ext(hp, ps.data(), pr.data(), cs.data(), cr.data(), carriers.data(), ms.data(), pr.data(), cr.data(), (long)ps.size(), nprev, nc,
                                        L.desc.data(), L.first_desc.data(), L.next_prog.data(), L.prog.data(), L.first_prog.data(), L.next_desc.data(),
                                        L.desc_fallback.data(), L.prog_fallback.data(), work.data());
    for(long long q = 0; q < nprev; q++) {L.dissolved[q] = (L.desc[q] == HBT_NONE);}
}

#endif
