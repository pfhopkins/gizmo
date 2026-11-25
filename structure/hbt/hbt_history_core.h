#ifndef HBT_HISTORY_CORE_H
#define HBT_HISTORY_CORE_H
/* History between two catalogues, for SUBFIND-HBT and SUBCLUSTER and their merger trees.
   (1) Table of the previous catalogue's members: key -> (object number, rank in the object), sorted by key. A current
       particle is looked up by its key or, with the lineage rule, by its nearest ancestor (a split child or a spawned
       star counts for its parent's object and rank; structure/hbt/hbt_key.h).
   (2) Descendant and progenitor links after GADGET-4 mergertree/descendant.cc, from rows (previous object, previous
       rank, current object, current rank), one per current particle that is in an object at both times:
       descendant of a previous object = current object with the largest sum of weights 1/(1 + rank_prev^exponent)
       over rows with rank_prev < ntrack; progenitor of a current object = the same with the current ranks. A zero
       score gives no link, equal scores the lower number. NextProg chains the previous objects with the same
       descendant in increasing number and FirstProg is the lowest of them; NextDesc / FirstDesc the same for current
       objects with the same progenitor.
       Difference from GADGET-4: the rows of a pair are added in rank order, so equal sets of ranks give equal scores.
   Which rank is passed (over all types of the object, or within the particle's type as GADGET-4's post-processing
   does) is the caller's choice.
   Device-safe: hbt_track_weight, hbt_history_lookup; hbt_history_match is a parallel_for with two count reductions.
   hbt_history_build and hbt_descendant_links sort on the host for now (Kokkos::sort later). No MPI, no GIZMO globals. */
#include <math.h>
#include <stdint.h>
#include <algorithm>
#include "hbt_key.h"

#define HBT_NONE (-1LL)

typedef struct
{
    int ntrack;      /* number of most-bound particles of an object that carry weight */
    double exponent; /* weight = 1 / (1 + rank^exponent) */
    int lineage;     /* 1: a key absent from the previous catalogue is looked up through its ancestors */
} hbt_history_params;

/* GADGET-4: NUM_MOST_BOUND_PARTICLES_USED_FOR_TRACKING 16 (mergertree.h:25), exponent 0.5 (descendant.cc:186) */
static inline hbt_history_params hbt_history_params_default(void) {hbt_history_params p; p.ntrack = 16; p.exponent = 0.5; p.lineage = 1; return p;}

KOKKOS_INLINE_FUNCTION double hbt_track_weight(long long rank, const hbt_history_params &par)
{
    return (rank >= 0 && rank < par.ntrack) ? 1. / (1. + pow((double)rank, par.exponent)) : 0.;
}

/* sorts the table (keys with their object number and rank) by key; work: room for n entries; returns the number of duplicate keys */
static inline long hbt_history_build(hbt_key_t *keys, long long *sub, long long *rank, long n, long *work)
{
    for(long i = 0; i < n; i++) {work[i] = i;}
    std::sort(work, work + n, [keys](long a, long b) {const int c = hbt_key_cmp(keys[a], keys[b]); return c ? (c < 0) : (a < b);});
    /* apply the permutation in place, cycle by cycle */
    for(long i = 0; i < n; i++)
    {
        if(work[i] < 0) {continue;}
        long j = i; const hbt_key_t k0 = keys[i]; const long long s0 = sub[i], r0 = rank[i];
        while(work[j] != i) {const long src = work[j]; keys[j] = keys[src]; sub[j] = sub[src]; rank[j] = rank[src]; work[j] = -1; j = src;}
        keys[j] = k0; sub[j] = s0; rank[j] = r0; work[j] = -1;
    }
    return hbt_count_adjacent_duplicates(keys, n);
}

/* table index of key k, or of its nearest ancestor with the lineage rule; -1 if none; *exact = 1 if k itself is in the table */
KOKKOS_INLINE_FUNCTION long hbt_history_lookup(const hbt_key_t *keys, long n, hbt_key_t k, int lineage, int *exact)
{
    long idx = hbt_key_find(keys, n, k);
    *exact = (idx >= 0);
    if(idx < 0 && lineage) {idx = hbt_key_find_lineage(keys, n, k);}
    return idx;
}

/* out_sub[i], out_rank[i] = previous object and rank of query[i], HBT_NONE if it has none */
static inline void hbt_history_match(const hbt_history_params &par, const hbt_key_t *keys, const long long *sub, const long long *rank, long n,
                                     const hbt_key_t *query, long nquery, long long *out_sub, long long *out_rank, long *nexact, long *nlineage)
{
    long ne = 0, nl = 0;
    for(long i = 0; i < nquery; i++)
    {
        int exact; const long idx = hbt_history_lookup(keys, n, query[i], par.lineage, &exact);
        out_sub[i] = (idx >= 0) ? sub[idx] : HBT_NONE; out_rank[i] = (idx >= 0) ? rank[idx] : HBT_NONE;
        if(idx >= 0) {if(exact) {ne++;} else {nl++;}}
    }
    *nexact = ne; *nlineage = nl;
}

/* best[a] = object b with the largest score sum over the rows (a, b), rows given through ord sorted by (a, b, rank) */
static inline void hbt_max_score_partner(const hbt_history_params &par, const long long *a, const long long *b, const long long *rank, const long *ord, long n,
                                         long long na, long long *best)
{
    for(long long i = 0; i < na; i++) {best[i] = HBT_NONE;}
    double best_score = 0;
    long i = 0;
    while(i < n)
    {
        const long long ai = a[ord[i]], bi = b[ord[i]];
        if(i == 0 || a[ord[i - 1]] != ai) {best_score = 0;}
        double score = 0;
        while(i < n && a[ord[i]] == ai && b[ord[i]] == bi) {score += hbt_track_weight(rank[ord[i]], par); i++;}
        if(score > best_score) {best_score = score; best[ai] = bi;}
    }
}

/* Links between nprev previous and ncurr current objects from n rows; all rows need valid object numbers.
   Outputs (HBT_NONE where empty): desc, first_desc, next_prog per previous object; prog, first_prog, next_desc per
   current object. work: room for n entries. */
static inline void hbt_descendant_links(const hbt_history_params &par, const long long *prev_sub, const long long *prev_rank, const long long *curr_sub,
                                        const long long *curr_rank, long n, long long nprev, long long ncurr, long long *desc, long long *first_desc,
                                        long long *next_prog, long long *prog, long long *first_prog, long long *next_desc, long *work)
{
    for(long i = 0; i < n; i++) {work[i] = i;}
    std::sort(work, work + n, [=](long x, long y) {
        if(prev_sub[x] != prev_sub[y]) {return prev_sub[x] < prev_sub[y];}
        if(curr_sub[x] != curr_sub[y]) {return curr_sub[x] < curr_sub[y];}
        if(prev_rank[x] != prev_rank[y]) {return prev_rank[x] < prev_rank[y];}
        return x < y;});
    hbt_max_score_partner(par, prev_sub, curr_sub, prev_rank, work, n, nprev, desc);
    std::sort(work, work + n, [=](long x, long y) {
        if(curr_sub[x] != curr_sub[y]) {return curr_sub[x] < curr_sub[y];}
        if(prev_sub[x] != prev_sub[y]) {return prev_sub[x] < prev_sub[y];}
        if(curr_rank[x] != curr_rank[y]) {return curr_rank[x] < curr_rank[y];}
        return x < y;});
    hbt_max_score_partner(par, curr_sub, prev_sub, curr_rank, work, n, ncurr, prog);
    /* chains in increasing number: walking down, each object becomes the head of its partner's list */
    for(long long c = 0; c < ncurr; c++) {first_prog[c] = HBT_NONE; next_desc[c] = HBT_NONE;}
    for(long long p = 0; p < nprev; p++) {first_desc[p] = HBT_NONE; next_prog[p] = HBT_NONE;}
    for(long long p = nprev - 1; p >= 0; p--) {if(desc[p] != HBT_NONE) {next_prog[p] = first_prog[desc[p]]; first_prog[desc[p]] = p;}}
    for(long long c = ncurr - 1; c >= 0; c--) {if(prog[c] != HBT_NONE) {next_desc[c] = first_desc[prog[c]]; first_desc[prog[c]] = c;}}
}

#endif
