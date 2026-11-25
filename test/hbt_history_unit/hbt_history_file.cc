/* Descendant / progenitor links between two catalogues given as member lists, through hbt_history_core.h. Used for the
   GADGET-4 reference comparison (T-D3).
   Input : int64 nprev_obj, ncurr_obj, nprev_mem, ncurr_mem; then for the previous and for the current catalogue:
           uint64 key[n] (ID * 2^32 + child), int64 object[n], int64 rank[n], int64 type[n].
   Output: int64 nprev_obj, ncurr_obj, ncurr_mem, matched exactly, matched by lineage, tracked previous members with
           more than one current carrier, lineage flag, 0; int64 desc, first_desc, next_prog [nprev_obj];
           int64 prog, first_prog, next_desc [ncurr_obj].
   Usage : hbt_history_file <in> <out> <lineage 0|1> [ntrack exponent] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <vector>
#include "structure/hbt/hbt_history_core.h"

typedef long long ll;
struct Cat {std::vector<hbt_key_t> key; std::vector<ll> obj, rank;};

static int read_cat(FILE *f, int64_t n, Cat *c)
{
    std::vector<uint64_t> k(n); std::vector<int64_t> a(n);
    c->key.resize(n); c->obj.resize(n); c->rank.resize(n);
    if(fread(k.data(), 8, n, f) != (size_t)n) {return 0;}
    for(int64_t i = 0; i < n; i++) {c->key[i] = hbt_key_unpack64(k[i]);}
    if(fread(a.data(), 8, n, f) != (size_t)n) {return 0;}
    for(int64_t i = 0; i < n; i++) {c->obj[i] = a[i];}
    if(fread(a.data(), 8, n, f) != (size_t)n) {return 0;}
    for(int64_t i = 0; i < n; i++) {c->rank[i] = a[i];}
    if(fread(a.data(), 8, n, f) != (size_t)n) {return 0;}   /* type: not used */
    return 1;
}

int main(int argc, char **argv)
{
    if(argc != 4 && argc != 6) {fprintf(stderr, "usage: %s <in> <out> <lineage 0|1> [ntrack exponent]\n", argv[0]); return 2;}
    hbt_history_params par = hbt_history_params_default();
    par.lineage = atoi(argv[3]);
    if(argc == 6) {par.ntrack = atoi(argv[4]); par.exponent = atof(argv[5]);}
    FILE *fi = fopen(argv[1], "rb");
    if(!fi) {fprintf(stderr, "cannot open %s\n", argv[1]); return 2;}
    int64_t hd[4]; Cat prev, curr;
    if(fread(hd, 8, 4, fi) != 4 || !read_cat(fi, hd[2], &prev) || !read_cat(fi, hd[3], &curr)) {fprintf(stderr, "short file\n"); return 2;}
    fclose(fi);
    const long np = (long)hd[2], nc = (long)hd[3];
    for(long i = 0; i < np; i++) {if(prev.obj[i] < 0 || prev.obj[i] >= hd[0]) {fprintf(stderr, "previous object number out of range\n"); return 2;}}
    for(long i = 0; i < nc; i++) {if(curr.obj[i] < 0 || curr.obj[i] >= hd[1]) {fprintf(stderr, "current object number out of range\n"); return 2;}}
    std::vector<long> work(np > nc ? np : nc);
    const long ndup = hbt_history_build(prev.key.data(), prev.obj.data(), prev.rank.data(), np, work.data());
    if(ndup != 0) {fprintf(stderr, "%ld duplicate keys in the previous catalogue\n", ndup); return 2;}
    std::vector<ll> psub(nc), prank(nc); long nexact = 0, nlineage = 0;
    hbt_history_match(par, prev.key.data(), prev.obj.data(), prev.rank.data(), np, curr.key.data(), nc, psub.data(), prank.data(), &nexact, &nlineage);
    /* tracked previous members carried by more than one current particle */
    std::vector<int> carriers(np, 0); long nmulti = 0;
    for(long i = 0; i < nc; i++) {int exact; const long idx = hbt_history_lookup(prev.key.data(), np, curr.key[i], par.lineage, &exact); if(idx >= 0) {carriers[idx]++;}}
    for(long i = 0; i < np; i++) {if(carriers[i] > 1 && prev.rank[i] < par.ntrack) {nmulti++;}}
    /* rows of particles in an object at both times */
    std::vector<ll> ps, pr, cs, cr;
    for(long i = 0; i < nc; i++) {if(psub[i] != HBT_NONE) {ps.push_back(psub[i]); pr.push_back(prank[i]); cs.push_back(curr.obj[i]); cr.push_back(curr.rank[i]);}}
    std::vector<ll> desc(hd[0]), first_desc(hd[0]), next_prog(hd[0]), prog(hd[1]), first_prog(hd[1]), next_desc(hd[1]);
    work.resize(ps.size() + 1);
    hbt_descendant_links(par, ps.data(), pr.data(), cs.data(), cr.data(), (long)ps.size(), hd[0], hd[1], desc.data(), first_desc.data(), next_prog.data(),
                         prog.data(), first_prog.data(), next_desc.data(), work.data());
    FILE *fo = fopen(argv[2], "wb");
    if(!fo) {fprintf(stderr, "cannot open %s\n", argv[2]); return 2;}
    const int64_t out[8] = {hd[0], hd[1], hd[3], nexact, nlineage, nmulti, par.lineage, 0};
    fwrite(out, 8, 8, fo);
    fwrite(desc.data(), 8, hd[0], fo); fwrite(first_desc.data(), 8, hd[0], fo); fwrite(next_prog.data(), 8, hd[0], fo);
    fwrite(prog.data(), 8, hd[1], fo); fwrite(first_prog.data(), 8, hd[1], fo); fwrite(next_desc.data(), 8, hd[1], fo);
    if(fclose(fo) != 0) {fprintf(stderr, "write failed\n"); return 2;}
    long nd = 0; for(ll p = 0; p < hd[0]; p++) {if(desc[p] != HBT_NONE) {nd++;}}
    printf("previous %lld objects, current %lld; %ld of %ld current members matched exactly, %ld by lineage; %ld tracked members with several carriers; %ld with descendant\n",
           (ll)hd[0], (ll)hd[1], nexact, nc, nlineage, nmulti, nd);
    return 0;
}
