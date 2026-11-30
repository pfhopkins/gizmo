/* SUBFIND-HBT group processing (structure/hbt/hbt_group_core.h) on groups read from a binary file. Used for the
   GADGET-4 reference comparison without GIZMO (T-G2).
   Input : int64 ngroup; double G, fac_vel_to_phys, fac_hubbleflow, fac_comov_to_phys, box; int64 min_len;
           per group: int64 n; double pos[3n], vel[3n], mass[n], h[n], utherm[n]; int64 type[n], prev_sub[n] (-1: none), prev_size[n].
   Output: per group: int64 n, nsub; int64 sub[n] (rank in the group, -1: none); double energy[n];
           per subhalo: int64 len, prev_nr, from_pool, mostbound (member position); double mass, pos[3], halfmassrad.
   Usage : hbt_group_file <in> <out> [background_by_prevlen] */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <vector>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/hbt/hbt_group_core.h"

template <typename T> static int rd(FILE *f, std::vector<T> &v) {return fread(v.data(), sizeof(T), v.size(), f) == v.size();}

int main(int argc, char **argv)
{
    if(argc != 3 && argc != 4) {fprintf(stderr, "usage: %s <in> <out> [background_by_prevlen]\n", argv[0]); return 2;}
    FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[2], "wb");
    if(!fi || !fo) {fprintf(stderr, "cannot open files\n"); return 2;}
    int64_t ngroup, min_len; double hd[5];
    if(fread(&ngroup, 8, 1, fi) != 1 || fread(hd, 8, 5, fi) != 5 || fread(&min_len, 8, 1, fi) != 1) {fprintf(stderr, "short header\n"); return 2;}
    hbt_unbind_params up = hbt_unbind_params_default();
    up.G = hd[0]; up.fac_vel_to_phys = hd[1]; up.fac_hubbleflow = hd[2]; up.fac_comov_to_phys = hd[3]; up.box = hd[4];
    hbt_group_params gp = hbt_group_params_default(); gp.min_len = (long)min_len;
    if(argc == 4) {gp.background_by_prevlen = atoi(argv[3]);}
    const hbt_tree_params tp = hbt_tree_params_default();
    for(int64_t g = 0; g < ngroup; g++)
    {
        int64_t n;
        if(fread(&n, 8, 1, fi) != 1 || n < 0) {fprintf(stderr, "short file at group %lld\n", (long long)g); return 2;}
        std::vector<double> pos(3 * n), vel(3 * n), mass(n), h(n), u(n); std::vector<int64_t> type(n), psub(n), psize(n);
        if(!rd(fi, pos) || !rd(fi, vel) || !rd(fi, mass) || !rd(fi, h) || !rd(fi, u) || !rd(fi, type) || !rd(fi, psub) || !rd(fi, psize)) {fprintf(stderr, "short group %lld\n", (long long)g); return 2;}
        hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data();
        std::vector<long> idx(n); std::vector<long long> ps(n), pz(n); std::vector<int> ty(n);
        for(int64_t i = 0; i < n; i++) {idx[i] = (long)i; ps[i] = (psub[i] < 0) ? HBT_NONE : (long long)psub[i]; pz[i] = psize[i]; ty[i] = (int)type[i];}
        hbt_group_result r; const time_t t0 = time(NULL);
        hbt_process_group(gp, up, tp, q, idx.data(), (long)n, ps.data(), pz.data(), hbt_gizmo_pair_potential(), (long)n, r);
        if(n >= 100000) {printf("group %lld: %lld particles, %ld subhaloes (candidates %ld, short %ld, lost %ld, failed %ld), %ld s\n", (long long)g, (long long)n, r.nsub(), r.ncand, r.ncand_short, r.ncand_lost, r.nfail, (long)(time(NULL) - t0));}
        const int64_t ns = r.nsub();
        std::vector<int64_t> sub(n); for(int64_t i = 0; i < n; i++) {sub[i] = r.sub[i];}
        size_t nw = fwrite(&n, 8, 1, fo) + fwrite(&ns, 8, 1, fo) + fwrite(sub.data(), 8, n, fo) + fwrite(r.energy.data(), 8, n, fo);
        for(int64_t s = 0; s < ns; s++)
        {
            hbt_subhalo_props p;
            hbt_subhalo_properties(up, q, idx.data(), ty.data(), r.order.data() + r.first[s], r.len[s], r.pot.data(), r.energy.data(), p);
            const int64_t w[4] = {r.len[s], r.prev_nr[s], r.from_pool[s], p.mostbound}; const double x[5] = {p.mass, p.pos[0], p.pos[1], p.pos[2], p.halfmassrad};
            nw += fwrite(w, 8, 4, fo) + fwrite(x, 8, 5, fo);
        }
        if(nw != (size_t)(2 + 2 * n + 9 * ns)) {fprintf(stderr, "write failed in group %lld\n", (long long)g); return 2;}
    }
    fclose(fi);
    if(fclose(fo) != 0) {fprintf(stderr, "write failed\n"); return 2;}
    return 0;
}
