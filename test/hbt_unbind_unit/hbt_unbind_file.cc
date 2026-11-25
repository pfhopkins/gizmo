/* Runs hbt_unbind (direct sum, the run's cubic-spline pair potential) on particle sets read from a binary file and
   writes binding energies and bound flags. Used for the GADGET-4 reference comparison (T-U3).
   Input : int64 nset; double G, fac_vel_to_phys, fac_hubbleflow, fac_comov_to_phys, box; int64 min_len;
           per set: int64 n; double pos[3n], vel[3n], mass[n], h[n], utherm[n].
   Output: per set: int64 n, nbound, status; double energy[n]; int8 bound[n] (input order).
   Usage : hbt_unbind_file <in> <out> */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <vector>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"

static int rd(void *p, size_t size, size_t n, FILE *f) {return fread(p, size, n, f) == n;}

int main(int argc, char **argv)
{
    if(argc != 3) {fprintf(stderr, "usage: %s <in> <out>\n", argv[0]); return 2;}
    FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[2], "wb");
    if(!fi || !fo) {fprintf(stderr, "cannot open files\n"); return 2;}
    int64_t nset, min_len; double hd[5];
    if(!rd(&nset, 8, 1, fi) || !rd(hd, 8, 5, fi) || !rd(&min_len, 8, 1, fi)) {fprintf(stderr, "short header\n"); return 2;}
    hbt_unbind_params par = hbt_unbind_params_default();
    par.G = hd[0]; par.fac_vel_to_phys = hd[1]; par.fac_hubbleflow = hd[2]; par.fac_comov_to_phys = hd[3]; par.box = hd[4]; par.min_len = (long)min_len;
    for(int64_t s = 0; s < nset; s++)
    {
        int64_t n;
        if(!rd(&n, 8, 1, fi) || n < 0) {fprintf(stderr, "short file at set %lld\n", (long long)s); return 2;}
        std::vector<double> pos(3 * n), vel(3 * n), mass(n), h(n), u(n), pot(n), energy(n), work(n);
        if(!rd(pos.data(), 8, 3 * n, fi) || !rd(vel.data(), 8, 3 * n, fi) || !rd(mass.data(), 8, n, fi) || !rd(h.data(), 8, n, fi) || !rd(u.data(), 8, n, fi))
        {fprintf(stderr, "short file in set %lld\n", (long long)s); return 2;}
        hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data();
        hbt_direct_potential<hbt_gizmo_pair_potential> prov; prov.q = q; prov.box = par.box;
        std::vector<long> d(n), removed(n);
        for(int64_t i = 0; i < n; i++) {d[i] = (long)i;}
        hbt_unbind_info info;
        int64_t nb = hbt_unbind(par, q, prov, d.data(), (long)n, pot.data(), energy.data(), removed.data(), work.data(), &info);
        std::vector<int8_t> bound(n, 0);
        for(int64_t i = 0; i < nb; i++) {bound[d[i]] = 1;}
        int64_t st = info.status;
        fwrite(&n, 8, 1, fo); fwrite(&nb, 8, 1, fo); fwrite(&st, 8, 1, fo);
        fwrite(energy.data(), 8, n, fo); fwrite(bound.data(), 1, n, fo);
    }
    fclose(fi);
    if(fclose(fo) != 0) {fprintf(stderr, "write failed\n"); return 2;}
    return 0;
}
