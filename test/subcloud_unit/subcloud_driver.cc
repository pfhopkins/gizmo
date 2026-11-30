/* Standalone SUBCLOUD run: the pipeline of structure/subcloud/subcloud_run.h (the code GIZMO calls) on particles from a file.
   Input (binary, little endian):
     int64 n, nsub, ngroups;
     double G, fac_vel_to_phys, fac_hubbleflow, fac_comov_to_phys, box, pc, msun, time, redshift, xh;
     double par[13]: MinDensityNH, MinH2Fraction, MaxTemperature, LinkMode, LinkFactor, LinkMaxPc, LinkLengthPc, MinCells,
                     MinMassMsun, SearchWholeGroup, MinSharedFraction, Lineage, ClusterMinFraction;
     double pos[3n], vel[3n], mass[n], h[n], utherm[n], hsml[n], nh[n], fh2[n], temp[n], metal[n], birth[n];
     int64 type[n], group[n], sub[n], gen[n]; uint64 id[n], child[n];
     uint64 sub_mbid[nsub], sub_mbchild[nsub]; int64 group_firstsub[ngroups];
   pc, msun = one parsec, one solar mass in the file's physical units; gas is type 0, stars type 4.
   Usage: subcloud_driver <input.bin> <outdir> <num>     (outdir/groups_NNN must exist)
   Prints the summary; exit 0 only if the catalogue was written. */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/subcloud/subcloud_run.h"

template <typename T> static int rd(FILE *f, std::vector<T> &v, size_t n) {v.resize(n + 1); return fread(v.data(), sizeof(T), n, f) == n;}

int main(int argc, char **argv)
{
    if(argc != 4) {fprintf(stderr, "usage: %s <input.bin> <outdir> <num>\n", argv[0]); return 2;}
    FILE *fi = fopen(argv[1], "rb");
    if(!fi) {fprintf(stderr, "cannot open %s\n", argv[1]); return 2;}
    int64_t hd[3]; double hx[10], par[13];
    if(fread(hd, 8, 3, fi) != 3 || fread(hx, 8, 10, fi) != 10 || fread(par, 8, 13, fi) != 13 || hd[0] < 0 || hd[1] < 0 || hd[2] < 0) {fprintf(stderr, "short header\n"); return 2;}
    const size_t n = (size_t)hd[0], nsub = (size_t)hd[1], ng = (size_t)hd[2];
    hbt_unbind_params up = hbt_unbind_params_default();
    up.G = hx[0]; up.fac_vel_to_phys = hx[1]; up.fac_hubbleflow = hx[2]; up.fac_comov_to_phys = hx[3]; up.box = hx[4];
    const double pc = hx[5], msun = hx[6];
    subcloud_params sp = subcloud_params_default(pc, msun);
    sp.min_nh = par[0]; sp.min_fh2 = par[1]; sp.max_temp = par[2]; sp.link_mode = (int)par[3]; sp.link_factor = par[4]; sp.link_max = par[5] * pc; sp.link_length = par[6] * pc;
    sp.min_cells = (long)par[7]; sp.min_mass = par[8] * msun; sp.whole_group = (int)par[9]; sp.min_shared_fraction = par[10]; sp.lineage = (int)par[11]; sp.cluster_min_fraction = par[12];
    std::vector<double> pos, vel, mass, h, u, hsml, nh, fh2, temp, metal, birth; std::vector<int64_t> type, group, sub, gen, gfs; std::vector<uint64_t> id, child, mbid, mbchild;
    if(!rd(fi, pos, 3 * n) || !rd(fi, vel, 3 * n) || !rd(fi, mass, n) || !rd(fi, h, n) || !rd(fi, u, n) || !rd(fi, hsml, n) || !rd(fi, nh, n) || !rd(fi, fh2, n) || !rd(fi, temp, n) || !rd(fi, metal, n) || !rd(fi, birth, n) ||
       !rd(fi, type, n) || !rd(fi, group, n) || !rd(fi, sub, n) || !rd(fi, gen, n) || !rd(fi, id, n) || !rd(fi, child, n) || !rd(fi, mbid, nsub) || !rd(fi, mbchild, nsub) || !rd(fi, gfs, ng))
    {fprintf(stderr, "short file\n"); return 2;}
    fclose(fi);
    std::vector<int> itype(n + 1); std::vector<hbt_key_t> key(n + 1); std::vector<long long> lgroup(n + 1), lsub(n + 1), lgen(n + 1), lgfs(ng + 1); std::vector<unsigned long long> lmb(nsub + 1), lmc(nsub + 1);
    for(size_t i = 0; i < n; i++) {itype[i] = (int)type[i]; key[i] = hbt_key_make(id[i], child[i]); lgroup[i] = group[i]; lsub[i] = sub[i]; lgen[i] = gen[i];}
    for(size_t s = 0; s < nsub; s++) {lmb[s] = mbid[s]; lmc[s] = mbchild[s];}
    for(size_t g = 0; g < ng; g++) {lgfs[g] = gfs[g];}
    subcloud_input in;
    in.n = (long)n; in.type = itype.data(); in.key = key.data(); in.gen = lgen.data(); in.group = lgroup.data(); in.sub = lsub.data(); in.birth = birth.data();
    in.cells.q.pos = pos.data(); in.cells.q.vel = vel.data(); in.cells.q.mass = mass.data(); in.cells.q.h = h.data(); in.cells.q.utherm = u.data();
    in.cells.hsml = hsml.data(); in.cells.nh = nh.data(); in.cells.fh2 = fh2.data(); in.cells.temp = temp.data(); in.cells.metal = metal.data();
    in.nsub = (long long)nsub; in.ngroups = (long long)ng; in.sub_mbid = lmb.data(); in.sub_mbchild = lmc.data(); in.group_firstsub = lgfs.data();
    in.time = hx[7]; in.redshift = hx[8]; in.boxsize = up.box; in.xh = hx[9];
    const hbt_tree_params tp = hbt_tree_params_default(); const hbt_gizmo_pair_potential phi{};
    subcloud_summary s;
    const int rc = subcloud_run(sp, up, tp, phi, in, argv[2], atoi(argv[3]), s);
    if(s.log.size() > 0) {printf("WARNING: %s", s.log.c_str());}
    printf("subcloud_driver: exit %d; %lld clouds, %lld cells, mass %g (smallest %g, largest %g), %lld bound; selected %lld; sets %lld (skipped %lld, failed %lld); stars inside %lld, clusters inside %lld; previous %d with %lld clouds: %lld with descendant, %lld current with progenitor; own key %lld, ancestor %lld\n",
           rc, s.nclouds, s.nmembers, s.mclouds, s.mmin, s.mmax, s.nbound, s.nselected, s.nsets, s.nskipped, s.nfailed, s.nstars, s.nclusters_in, s.prevnum, s.nprev, s.nwithdesc, s.nwithprog, s.nexact, s.nlineage);
    return rc;
}
