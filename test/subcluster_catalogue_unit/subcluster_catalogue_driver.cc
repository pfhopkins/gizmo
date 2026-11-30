/* Standalone SUBCLUSTER run on host member lists: searches every host, tracks the previous catalogue's clusters,
   writes subcluster_tab_NNN.hdf5, reads it back and compares (round trip).
   Input (binary, little endian):
     int64 nhost; double G, fac_vel_to_phys, fac_hubbleflow, fac_comov_to_phys, box, pc, time, redshift;
     per host: int64 subhalo_nr (-1: the group's particles bound to no subhalo), group_nr, n; uint64 mostbound_key
               (ID * 2^32 + child); double centre[3];
               double pos[3n], vel[3n], mass[n], h[n], utherm[n]; int64 type[n]; uint64 key[n]; double age[n], metallicity[n]
     pc = one parsec in the file's physical length unit (comoving unit times fac_comov_to_phys); stars are type 4, gas type 0.
   Usage: subcluster_catalogue_driver <hosts.bin> <out.hdf5> <previous.hdf5 | none> [link_pc min_stars track_previous]
   Prints one line per cluster from the file as read back. Exit 0 only if the file was written and the round trip is identical. */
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
#include "structure/subcluster/subcluster_io.h"

struct Host {long long sub, group; long first, n; uint64_t mostbound; double centre[3]; std::vector<long> stars, gas, all;};

template <typename T> static int rd(FILE *f, std::vector<T> &v, size_t first, size_t n) {return fread(v.data() + first, sizeof(T), n, f) == n;}

int main(int argc, char **argv)
{
    if(argc != 4 && argc != 7) {fprintf(stderr, "usage: %s <hosts.bin> <out.hdf5> <previous.hdf5 | none> [link_pc min_stars track_previous]\n", argv[0]); return 2;}
    FILE *fi = fopen(argv[1], "rb");
    if(!fi) {fprintf(stderr, "cannot open %s\n", argv[1]); return 2;}
    int64_t nhost; double hd[8];
    if(fread(&nhost, 8, 1, fi) != 1 || fread(hd, 8, 8, fi) != 8 || nhost < 0) {fprintf(stderr, "short header\n"); return 2;}
    hbt_unbind_params up = hbt_unbind_params_default();
    up.G = hd[0]; up.fac_vel_to_phys = hd[1]; up.fac_hubbleflow = hd[2]; up.fac_comov_to_phys = hd[3]; up.box = hd[4];
    const double pc = hd[5], a = up.fac_comov_to_phys;
    subcluster_params sp = subcluster_params_default(pc); sp.search_per_host = 1;   /* this driver searches the hosts it is given one by one */
    if(argc == 7) {sp.link_length = atof(argv[4]) * pc; sp.gas_attach_length = sp.link_length; sp.min_stars = atol(argv[5]); sp.min_host_stars = sp.min_stars; sp.track_previous = atoi(argv[6]);}
    const hbt_tree_params tp = hbt_tree_params_default(); const hbt_history_params hp = hbt_history_params_default();
    /* all hosts into one particle set */
    std::vector<double> pos, vel, mass, h, u, age, met; std::vector<int64_t> type; std::vector<uint64_t> key; std::vector<Host> hosts(nhost);
    for(int64_t ih = 0; ih < nhost; ih++)
    {
        Host &H = hosts[ih]; int64_t w[3];
        if(fread(w, 8, 3, fi) != 3 || fread(&H.mostbound, 8, 1, fi) != 1 || fread(H.centre, 8, 3, fi) != 3 || w[2] < 0) {fprintf(stderr, "short host header %lld\n", (long long)ih); return 2;}
        H.sub = w[0]; H.group = w[1]; H.n = (long)w[2]; H.first = (long)mass.size();
        const size_t f0 = H.first, n = H.n;
        pos.resize(3 * (f0 + n)); vel.resize(3 * (f0 + n)); mass.resize(f0 + n); h.resize(f0 + n); u.resize(f0 + n); type.resize(f0 + n); key.resize(f0 + n); age.resize(f0 + n); met.resize(f0 + n);
        if(!rd(fi, pos, 3 * f0, 3 * n) || !rd(fi, vel, 3 * f0, 3 * n) || !rd(fi, mass, f0, n) || !rd(fi, h, f0, n) || !rd(fi, u, f0, n) || !rd(fi, type, f0, n) || !rd(fi, key, f0, n) ||
           !rd(fi, age, f0, n) || !rd(fi, met, f0, n)) {fprintf(stderr, "short host %lld\n", (long long)ih); return 2;}
        for(long i = H.first; i < H.first + H.n; i++) {H.all.push_back(i); if(type[i] == 4) {H.stars.push_back(i);} else if(type[i] == 0) {H.gas.push_back(i);}}
    }
    fclose(fi);
    const long npart = (long)mass.size();
    hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data();
    const hbt_gizmo_pair_potential phi;
    /* search */
    subcluster_catalogue cat;
    for(int64_t ih = 0; ih < nhost; ih++)
    {
        const Host &H = hosts[ih];
        if(subcluster_search(sp, up, tp, q, H.stars.data(), (long)H.stars.size(), H.gas.data(), (long)H.gas.size(), phi, (long)ih, cat) < 0) {fprintf(stderr, "host %lld: search failed (%d)\n", (long long)ih, cat.status); return 3;}
    }
    /* tracking */
    subcluster_track_result tr; subcluster_file prev; long long nprev = 0;
    const int have_prev = (strcmp(argv[3], "none") != 0);
    std::vector<hbt_key_t> pkey(npart);
    for(long i = 0; i < npart; i++) {pkey[i] = hbt_key_unpack64(key[i]);}
    {
        std::vector<hbt_key_t> tk; std::vector<long long> tsub, trank;
        if(have_prev)
        {
            if(subcluster_read(argv[3], prev) != 0) {fprintf(stderr, "cannot read previous catalogue %s\n", argv[3]); return 2;}
            nprev = (long long)prev.len.size();
            for(long long c = 0; c < nprev; c++) {for(long long j = 0; j < prev.len[c]; j++) {tk.push_back(hbt_key_make(prev.id[prev.offset[c] + j], prev.child[prev.offset[c] + j])); tsub.push_back(c); trank.push_back(j);}}
            std::vector<long> work(tk.size() + 1);
            if(hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data()) != 0) {fprintf(stderr, "previous catalogue has a member key twice\n"); return 2;}
        }
        std::vector<std::vector<long> > hs(nhost), hg(nhost);
        for(int64_t ih = 0; ih < nhost; ih++) {hs[ih] = hosts[ih].stars; hg[ih] = hosts[ih].gas;}
        subcluster_track(sp, up, tp, hp, q, pkey.data(), npart, hs, hg, tk.data(), tsub.data(), trank.data(), (long)tk.size(), nprev, phi, cat, tr);
        if(tr.status != 0) {fprintf(stderr, "tracking: inconsistent previous table\n"); return 3;}
    }
    /* file contents */
    subcluster_stats sa, sm;
    subcluster_member_stats(cat, mass.data(), age.data(), sa); subcluster_member_stats(cat, mass.data(), met.data(), sm);
    subcluster_file f;
    f.time = hd[6]; f.redshift = hd[7]; f.boxsize = up.box; f.nhost_searched = cat.nhost_searched; f.nhost_skipped = cat.nhost_skipped; f.ncandidate = cat.ncandidate; f.ndissolved = cat.ndissolved;
    f.ninvalid = cat.ninvalid; f.nprevious = nprev; f.nrecovered = tr.nrecovered; f.previous = have_prev ? argv[3] : "";
    f.params = subcluster_param_list(sp, up, tp, hp);
    std::vector<long> member_pos(npart, -1);
    for(size_t j = 0; j < cat.member.size(); j++)
    {
        if(member_pos[cat.member[j]] >= 0) {fprintf(stderr, "a star is in two clusters\n"); return 3;}
        member_pos[cat.member[j]] = (long)j; f.id.push_back(pkey[cat.member[j]].id); f.child.push_back(pkey[cat.member[j]].child);
    }
    for(long c = 0; c < cat.ncluster(); c++)
    {
        const Host &H = hosts[cat.host[c]];
        double R2 = 0;
        for(int k = 0; k < 3; k++) {const double dx = hbt_nearest(cat.pos[3 * c + k] - H.centre[k], up.box); R2 += dx * dx;}
        const double R = sqrt(R2);
        const double menc = subcluster_enclosed_mass(q, H.all.data(), (long)H.all.size(), H.centre, up.box, R)
                          - subcluster_enclosed_mass(q, cat.member.data() + cat.member_offset[c], cat.member_end(c) - cat.member_offset[c], H.centre, up.box, R);
        f.len.push_back(cat.nstar[c]); f.offset.push_back(cat.member_offset[c]); f.nmult.push_back(cat.nmultiple[c]); f.host_sub.push_back(H.sub); f.host_group.push_back(H.group);
        f.prev_nr.push_back(tr.prev_nr[c]); f.tracked.push_back(tr.tracked[c]);
        f.mass.push_back(cat.mass[c]); f.rhalf.push_back(cat.rhalf[c] / a); f.sigma.push_back(cat.sigma[c]);
        f.rjacobi.push_back(subcluster_jacobi_radius(cat.mass[c], R, menc, sp.jacobi_factor)); f.hostdist.push_back(R); f.gasmass.push_back(cat.gas_mass[c]);
        f.age_mean.push_back(sa.mean[c]); f.age_std.push_back(sa.std[c]); f.age_min.push_back(sa.min[c]); f.age_max.push_back(sa.max[c]);
        f.met_mean.push_back(sm.mean[c]); f.met_std.push_back(sm.std[c]); f.met_min.push_back(sm.min[c]); f.met_max.push_back(sm.max[c]);
        for(int k = 0; k < 3; k++) {f.pos.push_back(cat.pos[3 * c + k]); f.vel.push_back(up.fac_vel_to_phys * cat.vel[3 * c + k]);}
        const hbt_key_t mb = pkey[cat.member[cat.member_offset[c]]], hm = hbt_key_unpack64(H.mostbound);
        f.mostbound.push_back(mb.id); f.mostbound.push_back(mb.child); f.host_mostbound.push_back(hm.id); f.host_mostbound.push_back(hm.child);
    }
    for(size_t r = 0; r < cat.mult_a.size(); r++)
    {
        f.mcl.push_back(cat.mult_cluster[r]); f.ma.push_back(cat.mult_a[r] >= 0 ? member_pos[cat.mult_a[r]] : cat.mult_a[r]); f.mb.push_back(cat.mult_b[r] >= 0 ? member_pos[cat.mult_b[r]] : cat.mult_b[r]);
        f.msma.push_back(cat.mult_sma[r] / a); f.mecc.push_back(cat.mult_ecc[r]); f.me.push_back(cat.mult_ebind[r]);
    }
    if(subcluster_write(argv[2], f) != 0) {fprintf(stderr, "cannot write %s\n", argv[2]); return 3;}
    subcluster_file g;
    const int rbad = subcluster_read(argv[2], g), ndiff = rbad ? -1 : subcluster_file_differences(f, g);
    printf("hosts %lld searched %lld skipped %lld fof_groups %ld candidates %lld dissolved %lld invalid %lld clusters %lld members %lld multiples %lld previous %lld matched_stars %ld tried %ld recovered %lld lost %ld\n",
           (long long)nhost, g.nhost_searched, g.nhost_skipped, cat.nfof, g.ncandidate, g.ndissolved, g.ninvalid, (long long)g.len.size(), (long long)g.id.size(), (long long)g.mcl.size(), g.nprevious,
           tr.nmatched, tr.ntried, g.nrecovered, (long)std::count(tr.desc.begin(), tr.desc.end(), HBT_NONE));
    for(size_t c = 0; c < g.len.size(); c++)
    {
        printf("C %zu len %lld mass %.10g rhalf_phys %.10g sigma %.10g rjacobi_phys %.10g hostdist_phys %.10g gas %.10g age %.10g %.10g %.10g %.10g met %.10g %.10g hostsub %lld hostgroup %lld prev %lld tracked %lld\n",
               c, g.len[c], g.mass[c], g.rhalf[c] * a, g.sigma[c], g.rjacobi[c] * a, g.hostdist[c] * a, g.gasmass[c], g.age_mean[c], g.age_std[c], g.age_min[c], g.age_max[c], g.met_mean[c], g.met_std[c],
               g.host_sub[c], g.host_group[c], g.prev_nr[c], g.tracked[c]);
    }
    for(long long p = 0; p < nprev; p++) {printf("P %lld len %lld desc %lld\n", p, prev.len[p], tr.desc[p]);}
    printf("ROUNDTRIP %s (%d differences)\n", ndiff == 0 ? "ok" : "FAILED", ndiff);
    return ndiff == 0 ? 0 : 4;
}
