/* SUBCLUSTER search of one host read from a binary file; writes the cluster list as text. Used for runs on host member
   lists taken from reference catalogues (T-S8).
   Input : int64 n; double G, fac_vel_to_phys, fac_hubbleflow, fac_comov_to_phys, box, pc, centre[3];
           double pos[3n], vel[3n], mass[n], h[n], utherm[n]; int64 type[n]   (stars: type 4, gas: type 0)
           pc = one parsec in the file's physical length unit (comoving unit times fac_comov_to_phys).
   Output: "# ..." header lines, then per cluster:
           id nstar mass x y z vx vy vz rhalf sigma gas_mass R_host M_host(<R) r_jacobi nmultiple
           (x y z comoving and vx vy vz code units as in the input; rhalf, R_host, r_jacobi physical; sigma physical 3D;
            M_host(<R) without the cluster's own stars; r_jacobi 0 = undefined, cluster at the host centre)
           then "M cluster a b sma ecc ebind" per multiple, then "S cluster particle" per member if members = 1.
   Usage : subcluster_file <in> <out> <link_pc> <min_stars> <find_multiples> <isolation> <gas 0|1> <attach_pc> <members 0|1> */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <vector>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/subcluster/subcluster_search.h"

int main(int argc, char **argv)
{
    if(argc != 10) {fprintf(stderr, "usage: %s <in> <out> <link_pc> <min_stars> <find_multiples> <isolation> <gas 0|1> <attach_pc> <members 0|1>\n", argv[0]); return 2;}
    FILE *fi = fopen(argv[1], "rb");
    if(!fi) {fprintf(stderr, "cannot open %s\n", argv[1]); return 2;}
    int64_t n; double hd[9];
    if(fread(&n, 8, 1, fi) != 1 || fread(hd, 8, 9, fi) != 9 || n < 0) {fprintf(stderr, "short header\n"); return 2;}
    std::vector<double> pos(3 * n), vel(3 * n), mass(n), h(n), u(n); std::vector<int64_t> type(n);
    if(fread(pos.data(), 8, 3 * n, fi) != (size_t)(3 * n) || fread(vel.data(), 8, 3 * n, fi) != (size_t)(3 * n) || fread(mass.data(), 8, n, fi) != (size_t)n ||
       fread(h.data(), 8, n, fi) != (size_t)n || fread(u.data(), 8, n, fi) != (size_t)n || fread(type.data(), 8, n, fi) != (size_t)n) {fprintf(stderr, "short file\n"); return 2;}
    fclose(fi);
    hbt_unbind_params up = hbt_unbind_params_default();
    up.G = hd[0]; up.fac_vel_to_phys = hd[1]; up.fac_hubbleflow = hd[2]; up.fac_comov_to_phys = hd[3]; up.box = hd[4];
    const double pc = hd[5], *centre = hd + 6;
    subcluster_params sp = subcluster_params_default(pc); sp.search_per_host = 1;   /* this driver searches the hosts it is given one by one */
    sp.link_length = atof(argv[3]) * pc; sp.min_stars = atol(argv[4]); sp.find_multiples = atoi(argv[5]); sp.multiple_isolation = atof(argv[6]);
    sp.gas_in_binding_energy = atoi(argv[7]); sp.gas_attach_length = atof(argv[8]) * pc;
    sp.min_host_stars = sp.min_stars;
    const int members = atoi(argv[9]);
    std::vector<long> stars, gas, all(n);
    for(int64_t i = 0; i < n; i++) {all[i] = (long)i; if(type[i] == 4) {stars.push_back((long)i);} else if(type[i] == 0) {gas.push_back((long)i);}}
    hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data();
    subcluster_catalogue cat;
    subcluster_search(sp, up, hbt_tree_params_default(), q, stars.data(), (long)stars.size(), gas.data(), (long)gas.size(), hbt_gizmo_pair_potential(), 0, cat);
    FILE *fo = fopen(argv[2], "w");
    if(!fo) {fprintf(stderr, "cannot open %s\n", argv[2]); return 2;}
    fprintf(fo, "# link_pc %s min_stars %ld find_multiples %d isolation %g gas %d attach_pc %s\n", argv[3], sp.min_stars, sp.find_multiples, sp.multiple_isolation, sp.gas_in_binding_energy, argv[8]);
    fprintf(fo, "# stars %ld gas %ld particles %lld status %d fof_groups %ld candidates %ld dissolved %ld invalid %ld clusters %ld\n", (long)stars.size(), (long)gas.size(), (long long)n,
            cat.status, cat.nfof, cat.ncandidate, cat.ndissolved, cat.ninvalid, cat.ncluster());
    for(long c = 0; c < cat.ncluster(); c++)
    {
        double R2 = 0;
        for(int k = 0; k < 3; k++) {const double dx = hbt_nearest(cat.pos[3 * c + k] - centre[k], up.box); R2 += dx * dx;}
        /* host mass inside R without the cluster's own stars */
        const long mend = (c + 1 < cat.ncluster()) ? cat.member_offset[c + 1] : (long)cat.member.size();
        const double R = sqrt(R2), Rp = R * up.fac_comov_to_phys;
        const double menc = subcluster_enclosed_mass(q, all.data(), (long)n, centre, up.box, R)
                          - subcluster_enclosed_mass(q, cat.member.data() + cat.member_offset[c], mend - cat.member_offset[c], centre, up.box, R);
        fprintf(fo, "%ld %ld %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %.10g %ld\n", c, cat.nstar[c], cat.mass[c], cat.pos[3 * c], cat.pos[3 * c + 1], cat.pos[3 * c + 2],
                cat.vel[3 * c], cat.vel[3 * c + 1], cat.vel[3 * c + 2], cat.rhalf[c], cat.sigma[c], cat.gas_mass[c], Rp, menc, subcluster_jacobi_radius(cat.mass[c], Rp, menc, sp.jacobi_factor), cat.nmultiple[c]);
    }
    for(size_t r = 0; r < cat.mult_a.size(); r++) {fprintf(fo, "M %ld %ld %ld %.10g %.10g %.10g\n", cat.mult_cluster[r], cat.mult_a[r], cat.mult_b[r], cat.mult_sma[r], cat.mult_ecc[r], cat.mult_ebind[r]);}
    if(members)
    {
        for(long c = 0; c < cat.ncluster(); c++)
        {
            const long end = (c + 1 < cat.ncluster()) ? cat.member_offset[c + 1] : (long)cat.member.size();
            for(long j = cat.member_offset[c]; j < end; j++) {fprintf(fo, "S %ld %ld\n", c, cat.member[j]);}
        }
    }
    if(fclose(fo) != 0) {fprintf(stderr, "write failed\n"); return 2;}
    return cat.status ? 3 : 0;
}
