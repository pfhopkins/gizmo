/* SUBCLUSTER inside GIZMO: star clusters in every FOF group, right after SUBFIND_HBT, written to
   groups_NNN/subcluster_tab_NNN.hdf5 (structure/subcluster/subcluster_io.h) with references into fof_subhalo_tab_NNN.hdf5.
   Search: all stars of a FOF group at once (the group's gas adds to the potential); the subhalo finder cuts through dense
   young clusters, so a search host by host would split them. Host of a cluster: the subhalo holding most of its member
   mass, or -1 if the largest share is bound to no subhalo (subcluster_majority_host). A cluster whose core is a subhalo of
   its own has that subhalo as host (distance 0, no Jacobi radius): open point STL-375. Groups below SUBCLUSTER_MIN_HOST_STARS
   stars are not searched. SUBCLUSTER_SEARCH_PER_HOST: every subhalo and every group's unbound stars by themselves.
   Runs on task 0 on the group members SUBFIND_HBT gathered there (stars are few; the kernels are those a distributed
   version will call per task). Clusters of the previous catalogue on disk are tracked through their member keys
   (subcluster_track.h). Particle data are not changed.
   KETJU: the binding energy uses the force law of the run. Two stars of the same chain (KetjuChainID, on the fly and
   from the snapshot) interact unsoftened, as MSTAR integrates them, unless the run keeps the star softening inside
   chains (KetjuUseStarStarSoftening); every other pair, also two stars of different chains, is softened as in the
   tree. Bound isolated pairs are found first and enter the unbinding as their centre of mass, so the internal energy
   of a hard binary does not unbind it from the cluster. SUBCLUSTER_SOFTEN_KETJU_CHAIN_STARS: softened throughout.
   The subhalo finder's inputs are not changed by this.
   A previous catalogue that cannot be read is passed over with a warning; the run goes on without it. */
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"

#if defined(FOF) && defined(SUBFIND_HBT) && defined(SUBCLUSTER)
#include "../../mesh/kernel.h"
#include "../hbt/hbt_catalogue.h"
#include "../hbt/hbt_unbind_core.h"
#include "../hbt/hbt_kernel_gizmo.h"
#include "subcluster_io.h"
#include "subcluster_gizmo.h"

struct sc_unit {long long sub, group; std::vector<long> stars, gas;};   /* one search: sub >= 0 a subhalo, -1 a group's unbound members, -2 a whole group */

void subcluster_gizmo(int num, const hbt_unbind_params &up, const hbt_member_t *M, long long nm, long long ngroups, const long long *gfirst, const long long *outorder,
                      long long nsub, const long long *sub_group, const long long *sub_first, const long long *sub_len, const double *sub_pos,
                      const unsigned long long *sub_mbid, const unsigned long long *sub_mbchild, const long long *gfirstsub, const long long *gnsub, const double *gpos)
{
    const double t0 = my_second(), a = up.fac_comov_to_phys, pc = 1. / UNIT_LENGTH_IN_PC;   /* one parsec in physical code length */
    subcluster_params sp = subcluster_params_default(pc);
    sp.link_length = (SUBCLUSTER_LINK_LENGTH_PC) * pc; sp.min_stars = SUBCLUSTER_MIN_STARS; sp.min_host_stars = SUBCLUSTER_MIN_HOST_STARS; sp.min_host_stellar_mass = SUBCLUSTER_MIN_HOST_STELLAR_MASS;
    sp.gas_attach_length = (SUBCLUSTER_GAS_ATTACH_PC) * pc; sp.multiple_isolation = SUBCLUSTER_MULTIPLE_ISOLATION; sp.jacobi_factor = SUBCLUSTER_JACOBI_FACTOR;
#ifdef SUBCLUSTER_NO_GAS_IN_BINDING_ENERGY
    sp.gas_in_binding_energy = 0;
#endif
#ifdef SUBCLUSTER_NO_MULTIPLES
    sp.find_multiples = 0;
#endif
#ifdef SUBCLUSTER_NO_TRACKING
    sp.track_previous = 0;
#endif
#ifdef SUBCLUSTER_SEARCH_PER_HOST
    sp.search_per_host = 1;
#endif
    hbt_tree_params tp = hbt_tree_params_default(); tp.theta = SUBFIND_HBT_TREE_THETA;
    hbt_history_params hp = hbt_history_params_default();
#ifdef SUBFIND_HBT_NO_LINEAGE
    hp.lineage = 0;
#endif
    const hbt_gizmo_pair_potential phi{};

    /* flat arrays of the group members (index = global member index) */
    const size_t n = (size_t)nm;
    std::vector<double> pos(3 * n + 3), vel(3 * n + 3), mass(n + 1), h(n + 1), u(n + 1), age(n + 1), met(n + 1); std::vector<hbt_key_t> pkey(n + 1); std::vector<long long> chain(n + 1, 0);
    for(size_t i = 0; i < n; i++)
    {
        for(int k = 0; k < 3; k++) {pos[3 * i + k] = M[i].Pos[k]; vel[3 * i + k] = M[i].Vel[k];}
        mass[i] = M[i].Mass; h[i] = M[i].H; chain[i] = (M[i].Type == 4) ? (long long)M[i].Chain : 0;
        u[i] = M[i].U; age[i] = M[i].Age; met[i] = M[i].Metal; pkey[i] = hbt_key_make((uint64_t)M[i].ID, (uint64_t)M[i].Child);
    }
    hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data();
    /* the force law the stars feel: with KETJU, stars of one chain interact unsoftened (unless the run keeps the star softening inside
       chains, KetjuUseStarStarSoftening), every other pair softened; without KETJU all pairs softened */
    int chains_unsoftened = 0;
#if defined(KETJU_REGULARIZATION) && !defined(SUBCLUSTER_SOFTEN_KETJU_CHAIN_STARS)
    chains_unsoftened = (All.KetjuUseStarStarSoftening == 0);
#endif
    if(chains_unsoftened) {q.chain = chain.data();}
    sp.chains_unsoftened = chains_unsoftened;

    /* subhalo of every member (-1: bound to none) */
    std::vector<long long> msub(n + 1, -1);
    for(long long sb = 0; sb < nsub; sb++) {for(long long j = sub_first[sb]; j < sub_first[sb] + sub_len[sb]; j++) {msub[outorder[j]] = sb;}}

    /* search units with at least one star: stars and gas at the output positions first .. first + len */
    std::vector<sc_unit> hosts;
    auto add_unit = [&](long long sub, long long group, long long first, long long len)
    {
        sc_unit H; H.sub = sub; H.group = group;
        for(long long j = first; j < first + len; j++) {const long i = (long)outorder[j]; if(M[i].Type == 4) {H.stars.push_back(i);} else if(M[i].Type == 0) {H.gas.push_back(i);}}
        if(!H.stars.empty()) {hosts.push_back(H);}
    };
    auto add_per_host = [&](long long g)   /* the subhaloes of group g, then its unbound members */
    {
        for(long long sb = gfirstsub[g]; gnsub[g] > 0 && sb < gfirstsub[g] + gnsub[g]; sb++) {add_unit(sb, g, sub_first[sb], sub_len[sb]);}
        const long long last = (gnsub[g] > 0) ? gfirstsub[g] + gnsub[g] - 1 : -1, first = (last >= 0) ? sub_first[last] + sub_len[last] : gfirst[g];
        add_unit(-1, g, first, gfirst[g + 1] - first);
    };
    if(sp.search_per_host)
    {
        for(long long sb = 0; sb < nsub; sb++) {add_unit(sb, sub_group[sb], sub_first[sb], sub_len[sb]);}
        for(long long g = 0; g < ngroups; g++)
        {
            const long long last = (gnsub[g] > 0) ? gfirstsub[g] + gnsub[g] - 1 : -1, first = (last >= 0) ? sub_first[last] + sub_len[last] : gfirst[g];
            add_unit(-1, g, first, gfirst[g + 1] - first);
        }
    }
    else {for(long long g = 0; g < ngroups; g++) {add_unit(-2, g, gfirst[g], gfirst[g + 1] - gfirst[g]);}}

    /* search */
    subcluster_catalogue cat; long nfailed_hosts = 0;
    for(size_t ih = 0; ih < hosts.size(); ih++)
    {
        const sc_unit H = hosts[ih];   /* a copy: the list may grow below */
        if(subcluster_search(sp, up, tp, q, H.stars.data(), (long)H.stars.size(), H.gas.data(), (long)H.gas.size(), phi, (long)ih, cat) < 0)
        {
            printf("SUBCLUSTER: search %ld (subhalo %lld, -2: whole group, of group %lld): star FOF not possible (%d: -1 stars span half the box, -2 cell grid too large); %s\n", (long)ih, H.sub, H.group, cat.status,
                   H.sub == -2 ? "this group is searched host by host" : "skipped");
            cat.status = 0;
            if(H.sub == -2) {const long long g = H.group; add_per_host(g);} else {nfailed_hosts++;}   /* the new units are at the end of the list */
        }
    }

    /* previous catalogue: the nearest earlier one on disk; tracking */
    subcluster_file prev; long long nprevc = 0; int prevnum = -1; char fname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    for(int k : hbt_previous_catalogues(num))
    {
        if(prevnum >= 0) {break;}
        snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subcluster_tab_%03d.hdf5", All.OutputDir, k, k);
        FILE *fd = fopen(fname, "r"); if(!fd) {continue;}
        fclose(fd);
        if(subcluster_read(fname, prev) != 0) {printf("SUBCLUSTER: WARNING: cannot read %s (incomplete or from another version); passed over\n", fname); prev = subcluster_file(); continue;}
        if(prev.time < All.Time) {prevnum = k; nprevc = (long long)prev.len.size();} else {prev = subcluster_file();}
        for(const auto &pp : prev.params) {if(prevnum == k && pp.first == "SearchPerHost" && !(pp.second == (double)sp.search_per_host))
            {printf("SUBCLUSTER: NOTE: the previous catalogue %d was searched %s, this one is not; a cluster it lists in two parts has one progenitor here\n", k, pp.second == 0 ? "over whole groups" : "host by host");}}
    }
    subcluster_track_result tr; std::vector<hbt_key_t> tk; std::vector<long long> tsub, trank;
    {
        for(long long c = 0; c < nprevc; c++) {for(long long j = 0; j < prev.len[c]; j++) {tk.push_back(hbt_key_make(prev.id[prev.offset[c] + j], prev.child[prev.offset[c] + j])); tsub.push_back(c); trank.push_back(j);}}
        std::vector<long> work(tk.size() + 1);
        if(hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data()) != 0)
        {printf("SUBCLUSTER: WARNING: a member key occurs twice in the previous catalogue %d; no tracking at this output\n", prevnum); tk.clear(); tsub.clear(); trank.clear(); nprevc = 0; prevnum = -1;}
        std::vector<std::vector<long> > hs(hosts.size()), hg(hosts.size());
        for(size_t ih = 0; ih < hosts.size(); ih++) {hs[ih] = hosts[ih].stars; hg[ih] = hosts[ih].gas;}
        subcluster_track(sp, up, tp, hp, q, pkey.data(), (long)nm, hs, hg, tk.data(), tsub.data(), trank.data(), (long)tk.size(), nprevc, phi, cat, tr);
        if(tr.status != 0) {printf("SUBCLUSTER: inconsistent previous table\n"); endrun(1212);}
    }

    /* catalogue */
    subcluster_stats sa, sm;
    subcluster_member_stats(cat, mass.data(), age.data(), sa); subcluster_member_stats(cat, mass.data(), met.data(), sm);
    subcluster_file f;
    f.time = All.Time; f.redshift = All.ComovingIntegrationOn ? 1. / All.Time - 1. : 0; f.boxsize = up.box; f.nhost_searched = cat.nhost_searched; f.nhost_skipped = cat.nhost_skipped;
    f.ncandidate = cat.ncandidate; f.ndissolved = cat.ndissolved; f.ninvalid = cat.ninvalid; f.nprevious = nprevc; f.nrecovered = tr.nrecovered;
    if(prevnum >= 0) {char b[64]; snprintf(b, 64, "subcluster_tab_%03d.hdf5", prevnum); f.previous = b;}
    f.params = subcluster_param_list(sp, up, tp, hp);
    std::vector<long> member_pos(n + 1, -1);
    for(size_t j = 0; j < cat.member.size(); j++)
    {
        if(member_pos[cat.member[j]] >= 0) {printf("SUBCLUSTER: a star is in two clusters\n"); endrun(1213);}
        member_pos[cat.member[j]] = (long)j; f.id.push_back(pkey[cat.member[j]].id); f.child.push_back(pkey[cat.member[j]].child);
    }
    std::vector<long> hall; long long hall_first = -1, hall_len = -1; long ndiffuse = 0;
    for(long c = 0; c < cat.ncluster(); c++)
    {
        const sc_unit &U = hosts[cat.host[c]]; const long long g = U.group; const long *cm = cat.member.data() + cat.member_offset[c]; const long ncm = cat.member_end(c) - cat.member_offset[c];
        const long long hsub = (U.sub == -2) ? subcluster_majority_host(cm, ncm, mass.data(), msub.data()) : U.sub;
        /* host: centre, the mass that counts inside the cluster's distance (a subhalo's members; without subhalo the whole group), most-bound key */
        const double *centre = (hsub >= 0) ? sub_pos + 3 * hsub : gpos + 3 * g;
        const long long afirst = (hsub >= 0) ? sub_first[hsub] : gfirst[g], alen = (hsub >= 0) ? sub_len[hsub] : gfirst[g + 1] - gfirst[g];
        const long long mbs = (hsub >= 0) ? hsub : ((gnsub[g] > 0) ? gfirstsub[g] : -1);
        double R2 = 0;
        for(int k = 0; k < 3; k++) {const double dx = hbt_nearest(cat.pos[3 * c + k] - centre[k], up.box); R2 += dx * dx;}
        const double R = sqrt(R2);
        if(afirst != hall_first || alen != hall_len) {hall.resize((size_t)alen); for(long long j = 0; j < alen; j++) {hall[j] = (long)outorder[afirst + j];} hall_first = afirst; hall_len = alen;}
        std::vector<long> own; for(long j = 0; j < ncm; j++) {if(hsub < 0 || msub[cm[j]] == hsub) {own.push_back(cm[j]);}}   /* the cluster's own mass does not count as host mass */
        const double menc = subcluster_enclosed_mass(q, hall.data(), (long)hall.size(), centre, up.box, R) - subcluster_enclosed_mass(q, own.data(), (long)own.size(), centre, up.box, R);
        if(hsub < 0) {ndiffuse++;}
        f.len.push_back(cat.nstar[c]); f.offset.push_back(cat.member_offset[c]); f.nmult.push_back(cat.nmultiple[c]); f.host_sub.push_back(hsub); f.host_group.push_back(g);
        f.prev_nr.push_back(tr.prev_nr[c]); f.tracked.push_back(tr.tracked[c]);
        f.mass.push_back(cat.mass[c]); f.rhalf.push_back(cat.rhalf[c] / a); f.sigma.push_back(cat.sigma[c]);
        f.rjacobi.push_back(subcluster_jacobi_radius(cat.mass[c], R, menc, sp.jacobi_factor)); f.hostdist.push_back(R); f.gasmass.push_back(cat.gas_mass[c]);
        f.age_mean.push_back(sa.mean[c]); f.age_std.push_back(sa.std[c]); f.age_min.push_back(sa.min[c]); f.age_max.push_back(sa.max[c]);
        f.met_mean.push_back(sm.mean[c]); f.met_std.push_back(sm.std[c]); f.met_min.push_back(sm.min[c]); f.met_max.push_back(sm.max[c]);
        for(int k = 0; k < 3; k++) {f.pos.push_back(cat.pos[3 * c + k]); f.vel.push_back(up.fac_vel_to_phys * cat.vel[3 * c + k]);}
        const hbt_key_t mb = pkey[cat.member[cat.member_offset[c]]];
        f.mostbound.push_back(mb.id); f.mostbound.push_back(mb.child); f.host_mostbound.push_back(mbs >= 0 ? sub_mbid[mbs] : 0ULL); f.host_mostbound.push_back(mbs >= 0 ? sub_mbchild[mbs] : 0ULL);
    }
    for(size_t r = 0; r < cat.mult_a.size(); r++)
    {
        f.mcl.push_back(cat.mult_cluster[r]); f.ma.push_back(cat.mult_a[r] >= 0 ? member_pos[cat.mult_a[r]] : cat.mult_a[r]); f.mb.push_back(cat.mult_b[r] >= 0 ? member_pos[cat.mult_b[r]] : cat.mult_b[r]);
        f.msma.push_back(cat.mult_sma[r] / a); f.mecc.push_back(cat.mult_ecc[r]); f.me.push_back(cat.mult_ebind[r]);
    }
    snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subcluster_tab_%03d.hdf5", All.OutputDir, num, num);
    if(subcluster_write(fname, f) != 0) {printf("SUBCLUSTER: cannot write %s\n", fname); endrun(1214);}
    /* tree links to the previous catalogue (file names as the subhalo link files); stale link files of this number go */
    long long nwithdesc = 0, ndissolved = 0;
    {
        char dn[DEFAULT_PATH_BUFFERSIZE_TOUSE], pn[DEFAULT_PATH_BUFFERSIZE_TOUSE];
        snprintf(dn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subcluster_desc_%03d.hdf5", All.OutputDir, num, num); remove(dn);
        snprintf(pn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subcluster_prog_%03d.hdf5", All.OutputDir, num, num); remove(pn);
        if(prevnum >= 0)
        {
            subcluster_links L; subcluster_link(hp, pkey.data(), mass.data(), cat, tk.data(), tsub.data(), trank.data(), (long)tk.size(), nprevc, L);
            if(L.status != 0) {printf("SUBCLUSTER: links: cluster number out of range\n"); endrun(1215);}
            snprintf(dn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subcluster_desc_%03d.hdf5", All.OutputDir, prevnum, prevnum);
            if(subcluster_write_links(dn, pn, L, nprevc, cat.ncluster(), prevnum, num) != 0) {printf("SUBCLUSTER: cannot write the link files %s, %s\n", dn, pn); endrun(1216);}
            for(long long c = 0; c < nprevc; c++) {nwithdesc += (L.desc[c] != HBT_NONE); ndissolved += L.dissolved[c];}
            printf("SUBCLUSTER: links %03d -> %03d: %lld of %lld previous clusters have a descendant, %lld dissolved\n", prevnum, num, nwithdesc, nprevc, ndissolved);
        }
    }
    long long nstars = 0, nhoststars = 0; for(const sc_unit &H : hosts) {nhoststars += (long long)H.stars.size();}
    for(long c = 0; c < cat.ncluster(); c++) {nstars += cat.nstar[c];}
    if(nfailed_hosts > 0) {printf("SUBCLUSTER: WARNING: %ld hosts could not be searched\n", nfailed_hosts);}
    printf("SUBCLUSTER: %s: %ld clusters with %lld of %lld stars in %lld searches (%s; %lld below the star or stellar-mass threshold), %ld with no host subhalo; candidates %ld, dissolved %ld, invalid %ld, multiples %ld\n",
           fname, cat.ncluster(), nstars, nhoststars, (long long)cat.nhost_searched, sp.search_per_host ? "host by host" : "whole FOF groups", (long long)cat.nhost_skipped, ndiffuse, cat.ncandidate, cat.ndissolved, cat.ninvalid, (long)cat.mult_a.size());
    printf("SUBCLUSTER: previous catalogue %d with %lld clusters: %ld stars matched, %ld clusters tried again, %ld recovered, %ld without descendant; %g s on task 0\n",
           prevnum, nprevc, tr.nmatched, tr.ntried, tr.nrecovered, (long)std::count(tr.desc.begin(), tr.desc.end(), HBT_NONE), timediff(t0, my_second()));
}

#endif
