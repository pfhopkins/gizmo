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
#include "subcluster_props.h"
#include "subcluster_gizmo.h"
#include "../hbt/hbt_sfr_core.h"

struct sc_unit {long long sub, group; std::vector<long> stars, gas;};   /* one search: sub >= 0 a subhalo, -1 a group's unbound members, -2 a whole group */

void subcluster_gizmo(int num, const hbt_unbind_params &up, const hbt_member_t *M, long long nm, long long ngroups, const long long *gfirst, const long long *outorder,
                      long long nsub, const long long *sub_group, const long long *sub_first, const long long *sub_len, const double *sub_pos,
                      const unsigned long long *sub_mbid, const unsigned long long *sub_mbchild, const long long *gfirstsub, const long long *gnsub, const double *gpos,
                      const hbt_star_t *stars, long long nstars)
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
    hbt_history_params hp = hbt_history_params_default();   /* stars are looked up by their own key only, with or without SUBFIND_HBT_NO_LINEAGE (subcluster_track.h) */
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
    subcluster_catalogue cat; long nfailed_hosts = 0; std::vector<char> unit_failed;   /* a unit whose search failed: no /Hosts row, its stars not counted */
    for(size_t ih = 0; ih < hosts.size(); ih++)
    {
        const sc_unit H = hosts[ih];   /* a copy: the list may grow below */
        unit_failed.resize(hosts.size(), 0);
        if(subcluster_search(sp, up, tp, q, H.stars.data(), (long)H.stars.size(), H.gas.data(), (long)H.gas.size(), phi, (long)ih, cat) < 0)
        {
            printf("SUBCLUSTER: search %ld (subhalo %lld, -2: whole group, of group %lld): star FOF not possible (%d: -1 stars span half the box, -2 cell grid too large); %s\n", (long)ih, H.sub, H.group, cat.status,
                   H.sub == -2 ? "this group is searched host by host" : "skipped");
            cat.status = 0; unit_failed[ih] = 1;
            if(H.sub == -2) {const long long g = H.group; add_per_host(g);} else {nfailed_hosts++;}   /* the new units are at the end of the list */
        }
    }
    unit_failed.resize(hosts.size(), 0);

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
        for(size_t ih = 0; ih < hosts.size(); ih++) {if(unit_failed[ih]) {continue;} hs[ih] = hosts[ih].stars; hg[ih] = hosts[ih].gas;}   /* a unit that could not be searched takes no part: a whole group's stars are in its host-by-host units, a failed host's are not counted */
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
    /* cluster physics from the members (subcluster_props.h; definitions there and in the Header texts) */
    {
        const double tgyr = UNIT_TIME_IN_GYR, msun = UNIT_MASS_IN_SOLAR, window = (SUBCLUSTER_CFE_WINDOW_MYR) * 1e-3, pi = 3.14159265358979323846;
        /* star record of every member star (-1: none) */
        std::vector<long> rec(n + 1, -1);
        {
            std::vector<std::pair<hbt_key_t, long> > sk((size_t)nstars);
            auto less = [](const std::pair<hbt_key_t, long> &x, const std::pair<hbt_key_t, long> &y) {return (x.first.id != y.first.id) ? (x.first.id < y.first.id) : (x.first.child < y.first.child);};
            for(long long j = 0; j < nstars; j++) {sk[j] = std::make_pair(hbt_key_make((uint64_t)stars[j].ID, (uint64_t)stars[j].Child), (long)j);}
            std::sort(sk.begin(), sk.end(), less);
            for(size_t i = 0; i < n; i++)
            {
                if(M[i].Type != 4) {continue;}
                const std::pair<hbt_key_t, long> key = std::make_pair(pkey[i], 0L); const auto it = std::lower_bound(sk.begin(), sk.end(), key, less);
                if(it != sk.end() && it->first.id == pkey[i].id && it->first.child == pkey[i].child) {rec[i] = it->second;}
            }
        }
        /* angular momentum of the baryons of each group's first subhalo (the central galaxy), about its position and mean velocity; filled when first needed */
        std::vector<double> gal((size_t)(4 * ngroups) + 4, 0.); std::vector<char> galdone((size_t)ngroups + 1, 0);
        auto central = [&](long long g) -> const double *
        {
            if(!galdone[g] && gnsub[g] > 0)
            {
                const long long sb = gfirstsub[g]; double mt = 0, vm[3] = {0, 0, 0}, L[3] = {0, 0, 0};
                for(long long j = sub_first[sb]; j < sub_first[sb] + sub_len[sb]; j++) {const long i = (long)outorder[j]; if(M[i].Type != 0 && M[i].Type != 4) {continue;} mt += mass[i]; for(int k = 0; k < 3; k++) {vm[k] += mass[i] * vel[3 * i + k];}}
                for(long long j = sub_first[sb]; mt > 0 && j < sub_first[sb] + sub_len[sb]; j++)
                {
                    const long i = (long)outorder[j]; if(M[i].Type != 0 && M[i].Type != 4) {continue;}
                    double dx[3], dv[3]; for(int k = 0; k < 3; k++) {dx[k] = a * hbt_nearest(pos[3 * i + k] - sub_pos[3 * sb + k], up.box); dv[k] = up.fac_vel_to_phys * (vel[3 * i + k] - vm[k] / mt) + up.fac_hubbleflow * dx[k];}
                    L[0] += mass[i] * (dx[1] * dv[2] - dx[2] * dv[1]); L[1] += mass[i] * (dx[2] * dv[0] - dx[0] * dv[2]); L[2] += mass[i] * (dx[0] * dv[1] - dx[1] * dv[0]);
                }
                for(int k = 0; k < 3; k++) {gal[4 * g + k] = L[k];}
                gal[4 * g + 3] = sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
            }
            galdone[g] = 1; return gal.data() + 4 * g;
        };
        std::vector<double> clmass_unit(hosts.size() + 1, 0.), clyoung_unit(hosts.size() + 1, 0.);
        int have_elem = 0, have_tag = 0;
        /* the analysis columns, created here so that a catalogue without clusters has the same datasets (with zero rows) as every other */
        const std::pair<const char *, int> analysis_cols[] = {
            {"ClusterCM", 3}, {"ClusterVelCM", 3}, {"ClusterHalfmassRadProjected", 3}, {"ClusterAngularMomentum", 3}, {"ClusterRotationAxis", 3}, {"ClusterDensityCentre", 3},
            {"ClusterEffectiveRadius", 1}, {"ClusterSurfaceDensityEff", 1}, {"ClusterHalfmassDensity", 1}, {"ClusterVelDisp1D", 1}, {"ClusterVelDisp3D", 1}, {"ClusterCrossingTime", 1},
            {"ClusterRelaxationTime", 1}, {"ClusterKineticEnergy", 1}, {"ClusterPotentialEnergy", 1}, {"ClusterVirialRatio", 1}, {"ClusterSpecificAngularMomentum", 1}, {"ClusterRotationVelocity", 1},
            {"ClusterVrotOverSigma", 1}, {"ClusterRotationAngleToCentralGalaxy", 1}, {"ClusterAxisRatioB", 1}, {"ClusterAxisRatioC", 1}, {"ClusterEllipticity", 1}, {"ClusterCoreRadius", 1},
            {"ClusterCoreDensity", 1}, {"ClusterAgePercentiles", 3}, {"ClusterSFRStars", HBT_SFR_NWIN}, {"ClusterBirthMass", 1}, {"ClusterMaxStarMass", 1}, {"ClusterMembersWithStarRecord", 1},
            {"ClusterBirthMassAboveThreshold", HBT_STAR_NTHRESH}, {"ClusterNremnants", 1}, {"ClusterNblackholes", 1}, {"ClusterElementMean", HBT_STAR_NELEM}, {"ClusterElementStd", HBT_STAR_NELEM},
            {"ClusterNhardBinaries", 1}, {"ClusterHardBinaryFraction", 1}, {"ClusterFOFStellarMass", 1}, {"ClusterFOFNstars", 1}, {"ClusterBoundFraction", 1}, {"ClusterMassYoung", 1}};
        for(const auto &ac : analysis_cols) {f.col(ac.first, ac.second);}
        const size_t n_analysis_cols = f.extra.size();
        for(long c = 0; c < cat.ncluster(); c++)
        {
            const long *cm = cat.member.data() + cat.member_offset[c]; const long ncm = cat.member_end(c) - cat.member_offset[c]; const long long g = hosts[cat.host[c]].group;
            subcluster_props P; subcluster_properties(up, tp, q, cm, ncm, cat.pos.data() + 3 * c, age.data(), (long)(SUBCLUSTER_CORE_MAX_STARS), phi, P);
            for(int k = 0; k < 3; k++)
            {
                double y = cat.pos[3 * c + k] + P.xcom[k] / a; if(up.box > 0) {if(y < 0) {y += up.box;} else if(y >= up.box) {y -= up.box;}}
                f.col("ClusterCM", 3).push_back(y); f.col("ClusterVelCM", 3).push_back(P.vcom[k]); f.col("ClusterHalfmassRadProjected", 3).push_back(P.rhalf_proj[k] / a);
                f.col("ClusterAngularMomentum", 3).push_back(P.L[k]); f.col("ClusterRotationAxis", 3).push_back(P.axis[k]);
                double yd = cat.pos[3 * c + k] + P.xdens[k] / a; if(up.box > 0) {if(yd < 0) {yd += up.box;} else if(yd >= up.box) {yd -= up.box;}}
                f.col("ClusterDensityCentre", 3).push_back(P.core_done ? yd : cat.pos[3 * c + k]);
            }
            f.col("ClusterEffectiveRadius", 1).push_back(P.reff / a); f.col("ClusterSurfaceDensityEff", 1).push_back(P.sigma_eff); f.col("ClusterHalfmassDensity", 1).push_back(P.rho_half);
            f.col("ClusterVelDisp1D", 1).push_back(P.sigma1d); f.col("ClusterVelDisp3D", 1).push_back(P.sigma3d);
            f.col("ClusterCrossingTime", 1).push_back(P.tcross * tgyr); f.col("ClusterRelaxationTime", 1).push_back(P.trelax * tgyr);
            f.col("ClusterKineticEnergy", 1).push_back(P.ekin); f.col("ClusterPotentialEnergy", 1).push_back(P.epot); f.col("ClusterVirialRatio", 1).push_back(P.virial);
            f.col("ClusterSpecificAngularMomentum", 1).push_back(P.jspec); f.col("ClusterRotationVelocity", 1).push_back(P.vrot); f.col("ClusterVrotOverSigma", 1).push_back(P.vrot_over_sigma);
            {
                const double *Lg = central(g); const double Lc = sqrt(P.L[0] * P.L[0] + P.L[1] * P.L[1] + P.L[2] * P.L[2]); double ang = -1;
                if(gnsub[g] > 0 && Lg[3] > 0 && Lc > 0) {double cth = (P.L[0] * Lg[0] + P.L[1] * Lg[1] + P.L[2] * Lg[2]) / (Lc * Lg[3]); if(cth > 1) {cth = 1;} if(cth < -1) {cth = -1;} ang = acos(cth) * 180. / pi;}
                f.col("ClusterRotationAngleToCentralGalaxy", 1).push_back(ang);
            }
            f.col("ClusterAxisRatioB", 1).push_back(P.axis_b); f.col("ClusterAxisRatioC", 1).push_back(P.axis_c); f.col("ClusterEllipticity", 1).push_back(P.ellipticity);
            f.col("ClusterCoreRadius", 1).push_back(P.rcore / a); f.col("ClusterCoreDensity", 1).push_back(P.rho_core);
            f.col("ClusterAgePercentiles", 3).push_back(P.age_p10); f.col("ClusterAgePercentiles", 3).push_back(P.age_p50); f.col("ClusterAgePercentiles", 3).push_back(P.age_p90);
            /* stars: birth masses, massive stars, remnants, elements; recent formation */
            double birth = 0, mx = 0, above[HBT_STAR_NTHRESH] = {0, 0, 0, 0}, es[HBT_STAR_NELEM], es2[HBT_STAR_NELEM], mel = 0, myoung = 0; long nrem = 0, nbh = 0, nrec = 0;
            for(int e = 0; e < HBT_STAR_NELEM; e++) {es[e] = es2[e] = 0;}
            double sfrw[HBT_SFR_NWIN] = {0, 0, 0, 0, 0};   /* windowed SFR from the members' ages and birth masses (hbt_sfr_core.h) */
            for(long j = 0; j < ncm; j++)
            {
                const long i = cm[j]; if(age[i] < window) {myoung += mass[i];}
                if(rec[i] < 0) {continue;}
                const hbt_star_t &S = stars[rec[i]]; nrec++; birth += S.BirthMass; if(S.MaxStar > mx) {mx = S.MaxStar;}
                hbt_sfr_add(1000. * age[i], S.BirthMass, sfrw);
                for(int t = 0; t < HBT_STAR_NTHRESH; t++) {above[t] += S.MassAbove[t];}
                if(S.HasRemnantTag) {have_tag = 1; if(S.Remnant >= 0) {nrem++; if(S.Remnant == 3 || S.Remnant == 4 || S.Remnant == 6) {nbh++;}}}   /* failed SN, pulsational pair instability, direct collapse */
                if(S.Abund[0] >= 0) {have_elem = 1; mel += mass[i]; for(int e = 0; e < HBT_STAR_NELEM; e++) {es[e] += mass[i] * S.Abund[e]; es2[e] += mass[i] * S.Abund[e] * S.Abund[e];}}
            }
            hbt_sfr_finish(sfrw); for(int w = 0; w < HBT_SFR_NWIN; w++) {f.col("ClusterSFRStars", HBT_SFR_NWIN).push_back(sfrw[w]);}   /* Msun/yr over 1, 5, 10, 20, 40 Myr */
            f.col("ClusterBirthMass", 1).push_back(birth / msun); f.col("ClusterMaxStarMass", 1).push_back(mx); f.col("ClusterMembersWithStarRecord", 1).push_back((double)nrec);
            for(int t = 0; t < HBT_STAR_NTHRESH; t++) {f.col("ClusterBirthMassAboveThreshold", HBT_STAR_NTHRESH).push_back(above[t] / msun);}
            f.col("ClusterNremnants", 1).push_back((double)nrem); f.col("ClusterNblackholes", 1).push_back((double)nbh);
            for(int e = 0; e < HBT_STAR_NELEM; e++)
            {
                const double mean = (mel > 0) ? es[e] / mel : -1, var = (mel > 0) ? es2[e] / mel - mean * mean : 0;
                f.col("ClusterElementMean", HBT_STAR_NELEM).push_back(mean); f.col("ClusterElementStd", HBT_STAR_NELEM).push_back(mel > 0 ? sqrt(var > 0 ? var : 0) : -1);
            }
            /* binaries: the cluster's multiples; hard: binding energy above mean stellar mass x sigma1d^2 */
            long nmu = 0, nhard = 0; const double ehard = (cat.mass[c] / ncm) * P.sigma1d * P.sigma1d;
            for(size_t r = 0; r < cat.mult_cluster.size(); r++) {if(cat.mult_cluster[r] == c) {nmu++; if(-cat.mult_ebind[r] > ehard) {nhard++;}}}
            f.col("ClusterNhardBinaries", 1).push_back((double)nhard); f.col("ClusterHardBinaryFraction", 1).push_back(nmu > 0 ? (double)nhard / nmu : 0);
            f.col("ClusterFOFStellarMass", 1).push_back(cat.fof_mass[c]); f.col("ClusterFOFNstars", 1).push_back((double)cat.fof_nstar[c]); f.col("ClusterBoundFraction", 1).push_back(cat.fof_mass[c] > 0 ? cat.mass[c] / cat.fof_mass[c] : 0);
            f.col("ClusterMassYoung", 1).push_back(myoung);
            clmass_unit[cat.host[c]] += cat.mass[c]; clyoung_unit[cat.host[c]] += myoung;
        }
        if(f.extra.size() != n_analysis_cols) {printf("SUBCLUSTER: an analysis column is filled that is not in the list above the cluster loop\n"); endrun(1217);}
        /* per searched unit (FOF group, or host): stellar mass, recently formed stellar mass, mass in bound clusters, and of that the recently formed part */
        double tot[4] = {0, 0, 0, 0};
        for(size_t ih = 0; ih < hosts.size(); ih++)
        {
            if(unit_failed[ih]) {continue;}
            double ms = 0, my = 0; for(long i : hosts[ih].stars) {ms += mass[i]; if(age[i] < window) {my += mass[i];}}
            f.hostcol("HostGroupNr", 1).push_back((double)hosts[ih].group); f.hostcol("HostSubhaloNr", 1).push_back((double)hosts[ih].sub);
            f.hostcol("HostStellarMass", 1).push_back(ms); f.hostcol("HostStellarMassYoung", 1).push_back(my);
            f.hostcol("HostClusterMass", 1).push_back(clmass_unit[ih]); f.hostcol("HostClusterMassYoung", 1).push_back(clyoung_unit[ih]);
            f.hostcol("HostClusterFormationEfficiency", 1).push_back(my > 0 ? clyoung_unit[ih] / my : -1); f.hostcol("HostClusterMassFraction", 1).push_back(ms > 0 ? clmass_unit[ih] / ms : -1);
            tot[0] += ms; tot[1] += my; tot[2] += clmass_unit[ih]; tot[3] += clyoung_unit[ih];
        }
        f.header_extra.push_back(std::make_pair("CFEWindowGyr", window)); f.header_extra.push_back(std::make_pair("StellarMassSearched", tot[0])); f.header_extra.push_back(std::make_pair("StellarMassYoungSearched", tot[1]));
        f.header_extra.push_back(std::make_pair("ClusterMassTotal", tot[2])); f.header_extra.push_back(std::make_pair("ClusterMassYoungTotal", tot[3]));
        f.header_extra.push_back(std::make_pair("ClusterFormationEfficiency", tot[1] > 0 ? tot[3] / tot[1] : -1)); f.header_extra.push_back(std::make_pair("ClusterMassFraction", tot[0] > 0 ? tot[2] / tot[0] : -1));
        f.header_extra.push_back(std::make_pair("ElementsAvailable", have_elem)); f.header_extra.push_back(std::make_pair("RemnantTagAvailable", have_tag));
        f.header_extra.push_back(std::make_pair("CoreMaxStars", (double)(SUBCLUSTER_CORE_MAX_STARS))); f.header_extra.push_back(std::make_pair("UnitTimeInGyr", tgyr)); f.header_extra.push_back(std::make_pair("UnitMassInSolar", msun));
        f.notes.push_back(std::make_pair("Units", "lengths (Cluster*Rad*, *Radius, ClusterCM, ClusterDensityCentre, ClusterPos) comoving code units; velocities, dispersions, energies, angular momenta, densities and surface densities physical code units; "
                                                  "ClusterCrossingTime, ClusterRelaxationTime, ages in Gyr; ClusterMaxStarMass in Msun; other masses in code units; ClusterRotationAngleToCentralGalaxy in degrees (-1: none)"));
        f.notes.push_back(std::make_pair("Elements", "ClusterElementMean, ClusterElementStd: mass-weighted mean and spread over members of the mass fractions of He, C, N, O, Na, Mg, Fe (-1: not carried by the run)"));
        f.notes.push_back(std::make_pair("StarMassThresholds", "ClusterBirthMassAboveThreshold: birth mass in sampled stars of at least 1, 8, 20, 100 Msun; ClusterBirthMass: birth stellar mass of all members"));
        f.notes.push_back(std::make_pair("Definitions", "structure/subcluster/subcluster_props.h; black holes: remnant types failed supernova, pulsational pair instability, direct collapse; hard binary: |E| > mean member mass x sigma1d^2; "
                                                        "ClusterRotationAngleToCentralGalaxy: angle between the cluster's angular momentum and that of the gas and stars of the first subhalo of its FOF group; "
                                                        "ClusterBoundFraction: ClusterMass / stellar mass of the star FOF group the cluster was unbound from; /Hosts: one row per searched FOF group (or host), young = age below CFEWindowGyr"));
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
            const subcluster_links &L = tr.links;   /* computed once by subcluster_track: ClusterPrevNr of the catalogue above is L.prog */
            snprintf(dn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subcluster_desc_%03d.hdf5", All.OutputDir, prevnum, prevnum);
            if(subcluster_write_links(dn, pn, L, nprevc, cat.ncluster(), prevnum, num) != 0) {printf("SUBCLUSTER: cannot write the link files %s, %s\n", dn, pn); endrun(1216);}
            for(long long c = 0; c < nprevc; c++) {nwithdesc += (L.desc[c] != HBT_NONE); ndissolved += L.dissolved[c];}
            printf("SUBCLUSTER: links %03d -> %03d: %lld of %lld previous clusters have a descendant, %lld dissolved\n", prevnum, num, nwithdesc, nprevc, ndissolved);
        }
    }
    long long nclstars = 0, nhoststars = 0; for(size_t ih = 0; ih < hosts.size(); ih++) {if(!unit_failed[ih]) {nhoststars += (long long)hosts[ih].stars.size();}}
    for(long c = 0; c < cat.ncluster(); c++) {nclstars += cat.nstar[c];}
    if(nfailed_hosts > 0) {printf("SUBCLUSTER: WARNING: %ld hosts could not be searched\n", nfailed_hosts);}
    printf("SUBCLUSTER: %s: %ld clusters with %lld of %lld stars in %lld searches (%s; %lld below the star or stellar-mass threshold), %ld with no host subhalo; candidates %ld, dissolved %ld, invalid %ld, multiples %ld\n",
           fname, cat.ncluster(), nclstars, nhoststars, (long long)cat.nhost_searched, sp.search_per_host ? "host by host" : "whole FOF groups", (long long)cat.nhost_skipped, ndiffuse, cat.ncandidate, cat.ndissolved, cat.ninvalid, (long)cat.mult_a.size());
    printf("SUBCLUSTER: previous catalogue %d with %lld clusters: %ld stars matched, %ld clusters tried again, %ld recovered, %ld without descendant; %g s on task 0\n",
           prevnum, nprevc, tr.nmatched, tr.ntried, tr.nrecovered, (long)std::count(tr.desc.begin(), tr.desc.end(), HBT_NONE), timediff(t0, my_second()));
}

#endif
