#ifndef SUBCLOUD_RUN_H
#define SUBCLOUD_RUN_H
/* SUBCLOUD, one output, from flat arrays to files (no GIZMO globals, no MPI; the same code in GIZMO and in the test driver):
   canonical order (group, type, key) -> selection -> search sets -> linking -> clouds above the minimum with their
   properties and host -> stars and star clusters inside -> links to the nearest earlier catalogue on disk ->
   groups_NNN/subcloud_tab_NNN.hdf5, groups_PPP/subcloud_desc_PPP.hdf5, groups_NNN/subcloud_prog_NNN.hdf5.
   All sums run in the canonical order, so the files do not depend on the order of the input or on the task count. */
#include <stdio.h>
#include <string>
#include "subcloud_io.h"

struct subcloud_input
{
    long n = 0;                                   /* gas cells and stars of all FOF groups */
    const int *type = 0;                          /* 0 gas, 4 star */
    const hbt_key_t *key = 0;
    const long long *gen = 0;                     /* ID generation number (decides which children were born after an output) */
    const long long *group = 0, *sub = 0;         /* FOF group (0-based); subhalo the particle is bound to (-1: none) */
    subcloud_cells cells;                         /* per particle; the gas fields are not read for stars */
    const double *birth = 0;                      /* formation time of a star, in the units of time */
    long long nsub = 0, ngroups = 0;
    const unsigned long long *sub_mbid = 0, *sub_mbchild = 0; /* most-bound key of every subhalo */
    const long long *group_firstsub = 0;          /* first subhalo of every group (-1: none) */
    double time = 0, redshift = 0, boxsize = 0, xh = 0;
    long long nselected_all = -1; double mselected_all = -1; /* selected cells of the whole volume, if counted */
};

struct subcloud_summary
{
    long long nclouds = 0, nmembers = 0, nselected = 0, nsets = 0, nskipped = 0, nfailed = 0, nlinked = 0, nstars = 0, nclusters_in = 0, nbound = 0;
    long long nprev = 0, nwithdesc = 0, nwithprog = 0, nexact = 0, nlineage = 0; int prevnum = -1;
    double mselected = 0, mclouds = 0, mmin = 0, mmax = 0, mh2 = 0;
    std::string log;                              /* warnings */
};

/* returns 0, or 1 key twice in the input, 2 a file could not be written, 3 inconsistent previous table */
template <typename Kernel>
static inline int subcloud_run(const subcloud_params &sp, const hbt_unbind_params &up, const hbt_tree_params &tp, const Kernel &phi, const subcloud_input &in, const char *outdir, int num, subcloud_summary &sum)
{
    sum = subcloud_summary();
    const long n = in.n; const double a = up.fac_comov_to_phys;
    /* canonical copies */
    std::vector<long> ord(n);
    for(long i = 0; i < n; i++) {ord[i] = i;}
    std::sort(ord.begin(), ord.end(), [&in](long x, long y) {
        if(in.group[x] != in.group[y]) {return in.group[x] < in.group[y];}
        if(in.type[x] != in.type[y]) {return in.type[x] < in.type[y];}
        const int c = hbt_key_cmp(in.key[x], in.key[y]); return c ? (c < 0) : (x < y);});
    std::vector<int> type(n); std::vector<hbt_key_t> key(n); std::vector<long long> group(n), sub(n), gen(n), cloud(n, -1); long long ngenlimit = 0;
    std::vector<double> pos(3 * (size_t)n), vel(3 * (size_t)n), mass(n), h(n), u(n), hsml(n), nh(n), fh2(n), temp(n), metal(n), birth(n), len(n, 0.);
    for(long j = 0; j < n; j++)
    {
        const long i = ord[j]; const int gas = (in.type[i] == 0);
        type[j] = in.type[i]; key[j] = in.key[i]; gen[j] = in.gen[i]; ngenlimit += ((key[j].child >> 30) != 0); group[j] = in.group[i]; sub[j] = in.sub[i]; mass[j] = in.cells.q.mass[i]; h[j] = in.cells.q.h[i];
        for(int k = 0; k < 3; k++) {pos[3 * j + k] = in.cells.q.pos[3 * i + k]; vel[3 * j + k] = in.cells.q.vel[3 * i + k];}
        u[j] = gas ? in.cells.q.utherm[i] : 0.; hsml[j] = gas ? in.cells.hsml[i] : 0.; nh[j] = gas ? in.cells.nh[i] : 0.; fh2[j] = gas ? in.cells.fh2[i] : 0.;
        temp[j] = gas ? in.cells.temp[i] : 0.; metal[j] = gas ? in.cells.metal[i] : 0.; birth[j] = (!gas && in.birth) ? in.birth[i] : 0.;
        if(j > 0 && group[j] == group[j - 1] && type[j] == type[j - 1] && hbt_key_equal(key[j], key[j - 1])) {return 1;}
    }
    subcloud_cells c; c.q.pos = pos.data(); c.q.vel = vel.data(); c.q.mass = mass.data(); c.q.h = h.data(); c.q.utherm = u.data();
    c.hsml = hsml.data(); c.nh = nh.data(); c.fh2 = fh2.data(); c.temp = temp.data(); c.metal = metal.data();

    /* selected cells, grouped into search sets */
    struct sel {long long group, set; long i;};
    std::vector<sel> s;
    for(long j = 0; j < n; j++)
    {
        if(type[j] != 0 || !subcloud_selected(sp, nh[j], fh2[j], temp[j])) {continue;}
        sel x; x.group = group[j]; x.set = sp.whole_group ? 0 : ((sub[j] < 0) ? in.nsub : sub[j]); x.i = j; s.push_back(x);   /* the group's unbound gas after its subhaloes */
        len[j] = subcloud_link_radius(sp, hsml[j], a); sum.nselected++; sum.mselected += mass[j];
    }
    std::sort(s.begin(), s.end(), [](const sel &x, const sel &y) {return (x.group != y.group) ? (x.group < y.group) : ((x.set != y.set) ? (x.set < y.set) : (x.i < y.i));});

    subcloud_file f; std::vector<long> member;   /* members of all clouds, cloud after cloud */
    for(size_t b = 0; b < s.size();)
    {
        size_t e = b; while(e < s.size() && s[e].group == s[b].group && s[e].set == s[b].set) {e++;}
        const long ns = (long)(e - b);
        std::vector<long> idx(ns), grp, sizes;
        for(long k = 0; k < ns; k++) {idx[k] = s[b + k].i;}
        b = e;
        if(ns < sp.min_cells) {sum.nskipped++; continue;}
        const long ng = (sp.link_mode == 0) ? subcluster_fof(pos.data(), idx.data(), ns, up.box, sp.link_length / a, grp, sizes) : subcloud_fof(pos.data(), len.data(), idx.data(), ns, up.box, grp, sizes);
        if(ng < 0) {char t[200]; snprintf(t, 200, "search set of group %lld with %ld selected cells cannot be linked (code %ld: spans half the box or cell grid too large); skipped\n", (long long)group[idx[0]], ns, ng); sum.log += t; sum.nfailed++; continue;}
        sum.nsets++; sum.nlinked += ng;
        std::vector<long> start(ng + 1, 0), fill(ng), bygroup(ns);
        for(long g = 0; g < ng; g++) {start[g + 1] = start[g] + sizes[g]; fill[g] = start[g];}
        for(long k = 0; k < ns; k++) {bygroup[fill[grp[k]]++] = idx[k];}
        for(long g = 0; g < ng && sizes[g] >= sp.min_cells; g++)
        {
            std::vector<long> mem(bygroup.begin() + start[g], bygroup.begin() + start[g + 1]);
            double m = 0; for(long p : mem) {m += mass[p];}
            if(m < sp.min_mass) {continue;}
            std::sort(mem.begin(), mem.end(), [&nh](long x, long y) {return (nh[x] != nh[y]) ? (nh[x] > nh[y]) : (x < y);});   /* densest first, equal densities in key order */
            subcloud_props o;
            subcloud_properties(c, mem.data(), (long)mem.size(), up, tp, phi, in.xh, o);
            /* host: the subhalo holding most of the mass (equal: a subhalo before the unbound gas, then the lower number) */
            std::vector<std::pair<long long, double> > hm;
            {
                std::vector<long> bs(mem); std::sort(bs.begin(), bs.end(), [&sub](long x, long y) {return (sub[x] != sub[y]) ? (sub[x] < sub[y]) : (x < y);});
                for(long p : bs) {if(hm.empty() || hm.back().first != sub[p]) {hm.push_back(std::make_pair(sub[p], 0.));} hm.back().second += mass[p];}
            }
            long long hs = hm[0].first; double hmass = hm[0].second;
            for(const auto &x : hm) {if(x.second > hmass || (x.second == hmass && hs < 0 && x.first >= 0)) {hs = x.first; hmass = x.second;}}
            const long long hg = group[mem[0]], cl = (long long)f.len.size(), ref = (hs >= 0) ? hs : ((in.group_firstsub && hg >= 0 && hg < in.ngroups) ? in.group_firstsub[hg] : -1);
            f.len.push_back((sc_int)mem.size()); f.offset.push_back((sc_int)member.size()); f.host_sub.push_back(hs); f.host_group.push_back(hg); f.bound.push_back(o.bound);
            f.mass.push_back(o.mass); f.mass_h2.push_back(o.mass_h2); f.rrms.push_back(o.rrms); f.rhalf.push_back(o.rhalf); f.sigma.push_back(o.sigma);
            f.ekin.push_back(o.ekin); f.etherm.push_back(o.etherm); f.epot.push_back(o.epot); f.alpha.push_back(o.alpha);
            f.nh_mean.push_back(o.nh_mean); f.nh_max.push_back(o.nh_max); f.temp_mean.push_back(o.temp_mean); f.metal_mean.push_back(o.metal_mean); f.host_frac.push_back(hmass / o.mass);
            for(int k = 0; k < 3; k++) {f.pos.push_back(o.pos[k]); f.cm.push_back(o.cm[k]); f.vel.push_back(up.fac_vel_to_phys * o.vel[k]);}
            f.densest.push_back(key[mem[0]].id); f.densest.push_back(key[mem[0]].child);
            f.host_mostbound.push_back((ref >= 0 && ref < in.nsub) ? in.sub_mbid[ref] : 0ULL); f.host_mostbound.push_back((ref >= 0 && ref < in.nsub) ? in.sub_mbchild[ref] : 0ULL);
            for(long p : mem) {cloud[p] = cl; member.push_back(p); f.id.push_back(key[p].id); f.child.push_back(key[p].child); f.pmass.push_back(mass[p]); f.pgen.push_back(gen[p]);}
            sum.nbound += o.bound; sum.mh2 += o.mass_h2;
        }
    }
    const long long nc = (long long)f.len.size();

    /* stars inside: per FOF group, a star belongs to the cloud of its nearest cloud cell if it lies within that cell's linking radius */
    std::vector<std::pair<long long, long> > inside;   /* (cloud, star) */
    {
        std::vector<long> cc(member); std::sort(cc.begin(), cc.end());   /* cloud cells in canonical order: group after group */
        size_t b = 0; long j = 0;
        while(b < cc.size())
        {
            size_t e = b; while(e < cc.size() && group[cc[e]] == group[cc[b]]) {e++;}
            const long long g = group[cc[b]];
            while(j < n && group[j] < g) {j++;}
            std::vector<double> x; std::vector<long> idx(cc.begin() + b, cc.begin() + e);
            const int fail = subcloud_unwrap(pos.data(), idx.data(), (long)idx.size(), up.box, x);
            subcloud_kdtree tree; tree.build(x.data(), (long)idx.size());
            for(; j < n && group[j] == g; j++)
            {
                if(type[j] != 4 || fail) {continue;}
                double xs[3], r2; for(int k = 0; k < 3; k++) {xs[k] = hbt_nearest(pos[3 * j + k] - pos[3 * idx[0] + k], up.box);}
                const long near = tree.nearest(xs, &r2);
                if(near >= 0 && r2 < len[idx[near]] * len[idx[near]]) {inside.push_back(std::make_pair(cloud[idx[near]], j));}
            }
            if(fail) {char t[200]; snprintf(t, 200, "cloud cells of group %lld span half the box; its stars are not assigned to clouds\n", g); sum.log += t; sum.nfailed++;}
            b = e;
        }
        std::sort(inside.begin(), inside.end());
    }
    f.nstars.assign(nc, 0); f.staroffset.assign(nc, 0); f.stellar_mass.assign(nc, 0.); f.nclusters.assign(nc, 0);
    for(const auto &x : inside) {f.nstars[x.first]++; f.stellar_mass[x.first] += mass[x.second]; f.sid.push_back(key[x.second].id); f.schild.push_back(key[x.second].child);}
    for(long long cl = 1; cl < nc; cl++) {f.staroffset[cl] = f.staroffset[cl - 1] + f.nstars[cl - 1];}

    /* star clusters inside: the cluster catalogue of the same output, if there is one */
    char fname[1000];
    {
        snprintf(fname, 1000, "%s/groups_%03d/subcluster_tab_%03d.hdf5", outdir, num, num);
        subcluster_file sc; FILE *fd = fopen(fname, "r");
        if(fd)
        {
            fclose(fd);
            if(subcluster_read(fname, sc) != 0) {sum.log += std::string("cluster catalogue ") + fname + " cannot be read; clusters are not assigned to clouds\n";}
            else
            {
                char b[64]; snprintf(b, 64, "subcluster_tab_%03d.hdf5", num); f.clusters = b;
                const long long ncl = (long long)sc.len.size();
                std::vector<std::pair<hbt_key_t, long long> > sk;   /* member star key -> cluster */
                for(long long q = 0; q < ncl; q++) {for(long long m = sc.offset[q]; m < sc.offset[q] + sc.len[q]; m++) {sk.push_back(std::make_pair(hbt_key_make(sc.id[m], sc.child[m]), q));}}
                auto kless = [](const std::pair<hbt_key_t, long long> &x, const std::pair<hbt_key_t, long long> &y) {return hbt_key_cmp(x.first, y.first) < 0;};
                std::sort(sk.begin(), sk.end(), kless);
                std::vector<std::pair<long long, long long> > cc;   /* (cluster, cloud) per inside star that is a cluster member */
                for(const auto &x : inside)
                {
                    const auto it = std::lower_bound(sk.begin(), sk.end(), std::make_pair(key[x.second], 0LL), kless);
                    if(it != sk.end() && hbt_key_equal(it->first, key[x.second])) {cc.push_back(std::make_pair(it->second, x.first));}
                }
                std::sort(cc.begin(), cc.end());
                f.cluster_cloud.assign(ncl, -1);
                for(size_t b2 = 0; b2 < cc.size();)
                {
                    const long long q = cc[b2].first; long long best = -1, bestn = 0;
                    while(b2 < cc.size() && cc[b2].first == q)
                    {
                        size_t e2 = b2; while(e2 < cc.size() && cc[e2] == cc[b2]) {e2++;}
                        if((long long)(e2 - b2) > bestn) {bestn = (long long)(e2 - b2); best = cc[b2].second;}   /* equal counts: the lower cloud number */
                        b2 = e2;
                    }
                    if(best >= 0 && (double)bestn >= sp.cluster_min_fraction * (double)sc.len[q]) {f.cluster_cloud[q] = best; f.nclusters[best]++; sum.nclusters_in++;}
                }
            }
        }
    }

    /* previous catalogue: the nearest earlier one on disk; links */
    f.prev_nr.assign(nc, -1);
    snprintf(fname, 1000, "%s/groups_%03d/subcloud_desc_%03d.hdf5", outdir, num, num); remove(fname);   /* link files of an earlier catalogue with this number no longer fit */
    snprintf(fname, 1000, "%s/groups_%03d/subcloud_prog_%03d.hdf5", outdir, num, num); remove(fname);
    subcloud_file prev; int prevnum = -1;
    for(int k : hbt_previous_catalogues_at(outdir, num, in.time))
    {
        if(prevnum >= 0) {break;}
        snprintf(fname, 1000, "%s/groups_%03d/subcloud_tab_%03d.hdf5", outdir, k, k);
        FILE *fd = fopen(fname, "r"); if(!fd) {continue;}
        fclose(fd);
        if(subcloud_read_previous(fname, prev) != 0) {sum.log += std::string("previous catalogue ") + fname + " cannot be read (incomplete or from another version); passed over\n"; continue;}
        if(prev.time < in.time) {prevnum = k;}
    }
    if(prevnum >= 0)
    {
        const long nt = (long)prev.id.size(); const long long np = (long long)prev.len.size();
        std::vector<hbt_key_t> tk(nt + 1); std::vector<long long> tcl(nt + 1), tix(nt + 1), tg(nt + 1); std::vector<long> work(nt + 1); std::vector<double> tm(nt + 1);
        for(long long p = 0; p < np; p++) {for(long long m = prev.offset[p]; m < prev.offset[p] + prev.len[p]; m++) {tk[m] = hbt_key_make(prev.id[m], prev.child[m]); tcl[m] = p; tix[m] = m;}}
        if(hbt_history_build(tk.data(), tcl.data(), tix.data(), nt, work.data()) != 0) {sum.log += "a member key occurs twice in the previous cloud catalogue; no links at this output\n"; prevnum = -1;}
        else
        {
            for(long m = 0; m < nt; m++) {tm[m] = prev.pmass[tix[m]]; tg[m] = prev.pgen[tix[m]];}
            subcloud_link_result r;
            subcloud_links(sp, tk.data(), tcl.data(), tm.data(), tg.data(), nt, np, prev.mass.data(), key.data(), type.data(), mass.data(), birth.data(), cloud.data(), n, nc, f.mass.data(), prev.time, r);
            if(r.status != 0) {return 3;}
            for(long long cl = 0; cl < nc; cl++) {f.prev_nr[cl] = r.prog[cl]; sum.nwithprog += (r.prog[cl] != HBT_NONE);}
            for(long long p = 0; p < np; p++) {sum.nwithdesc += (r.desc[p] != HBT_NONE);}
            f.nexact = r.nexact; f.nlineage = r.nlineage; f.nprevious = np;
            char b[64]; snprintf(b, 64, "subcloud_tab_%03d.hdf5", prevnum); f.previous = b;
            snprintf(fname, 1000, "%s/groups_%03d/subcloud_desc_%03d.hdf5", outdir, prevnum, prevnum);
            if(subcloud_write_links(fname, 0, r, num, sp) != 0) {return 2;}
            snprintf(fname, 1000, "%s/groups_%03d/subcloud_prog_%03d.hdf5", outdir, num, num);
            if(subcloud_write_links(fname, 1, r, prevnum, sp) != 0) {return 2;}
            sum.nprev = np; sum.nexact = r.nexact; sum.nlineage = r.nlineage;
        }
    }
    sum.prevnum = prevnum;

    f.time = in.time; f.redshift = in.redshift; f.boxsize = in.boxsize; f.xh = in.xh; f.nselected = sum.nselected; f.mselected = sum.mselected;
    f.nselected_all = in.nselected_all; f.mselected_all = in.mselected_all; f.nsets_searched = sum.nsets; f.nsets_skipped = sum.nskipped; f.nsets_failed = sum.nfailed; f.nlinked = sum.nlinked; f.ngenlimit = ngenlimit;
    f.params = subcloud_param_list(sp, up, tp);
    snprintf(fname, 1000, "%s/groups_%03d/subcloud_tab_%03d.hdf5", outdir, num, num);
    if(subcloud_write(fname, f) != 0) {return 2;}
    sum.nclouds = nc; sum.nmembers = (long long)member.size(); sum.nstars = (long long)inside.size();
    for(long long cl = 0; cl < nc; cl++) {sum.mclouds += f.mass[cl]; if(cl == 0 || f.mass[cl] < sum.mmin) {sum.mmin = f.mass[cl];} if(cl == 0 || f.mass[cl] > sum.mmax) {sum.mmax = f.mass[cl];}}
    return 0;
}

#endif
