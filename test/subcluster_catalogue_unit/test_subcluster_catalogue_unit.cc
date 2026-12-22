/* Unit test (T-F1 to T-F5) for the SUBCLUSTER catalogue file (structure/subcluster/subcluster_io.h), the member
   statistics and the tracking of the previous output's clusters (subcluster_track.h). Units pc, km/s, Msun.
   Usage: test_subcluster_catalogue_unit <directory for the test files>. Exit 0 only if every check passes. */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string>
#include <vector>
#include <algorithm>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/subcluster/subcluster_io.h"

static const double GN = 4.30091e-3;
static int nfail = 0;
static void check(const char *name, bool ok, double val, double bar)
{
    printf("%s %s (%.6g, expected %.6g)\n", ok ? "PASS" : "FAIL", name, val, bar);
    if(!ok) {nfail++;}
}

static uint64_t rng_state = 99202611;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}

struct Set
{
    std::vector<double> pos, vel, mass, h, u;
    long n() const {return (long)mass.size();}
    hbt_particles view() const {hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data(); return q;}
    void add(const double *x, const double *v, double m, double hh) {for(int k = 0; k < 3; k++) {pos.push_back(x[k]); vel.push_back(v[k]);} mass.push_back(m); h.push_back(hh); u.push_back(0);}
};
static void random_direction(double len, double *x)
{
    double z = 2 * rnd() - 1, phi = 2 * M_PI * rnd(), s = sqrt(1 - z * z);
    x[0] = len * s * cos(phi); x[1] = len * s * sin(phi); x[2] = len * z;
}
/* virial Plummer sphere about the origin, at rest */
static void add_plummer(Set &s, long nstar, double mstar, double a, double hh)
{
    const double vs = sqrt(GN * nstar * mstar / a), zero[3] = {0, 0, 0};
    for(long i = 0; i < nstar; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double q, g; do {q = rnd(); g = 0.1 * rnd();} while(g > q * q * pow(1 - q * q, 3.5));
        double x[3], v[3]; random_direction(a * r, x); random_direction(vs * q * sqrt(2.) * pow(1 + r * r, -0.25), v);
        (void)zero; s.add(x, v, mstar, hh);
    }
}
static void shift(Set &s, long first, long n, const double *dx, const double *dv) {for(long p = first; p < first + n; p++) {for(int k = 0; k < 3; k++) {s.pos[3 * p + k] += dx[k]; s.vel[3 * p + k] += dv[k];}}}
static std::vector<long> iota(long n) {std::vector<long> d(n); for(long i = 0; i < n; i++) {d[i] = i;} return d;}
static long count_in(const subcluster_catalogue &cat, long c, long lo, long hi) {long k = 0; for(long j = cat.member_offset[c]; j < cat.member_end(c); j++) {if(cat.member[j] >= lo && cat.member[j] < hi) {k++;}} return k;}

struct Run {subcluster_catalogue cat; subcluster_track_result tr;};

/* one host holding all stars of s; prev: the catalogue of the previous output of the same particles (key = index + 1), or NULL */
static Run run(const Set &s, const subcluster_catalogue *prev, int track)
{
    Run r; subcluster_params sp = subcluster_params_default(1.0); sp.track_previous = track;
    hbt_unbind_params up = hbt_unbind_params_default(); up.G = GN;
    const hbt_tree_params tp = hbt_tree_params_default(); const hbt_history_params hp = hbt_history_params_default(); const hbt_gizmo_pair_potential phi;
    const long n = s.n(); std::vector<long> stars = iota(n);
    subcluster_search(sp, up, tp, s.view(), stars.data(), n, (const long *)0, 0, phi, 0, r.cat);
    std::vector<hbt_key_t> pkey(n), tk; std::vector<long long> tsub, trank;
    for(long i = 0; i < n; i++) {pkey[i] = hbt_key_make((uint64_t)i + 1, 0);}
    long long nprev = 0;
    if(prev)
    {
        nprev = prev->ncluster();
        for(long c = 0; c < prev->ncluster(); c++) {for(long j = prev->member_offset[c]; j < prev->member_end(c); j++) {tk.push_back(pkey[prev->member[j]]); tsub.push_back(c); trank.push_back(j - prev->member_offset[c]);}}
        std::vector<long> work(tk.size() + 1); hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data());
    }
    std::vector<std::vector<long> > hs(1, stars), hg(1);
    subcluster_track(sp, up, tp, hp, s.view(), pkey.data(), n, hs, hg, tk.data(), tsub.data(), trank.data(), (long)tk.size(), nprev, phi, r.cat, r.tr);
    return r;
}

int main(int argc, char **argv)
{
    if(argc != 2) {fprintf(stderr, "usage: %s <directory>\n", argv[0]); return 2;}
    const std::string dir = argv[1];

    { /* T-F1: round trip */
        subcluster_file f; const int nc = 7;
        f.time = 0.0677; f.redshift = 13.77; f.boxsize = 1509.; f.nhost_searched = 3; f.nhost_skipped = 2; f.ncandidate = 9; f.ndissolved = 1; f.ninvalid = 1; f.nprevious = 5; f.nrecovered = 1;
        f.previous = "subcluster_tab_012.hdf5";
        subcluster_params sp = subcluster_params_default(6.8e-4); sp.min_stars = 12; hbt_unbind_params up = hbt_unbind_params_default(); up.G = 43007.1;
        f.params = subcluster_param_list(sp, up, hbt_tree_params_default(), hbt_history_params_default());
        sc_int run = 0;
        for(int c = 0; c < nc; c++)
        {
            const sc_int len = 10 + (sc_int)(rnd() * 50);
            f.len.push_back(len); f.offset.push_back(run); run += len; f.nmult.push_back(c % 2); f.host_sub.push_back(c == 3 ? -1 : c); f.host_group.push_back(c / 2); f.prev_nr.push_back(c == 0 ? -1 : c - 1); f.tracked.push_back(c == 5);
            for(const auto &e : subcluster_cluster_doubles()) {(f.*(e.second)).push_back(rnd() * 1e3 - 10);}
            for(int k = 0; k < 3; k++) {f.pos.push_back(1509 * rnd()); f.vel.push_back(100 * (rnd() - 0.5));}
            f.mostbound.push_back((sc_uint)(rnd() * 7e7)); f.mostbound.push_back((sc_uint)(rnd() * 4)); f.host_mostbound.push_back((sc_uint)(rnd() * 7e7)); f.host_mostbound.push_back(0);
            for(sc_int j = 0; j < len; j++) {f.id.push_back((sc_uint)(rnd() * 7e7)); f.child.push_back((sc_uint)(rnd() * 16384));}
        }
        for(int r = 0; r < 3; r++) {f.mcl.push_back(r); f.ma.push_back(5 + r); f.mb.push_back(r ? -(r) : 9); f.msma.push_back(rnd()); f.mecc.push_back(rnd()); f.me.push_back(-rnd());}
        const std::string fn = dir + "/roundtrip.hdf5";
        subcluster_file g;
        const int wb = subcluster_write(fn.c_str(), f), rb = subcluster_read(fn.c_str(), g);
        check("T-F1 written and read without error", wb == 0 && rb == 0, wb + rb, 0);
        check("T-F1 fields differing after the round trip", subcluster_file_differences(f, g) == 0, subcluster_file_differences(f, g), 0);
        check("T-F1 the read parameters carry the written values (MinStars 12, G 43007.1)", g.params.size() == f.params.size() && g.params[1].second == 12 && g.params[14].second == 43007.1, g.params.size() > 14 ? g.params[14].second : 0, 43007.1);
        subcluster_file h = g; h.mass[2] += 1e-9; subcluster_file h2 = g; h2.id[5] += 1; subcluster_file h3 = g; h3.previous = "x";
        check("T-F1 control: a changed mass, member key or string is counted as a difference", subcluster_file_differences(g, h) == 1 && subcluster_file_differences(g, h2) == 1 && subcluster_file_differences(g, h3) == 1, subcluster_file_differences(g, h), 1);
        subcluster_file bad = f; bad.offset[3] += 1;
        check("T-F1 an inconsistent catalogue (offset) is refused by the writer", subcluster_write((dir + "/bad.hdf5").c_str(), bad) != 0, 0, 0);
        subcluster_file e0, e1; e0.params = f.params;
        const int wb0 = subcluster_write((dir + "/empty.hdf5").c_str(), e0), rb0 = subcluster_read((dir + "/empty.hdf5").c_str(), e1);
        check("T-F1 catalogue without clusters: valid file, identical after the round trip", wb0 == 0 && rb0 == 0 && subcluster_file_differences(e0, e1) == 0 && e1.len.empty(), wb0 + rb0, 0);
        check("T-F1 reading a missing file fails", subcluster_read((dir + "/none.hdf5").c_str(), e1) != 0, 0, 0);
        /* analysis columns of a catalogue without clusters (subcluster_gizmo.cc creates them before its cluster loop): written as datasets with zero rows */
        subcluster_file e2; e2.params = f.params; e2.col("ClusterCM", 3); e2.col("ClusterMassYoung", 1);
        const int wb2 = subcluster_write((dir + "/empty_columns.hdf5").c_str(), e2); hsize_t d3[2] = {9, 9}, d1[2] = {9, 9}; int r3 = -1, r1 = -1;
        const hid_t fh = H5Fopen((dir + "/empty_columns.hdf5").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if(fh >= 0 && H5Lexists(fh, "/Cluster/ClusterCM", H5P_DEFAULT) > 0 && H5Lexists(fh, "/Cluster/ClusterMassYoung", H5P_DEFAULT) > 0)
        {
            const hid_t a3 = H5Dopen2(fh, "/Cluster/ClusterCM", H5P_DEFAULT), a1 = H5Dopen2(fh, "/Cluster/ClusterMassYoung", H5P_DEFAULT), s3 = H5Dget_space(a3), s1 = H5Dget_space(a1);
            r3 = H5Sget_simple_extent_dims(s3, d3, NULL); r1 = H5Sget_simple_extent_dims(s1, d1, NULL); H5Sclose(s3); H5Sclose(s1); H5Dclose(a3); H5Dclose(a1);
        }
        if(fh >= 0) {H5Fclose(fh);}
        check("T-F1 catalogue without clusters: analysis columns are datasets of shape (0, 3) and (0)", wb2 == 0 && r3 == 2 && d3[0] == 0 && d3[1] == 3 && r1 == 1 && d1[0] == 0, r3 == 2 ? (double)d3[1] : -1, 3);
    }

    { /* T-F2: statistics */
        subcluster_catalogue cat; cat.nstar = {3, 2}; cat.member_offset = {0, 3}; cat.member = {0, 1, 2, 4, 3};
        const double mass[5] = {1, 2, 1, 3, 1}, val[5] = {1, 2, 5, -1, 7};
        subcluster_stats s; subcluster_member_stats(cat, mass, val, s);
        check("T-F2 mean of {1, 2, 5} with masses {1, 2, 1}", fabs(s.mean[0] - 2.5) < 1e-14, s.mean[0], 2.5);
        check("T-F2 standard deviation", fabs(s.std[0] - 1.5) < 1e-14, s.std[0], 1.5);
        check("T-F2 minimum and maximum", s.min[0] == 1 && s.max[0] == 5, s.max[0], 5);
        check("T-F2 second cluster {7, -1} with masses {1, 3}: mean 1, std sqrt(12)", fabs(s.mean[1] - 1.0) < 1e-14 && fabs(s.std[1] - sqrt(12.)) < 1e-14 && s.min[1] == -1 && s.max[1] == 7, s.std[1], sqrt(12.));
    }

    /* outputs for the tracking tests: A = 300 stars (indices 0..299), B = 100 stars (300..399), softened */
    Set base; add_plummer(base, 300, 1.0, 0.5, 0.28); add_plummer(base, 100, 1.0, 0.4, 0.28);
    const double zero[3] = {0, 0, 0};
    Set out1 = base; {const double dx[3] = {20, 0, 0}; shift(out1, 300, 100, dx, zero);}
    Run r1 = run(out1, NULL, 1);
    check("output 1: two clusters, A first", r1.cat.ncluster() == 2 && count_in(r1.cat, 0, 0, 300) >= 270 && count_in(r1.cat, 1, 300, 400) >= 90, r1.cat.ncluster(), 2);
    check("output 1: no previous catalogue: no progenitors, nothing tracked", r1.tr.prev_nr.size() == 2 && r1.tr.prev_nr[0] == HBT_NONE && r1.tr.prev_nr[1] == HBT_NONE && r1.tr.nrecovered == 0, r1.tr.nrecovered, 0);
    if(r1.cat.ncluster() != 2) {printf("failures=%d\n", nfail + 1); return 1;}

    { /* T-F3: fly-by. B passes 0.6 pc from A's centre at 30 km/s */
        Set s = base; {const double dx[3] = {0.6, 0, 0}, dv[3] = {0, 30, 0}; shift(s, 300, 100, dx, dv);}
        Run off = run(s, &r1.cat, 0), on = run(s, &r1.cat, 1);
        printf("T-F3: without tracking %ld clusters (FOF groups %ld); with tracking %ld clusters, tried %ld, recovered %ld\n", off.cat.ncluster(), off.cat.nfof, on.cat.ncluster(), on.tr.ntried, on.tr.nrecovered);
        check("T-F3 without tracking: one cluster, A's stars, B has no descendant", off.cat.ncluster() == 1 && count_in(off.cat, 0, 0, 300) >= 270 && count_in(off.cat, 0, 300, 400) == 0 && off.tr.desc[1] == HBT_NONE && off.tr.desc[0] == 0, off.cat.ncluster(), 1);
        check("T-F3 with tracking: two clusters", on.cat.ncluster() == 2 && on.tr.nrecovered == 1, on.cat.ncluster(), 2);
        if(on.cat.ncluster() == 2)
        {
            check("T-F3 B recovered: its stars among the members", count_in(on.cat, 1, 300, 400) >= 90 && count_in(on.cat, 1, 0, 300) == 0, count_in(on.cat, 1, 300, 400), 90);
            check("T-F3 B flagged as tracked, A not", on.tr.tracked.size() == 2 && on.tr.tracked[1] == 1 && on.tr.tracked[0] == 0, on.tr.tracked[1], 1);
            check("T-F3 progenitors: A <- A, B <- B; descendants likewise", on.tr.prev_nr[0] == 0 && on.tr.prev_nr[1] == 1 && on.tr.desc[0] == 0 && on.tr.desc[1] == 1, on.tr.prev_nr[1], 1);
            check("T-F3 candidate counts not changed by the recovery attempt", on.cat.ncandidate == off.cat.ncandidate && on.cat.ndissolved == off.cat.ndissolved, on.cat.ndissolved, off.cat.ndissolved);
        }
    }
    { /* T-F3b (review): the same fly-by, but B's most bound star has been captured by A: B then has a descendant by score (A), yet 99 of its stars are free */
        Set s = base; {const double dx[3] = {0.6, 0, 0}, dv[3] = {0, 30, 0}; shift(s, 300, 100, dx, dv);}
        const long pb = r1.cat.member[r1.cat.member_offset[1]];
        for(int k = 0; k < 3; k++) {s.pos[3 * pb + k] = 0.01 * (k + 1); s.vel[3 * pb + k] = 0;}
        Run off = run(s, &r1.cat, 0), on = run(s, &r1.cat, 1);
        check("T-F3b without tracking: B's descendant by score is A's cluster", off.cat.ncluster() == 1 && off.tr.desc[1] == 0 && count_in(off.cat, 0, pb, pb + 1) == 1, off.tr.desc[1], 0);
        check("T-F3b with tracking: B recovered although it had a descendant (free stars outnumber those in the descendant)",
              on.cat.ncluster() == 2 && on.tr.nrecovered == 1 && count_in(on.cat, 1, 300, 400) >= 89 && on.tr.tracked[1] == 1 && on.tr.prev_nr[1] == 1 && on.tr.desc[1] == 1, on.cat.ncluster(), 2);
    }
    { /* T-F4: merger. B at rest inside A */
        Set s = base; {const double dx[3] = {0.2, 0, 0}; shift(s, 300, 100, dx, zero);}
        Run on = run(s, &r1.cat, 1);
        check("T-F4 merger: one cluster with stars of both, nothing recovered", on.cat.ncluster() == 1 && on.tr.nrecovered == 0 && on.tr.ntried == 0 && count_in(on.cat, 0, 0, 300) >= 270 && count_in(on.cat, 0, 300, 400) >= 90, on.cat.ncluster(), 1);
        check("T-F4 both previous clusters have it as descendant; its progenitor is one of them", on.tr.desc[0] == 0 && on.tr.desc[1] == 0 && (on.tr.prev_nr[0] == 0 || on.tr.prev_nr[0] == 1), on.tr.prev_nr[0], 0);
    }
    { /* T-F5: B dissolved: its stars spread over 10 pc at 30 km/s */
        Set s = base;
        for(long p = 300; p < 400; p++) {double x[3], v[3]; random_direction(10 * cbrt(rnd()), x); random_direction(30, v); for(int k = 0; k < 3; k++) {s.pos[3 * p + k] = 20 * (k == 0) + x[k]; s.vel[3 * p + k] = v[k];}}
        Run on = run(s, &r1.cat, 1), off = run(s, &r1.cat, 0);
        check("T-F5 the failed attempt does not change the candidate counts", on.cat.ndissolved == off.cat.ndissolved && on.cat.ncandidate == off.cat.ncandidate && on.cat.ninvalid == off.cat.ninvalid, on.cat.ndissolved, off.cat.ndissolved);
        check("T-F5 dissolved cluster: tried, not recovered, no descendant; A unaffected", on.cat.ncluster() == 1 && on.tr.ntried == 1 && on.tr.nrecovered == 0 && on.tr.desc[1] == HBT_NONE && on.tr.desc[0] == 0 && on.tr.prev_nr[0] == 0, on.tr.ntried, 1);
        check("T-F5 matched stars: every member of the two previous clusters", on.tr.nmatched == r1.cat.nstar[0] + r1.cat.nstar[1], on.tr.nmatched, r1.cat.nstar[0] + r1.cat.nstar[1]);
    }
    { /* T-CT1: cluster trees on hand-written catalogues (independent of the search and of the tracking). Stars = particle indices, key = (index + 1, 0), mass 1.
         Previous clusters (members most bound first): P0 0..29, P1 30..49, P2 50..69, P3 70..89, P4 90..109, P5 110..129.
         Current: C0 = 0..29 (P0 unchanged); C1 = 30..69 (P1 and P2 merged, P1's stars most bound); C2 = 70..81 and C3 = 82..89 + four new stars
         (P3 split, its 12 most bound in C2); P4's stars in no cluster (dissolved); C4 = twelve new stars; C5 = 126..129 + ten new stars (P5's 16 most
         bound are in no cluster: linked through its other members, flagged). */
        const long np = 500; std::vector<hbt_key_t> key(np); std::vector<double> mass(np, 1.);
        for(long i = 0; i < np; i++) {key[i] = hbt_key_make((uint64_t)(i + 1), 0);}
        std::vector<hbt_key_t> tk; std::vector<long long> tsub, trank; const long pfirst[6] = {0, 30, 50, 70, 90, 110}, plen[6] = {30, 20, 20, 20, 20, 20};
        for(int c = 0; c < 6; c++) {for(long j = 0; j < plen[c]; j++) {tk.push_back(key[pfirst[c] + j]); tsub.push_back(c); trank.push_back(j);}}
        std::vector<long> work(tk.size() + 1); const long ndup = hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data());
        subcluster_catalogue cat;
        auto add = [&cat](const std::vector<long> &mem) {cat.member_offset.push_back((long)cat.member.size()); cat.nstar.push_back((long)mem.size()); cat.member.insert(cat.member.end(), mem.begin(), mem.end());};
        auto range = [](long a, long b) {std::vector<long> v; for(long i = a; i < b; i++) {v.push_back(i);} return v;};
        auto join = [](std::vector<long> a, const std::vector<long> &b) {a.insert(a.end(), b.begin(), b.end()); return a;};
        add(range(0, 30)); add(range(30, 70)); add(range(70, 82)); add(join(range(82, 90), range(200, 204))); add(range(300, 312)); add(join(range(126, 130), range(400, 410)));
        subcluster_links L; hbt_history_params hp = hbt_history_params_default();
        subcluster_link(hp, key.data(), mass.data(), cat, tk.data(), tsub.data(), trank.data(), (long)tk.size(), 6, L);
        const long long N = HBT_NONE;
        const long long e_desc[6] = {0, 1, 1, 2, N, 5}, e_fdesc[6] = {0, 1, N, 2, N, 5}, e_nprog[6] = {N, 2, N, N, N, N};
        const long long e_prog[6] = {0, 1, 3, 3, N, 5}, e_fprog[6] = {0, 1, 3, N, N, 5}, e_ndesc[6] = {N, N, 3, N, N, N};
        const char e_dfb[6] = {0, 0, 0, 0, 0, 1}, e_diss[6] = {0, 0, 0, 0, 1, 0};
        int bad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for(int q = 0; q < 6; q++)
        {
            bad[0] += (L.desc[q] != e_desc[q]); bad[1] += (L.first_desc[q] != e_fdesc[q]); bad[2] += (L.next_prog[q] != e_nprog[q]); bad[3] += (L.prog[q] != e_prog[q]);
            bad[4] += (L.first_prog[q] != e_fprog[q]); bad[5] += (L.next_desc[q] != e_ndesc[q]); bad[6] += (L.desc_fallback[q] != e_dfb[q]) + (L.prog_fallback[q] != 0); bad[7] += (L.dissolved[q] != e_diss[q]);
        }
        printf("T-CT1: desc %lld %lld %lld %lld %lld %lld  prog %lld %lld %lld %lld %lld %lld  rows %lld\n", L.desc[0], L.desc[1], L.desc[2], L.desc[3], L.desc[4], L.desc[5], L.prog[0], L.prog[1], L.prog[2], L.prog[3], L.prog[4], L.prog[5], L.nrows);
        check("T-CT1 table built, links computed", ndup == 0 && L.status == 0, L.status, 0);
        check("T-CT1 descendants: unchanged 0, merged 1 and 1, split 2 (the most bound part), dissolved none, core lost 5", bad[0] == 0, bad[0], 0);
        check("T-CT1 progenitors: 0, 1 (the more bound of the merged), 3 and 3 (both parts of the split), new none, 5", bad[3] == 0, bad[3], 0);
        check("T-CT1 progenitor chain of the merger: first P1, next P2", bad[4] == 0 && bad[2] == 0, bad[4] + bad[2], 0);
        check("T-CT1 descendant chain of the split: first C2, next C3", bad[1] == 0 && bad[5] == 0, bad[1] + bad[5], 0);
        check("T-CT1 only the cluster whose tracked members are gone is linked by fallback", bad[6] == 0, bad[6], 0);
        check("T-CT1 dissolved flag: only the cluster without descendant", bad[7] == 0, bad[7], 0);
        check("T-CT1 rows = members with a previous cluster (30 + 40 + 12 + 8 + 4)", L.nrows == 94, (double)L.nrows, 94);
        /* without fallback the cluster that lost its core has no descendant and counts as dissolved */
        hbt_history_params h0 = hp; h0.fallback = 0; subcluster_links L0;
        subcluster_link(h0, key.data(), mass.data(), cat, tk.data(), tsub.data(), trank.data(), (long)tk.size(), 6, L0);
        check("T-CT1 control without fallback: P5 has no descendant and is flagged dissolved; the others as before", L0.desc[5] == N && L0.dissolved[5] == 1 && L0.desc[3] == 2 && L0.desc[2] == 1 && L0.prog[5] == 5, (double)L0.desc[5], (double)N);
        /* the same clusters given in another order: links follow the renumbering (C order reversed) */
        subcluster_catalogue rev; cat.member_offset.push_back((long)cat.member.size());
        for(int c = 5; c >= 0; c--) {rev.member_offset.push_back((long)rev.member.size()); rev.nstar.push_back(cat.nstar[c]); rev.member.insert(rev.member.end(), cat.member.begin() + cat.member_offset[c], cat.member.begin() + cat.member_offset[c + 1]);}
        subcluster_links LR; subcluster_link(hp, key.data(), mass.data(), rev, tk.data(), tsub.data(), trank.data(), (long)tk.size(), 6, LR);
        int badr = 0; for(int q = 0; q < 6; q++) {badr += (LR.desc[q] != (e_desc[q] == N ? N : 5 - e_desc[q])) + (LR.prog[5 - q] != e_prog[q]) + (LR.dissolved[q] != e_diss[q]);}
        check("T-CT1 current clusters numbered in reverse: the same links under the renumbering", badr == 0, badr, 0);
        /* files */
        const std::string dn = dir + "/subcluster_desc_test.hdf5", pn = dir + "/subcluster_prog_test.hdf5";
        check("T-CT2 link files written", subcluster_write_links(dn.c_str(), pn.c_str(), L, 6, 6, 3, 4) == 0, 0, 0);
    }
    { /* T-CT3: no lineage rule for stars. Gas cell (100, 0) spawned star (100, 1) and then became star (100, 0) itself. Previous cluster A: stars
         (100..109, 0). Now: C0 = A unchanged; C1 = star (100, 1), which existed outside every cluster at the previous output, and nine new stars;
         star (101, 1), another such sibling, is in no cluster. A key descending from a member's key is no member: C1 has no progenitor. */
        std::vector<hbt_key_t> tk; std::vector<long long> tsub, trank;
        for(int i = 0; i < 10; i++) {tk.push_back(hbt_key_make(100 + i, 0)); tsub.push_back(0); trank.push_back(i);}
        std::vector<long> work(tk.size() + 1); hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data());
        const long n = 21; std::vector<hbt_key_t> key(n); Set s; const double zero3[3] = {0, 0, 0};
        for(long i = 0; i < n; i++) {const double x[3] = {(i < 10 ? 0. : (i < 20 ? 1000. : 2000.)) + 0.01 * i, 0, 0}; s.add(x, zero3, 1., 0.1);}
        for(int i = 0; i < 10; i++) {key[i] = hbt_key_make(100 + i, 0);}
        key[10] = hbt_key_make(100, 1); for(int i = 11; i < 20; i++) {key[i] = hbt_key_make(200 + i, 0);}
        key[20] = hbt_key_make(101, 1);
        subcluster_catalogue cat;
        for(int c = 0; c < 2; c++) {cat.member_offset.push_back(10 * c); cat.nstar.push_back(10); for(int i = 0; i < 10; i++) {cat.member.push_back(10 * c + i);}}
        const hbt_history_params hp = hbt_history_params_default();   /* lineage = 1, as for the subhaloes: must make no difference here */
        subcluster_links L; subcluster_link(hp, key.data(), s.mass.data(), cat, tk.data(), tsub.data(), trank.data(), (long)tk.size(), 1, L);
        subcluster_params sp = subcluster_params_default(1.0); sp.track_previous = 0; hbt_unbind_params up = hbt_unbind_params_default(); up.G = GN;
        std::vector<std::vector<long> > hs(1, iota(n)), hg(1); subcluster_track_result tr; subcluster_catalogue c2 = cat;
        subcluster_track(sp, up, hbt_tree_params_default(), hp, s.view(), key.data(), n, hs, hg, tk.data(), tsub.data(), trank.data(), (long)tk.size(), 1, hbt_gizmo_pair_potential(), c2, tr);
        printf("T-CT3: link file: progenitor of C1 %lld, rows %lld, descendant of A %lld; catalogue: previous number of C1 %lld, stars matched %ld\n", L.prog[1], L.nrows, L.desc[0], tr.prev_nr[1], tr.nmatched);
        check("T-CT3 link file: the cluster holding a member's earlier sibling has no progenitor", L.prog[1] == HBT_NONE && L.first_prog[1] == HBT_NONE, (double)L.prog[1], (double)HBT_NONE);
        check("T-CT3 link file: rows = the ten members of A, none through an ancestor", L.nrows == 10, (double)L.nrows, 10);
        check("T-CT3 link file: A keeps its descendant and stays the progenitor of C0", L.desc[0] == 0 && L.prog[0] == 0 && L.next_desc[0] == HBT_NONE, (double)L.desc[0], 0);
        check("T-CT3 catalogue: the same cluster has no previous number", tr.prev_nr.size() == 2 && tr.prev_nr[1] == HBT_NONE && tr.prev_nr[0] == 0, (double)tr.prev_nr[1], (double)HBT_NONE);
        check("T-CT3 matched stars: the ten members of A, not their siblings in or outside a cluster", tr.nmatched == 10, tr.nmatched, 10);
        double lin = -1; for(const auto &pp : subcluster_param_list(sp, up, hbt_tree_params_default(), hp)) {if(pp.first == "TrackLineage") {lin = pp.second;}}
        check("T-CT3 the catalogue's TrackLineage parameter says so (0)", lin == 0, lin, 0);
    }
    { /* T-CT4: the catalogue's previous number is the progenitor of the link file. Previous cluster A: stars 100..139. Now one cluster of 60 stars whose
         20 most bound are new (500..519) and whose ranks 20..59 are A: none of its 16 tracked members was in A, so its progenitor is found only by the
         fallback over all shared members. Second case: equal scores, P0 has the lower number, P1 shares more mass. */
        std::vector<hbt_key_t> tk; std::vector<long long> tsub, trank;
        for(int i = 0; i < 40; i++) {tk.push_back(hbt_key_make(100 + i, 0)); tsub.push_back(0); trank.push_back(i);}
        std::vector<long> work(tk.size() + 1); hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data());
        const long n = 60; std::vector<hbt_key_t> key(n); Set s; const double zero3[3] = {0, 0, 0};
        for(long i = 0; i < n; i++) {const double x[3] = {0.01 * i, 0, 0}; s.add(x, zero3, 1., 0.1); key[i] = (i < 20) ? hbt_key_make(500 + i, 0) : hbt_key_make(100 + (i - 20), 0);}
        subcluster_catalogue cat; cat.member_offset.push_back(0); cat.nstar.push_back(n); cat.member = iota(n);
        const hbt_history_params hp = hbt_history_params_default(); subcluster_params sp = subcluster_params_default(1.0); sp.track_previous = 0;
        hbt_unbind_params up = hbt_unbind_params_default(); up.G = GN;
        subcluster_links L; subcluster_link(hp, key.data(), s.mass.data(), cat, tk.data(), tsub.data(), trank.data(), (long)tk.size(), 1, L);
        std::vector<std::vector<long> > hs(1, iota(n)), hg(1); subcluster_track_result tr; subcluster_catalogue c2 = cat;
        subcluster_track(sp, up, hbt_tree_params_default(), hp, s.view(), key.data(), n, hs, hg, tk.data(), tsub.data(), trank.data(), (long)tk.size(), 1, hbt_gizmo_pair_potential(), c2, tr);
        printf("T-CT4: catalogue previous number %lld; link file progenitor %lld (by fallback %d); descendant of A: tracking %lld, link file %lld\n", tr.prev_nr[0], L.prog[0], (int)L.prog_fallback[0], tr.desc[0], L.desc[0]);
        check("T-CT4 link file: the cluster's progenitor is A, found by the fallback", L.status == 0 && L.prog[0] == 0 && L.prog_fallback[0] == 1, (double)L.prog[0], 0);
        check("T-CT4 catalogue: the previous number is the link file's progenitor", tr.status == 0 && tr.prev_nr.size() == 1 && tr.prev_nr[0] == L.prog[0], (double)tr.prev_nr[0], (double)L.prog[0]);
        check("T-CT4 the descendant the recovery uses is unchanged (A's tracked members are in the cluster)", tr.desc[0] == 0, (double)tr.desc[0], 0);
        /* equal scores: current cluster = star 1 of P0 (mass 1), star 1 of P1 (mass 5); P0 = {900, 901}, P1 = {910, 911}; its two members have ranks 0 and 1 */
        std::vector<hbt_key_t> tk2 = {hbt_key_make(900, 0), hbt_key_make(901, 0), hbt_key_make(910, 0), hbt_key_make(911, 0)}; std::vector<long long> ts2 = {0, 0, 1, 1}, tr2 = {0, 1, 0, 1};
        std::vector<long> work2(5); hbt_history_build(tk2.data(), ts2.data(), tr2.data(), 4, work2.data());
        Set e; const double xa[3] = {0, 0, 0}, xb[3] = {0.01, 0, 0}; e.add(xa, zero3, 1., 0.1); e.add(xb, zero3, 5., 0.1); std::vector<hbt_key_t> ke = {hbt_key_make(901, 0), hbt_key_make(911, 0)};
        subcluster_catalogue ce; ce.member_offset.push_back(0); ce.nstar.push_back(2); ce.member = iota(2);
        hbt_history_params he = hp; he.exponent = 0;   /* weight independent of the rank: both previous clusters score the same */
        subcluster_links Le; subcluster_link(he, ke.data(), e.mass.data(), ce, tk2.data(), ts2.data(), tr2.data(), 4, 2, Le);
        std::vector<std::vector<long> > hse(1, iota(2)); subcluster_track_result te; subcluster_catalogue ce2 = ce;
        subcluster_track(sp, up, hbt_tree_params_default(), he, e.view(), ke.data(), 2, hse, hg, tk2.data(), ts2.data(), tr2.data(), 4, 2, hbt_gizmo_pair_potential(), ce2, te);
        printf("T-CT4: equal scores: catalogue previous number %lld; link file progenitor %lld\n", te.prev_nr[0], Le.prog[0]);
        check("T-CT4 equal scores: the link file takes the previous cluster sharing more mass", Le.prog[0] == 1, (double)Le.prog[0], 1);
        check("T-CT4 equal scores: the catalogue names the same cluster", te.prev_nr[0] == Le.prog[0], (double)te.prev_nr[0], (double)Le.prog[0]);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
