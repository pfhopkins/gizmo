/* Unit tests of the SUBCLOUD kernels (structure/subcloud/subcloud_core.h, subcloud_track.h):
   T-C1  linking with a per-cell radius against a brute-force union-find (3,000 cells, radii over a factor 30), also
         across a periodic edge; a pair at 0.999 / 1.001 of the pair length; half-period refusal; nearest-point search.
   T-C1b lineage rule: an ancestor counts only for a child born after the previous output (generation bits).
   Prints PASS / FAIL lines; exit 0 only if nothing failed. */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <vector>
#include "structure/subcloud/subcloud_track.h"

static int nfail = 0;
static void check(int ok, const char *what) {printf("%s %s\n", ok ? "PASS" : "FAIL", what); if(!ok) {nfail++;}}
static uint64_t rs = 88172645463325252ULL;
static double rnd(void) {rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.;}
static double gauss(void) {return sqrt(-2. * log(rnd() + 1e-300)) * cos(2. * M_PI * rnd());}

/* smallest index of the group of every point, by brute force: i, j linked if r < max(len_i, len_j) */
static std::vector<long> brute(const std::vector<double> &x, const std::vector<double> &len, double box)
{
    const long n = (long)len.size(); std::vector<long> parent(n);
    for(long i = 0; i < n; i++) {parent[i] = i;}
    auto find = [&parent](long a) {while(parent[a] != a) {a = parent[a];} return a;};
    for(long i = 0; i < n; i++) {for(long j = i + 1; j < n; j++)
    {
        double r2 = 0; for(int k = 0; k < 3; k++) {const double d = hbt_nearest(x[3 * i + k] - x[3 * j + k], box); r2 += d * d;}
        const double l = (len[i] > len[j]) ? len[i] : len[j];
        if(r2 < l * l) {const long a = find(i), b = find(j); if(a < b) {parent[b] = a;} else if(b < a) {parent[a] = b;}}
    }}
    std::vector<long> lab(n); for(long i = 0; i < n; i++) {lab[i] = find(i);}
    return lab;
}
static std::vector<long> labels(const std::vector<long> &group, long ng)
{
    std::vector<long> first(ng, -1), lab(group.size());
    for(size_t i = 0; i < group.size(); i++) {if(first[group[i]] < 0) {first[group[i]] = (long)i;} lab[i] = first[group[i]];}
    return lab;
}

int main(void)
{
    const long n = 3000; std::vector<double> x(3 * n), len(n); std::vector<long> idx(n), group, sizes;
    for(long i = 0; i < n; i++)
    {
        const int c = (int)(i % 30); const double s = 0.1 * pow(30., c / 29.);   /* clump widths 0.1 .. 3 */
        const double cx = 7. * (c % 6), cy = 7. * ((c / 6) % 5), cz = 3. * (c % 4);
        x[3 * i] = cx + s * gauss(); x[3 * i + 1] = cy + s * gauss(); x[3 * i + 2] = cz + s * gauss();
        const double h = 0.3 * s * (0.5 + rnd()); len[i] = (h < 1.0) ? h : 1.0; idx[i] = i;
    }
    double lmin = 1e30, lmax = 0; for(long i = 0; i < n; i++) {if(len[i] < lmin) {lmin = len[i];} if(len[i] > lmax) {lmax = len[i];}}
    check(lmax / lmin >= 30., "T-C1 set-up: linking radii span a factor 30 or more");
    long ng = subcloud_fof(x.data(), len.data(), idx.data(), n, 0., group, sizes);
    const std::vector<long> ref = brute(x, len, 0.);
    check(ng > 1 && labels(group, ng) == ref, "T-C1 partition identical to brute force (open)");
    int sorted = 1; long tot = 0; for(long g = 0; g < ng; g++) {tot += sizes[g]; if(g > 0 && sizes[g] > sizes[g - 1]) {sorted = 0;}}
    check(sorted && tot == n, "T-C1 groups numbered by decreasing size, sizes add up");
    printf("     %ld groups, largest %ld, radii %g .. %g\n", ng, sizes[0], lmin, lmax);
    {   /* the same set shifted across the edge of a periodic box */
        const double box = 400.; std::vector<double> xp(3 * n); std::vector<long> g2, s2;
        for(long i = 0; i < 3 * n; i++) {double v = x[i] + 0.97 * box; if(v >= box) {v -= box;} xp[i] = v;}
        const long ng2 = subcloud_fof(xp.data(), len.data(), idx.data(), n, box, g2, s2);
        check(ng2 == ng && labels(g2, ng2) == ref && s2 == sizes, "T-C1 partition identical across a periodic edge");
        std::vector<double> xw(xp); xw[0] = 0.; xw[3] = 0.5 * box;
        check(subcloud_fof(xw.data(), len.data(), idx.data(), n, box, g2, s2) == -1, "T-C1 a set spanning half the box is refused");
    }
    {   /* pair threshold: the pair length is the larger of the two radii */
        std::vector<double> p = {0, 0, 0, 0.999, 0, 0}, l = {1.0, 0.3}; std::vector<long> id2 = {0, 1}, g2, s2;
        check(subcloud_fof(p.data(), l.data(), id2.data(), 2, 0., g2, s2) == 1, "T-C1 pair at 0.999 of the pair length links");
        p[3] = 1.001;
        check(subcloud_fof(p.data(), l.data(), id2.data(), 2, 0., g2, s2) == 2, "T-C1 pair at 1.001 of the pair length does not link");
        std::swap(l[0], l[1]); p[3] = 0.999;
        check(subcloud_fof(p.data(), l.data(), id2.data(), 2, 0., g2, s2) == 1, "T-C1 the same with the larger radius on the other cell");
    }
    {   /* nearest point */
        subcloud_kdtree t; t.build(x.data(), n); int ok = 1;
        for(int q = 0; q < 300; q++)
        {
            double c[3] = {40. * rnd() - 2., 32. * rnd() - 2., 12. * rnd() - 2.}, r2, b2 = 1e300; long best = -1;
            for(long i = 0; i < n; i++) {double d2 = 0; for(int k = 0; k < 3; k++) {d2 += (x[3 * i + k] - c[k]) * (x[3 * i + k] - c[k]);} if(d2 < b2) {b2 = d2; best = i;}}
            if(t.nearest(c, &r2) != best || r2 != b2) {ok = 0;}
        }
        check(ok, "T-C1 nearest point equal to brute force (300 queries)");
    }
    {   /* lineage rule: member (7, 0) had generation 2 at the previous output; (9, 1) generation 1 */
        hbt_key_t tk[2] = {hbt_key_make(7, 0), hbt_key_make(9, 1)}; long long tg[2] = {2, 1}; int ex;
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(7, 0), 1, &ex) == 0 && ex == 1, "T-C1b own key: found, exact");
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(7, 4), 1, &ex) == 0 && ex == 0, "T-C1b child born after the output (bit 2 >= generation 2): parent's entry");
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(7, 2), 1, &ex) == -1, "T-C1b sibling born before the output (bit 1 < generation 2): no entry");
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(7, 6), 1, &ex) == -1, "T-C1b child of that sibling: no entry");
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(7, 12), 1, &ex) == 0, "T-C1b grandchild through a child born after the output: entry");
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(7, 4), 0, &ex) == -1, "T-C1b lineage off: no entry for a child");
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(9, 3), 1, &ex) == 1 && subcloud_lookup(tk, tg, 2, hbt_key_make(9, 0), 1, &ex) == -1, "T-C1b a member that is itself a child; its parent is not its descendant");
        check(subcloud_lookup(tk, tg, 2, hbt_key_make(8, 4), 1, &ex) == -1, "T-C1b other ID: no entry");
    }
    printf("%d checks failed\n", nfail);
    return nfail ? 1 : 0;
}
