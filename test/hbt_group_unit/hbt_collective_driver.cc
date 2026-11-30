/* Driver (STL-548): one synthetic merger-like FOF group processed by the collective path of hbt_collective_mpi.h on all MPI
   ranks, and / or by hbt_process_group on rank 0 alone; time and peak resident memory per rank.
   Usage: hbt_collective_driver N mode [seed]; mode: coll | one | both (both: compares the two results bitwise).
   The group (rank 0, G = 1): main Plummer halo (55% of N, mass 1, scale 1), a second halo (35%, mass 0.6, scale 0.6) at
   distance 3 approaching at 0.5, 200 clumps (5%), 5% of the members at 2 escape speeds of the main halo; previous
   subhaloes: main 1, second 2, clumps 3 .., the fast ones none; 2% of the main halo carry number 2.
   Large sets: above 0.9 N / ranks members (GIZMO's SUBFIND_HBT_LARGE_GROUP_FACTOR with all particles in the group). */
#define NUMDIMS 3
#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/hbt/hbt_group_core.h"
#include "structure/hbt/hbt_collective_mpi.h"

static uint64_t rng_state = 7712611;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}
static void random_direction(double len, double *x)
{
    double z = 2 * rnd() - 1, phi = 2 * M_PI * rnd(), s = sqrt(1 - z * z);
    x[0] = len * s * cos(phi); x[1] = len * s * sin(phi); x[2] = len * z;
}
struct Group {std::vector<double> pos, vel, mass, h, u; std::vector<long long> prev, psize;};
static void plummer(Group &g, long n, double mtot, double a, const double *c, const double *vc, long long prev, long long psize, double ffast)
{
    const double vs = sqrt(mtot / a);
    for(long i = 0; i < n; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double q, gg; do {q = rnd(); gg = 0.1 * rnd();} while(gg > q * q * pow(1 - q * q, 3.5));
        long long pv = prev;
        if(rnd() < ffast) {q = 2.0; pv = HBT_NONE;}
        double x[3], v[3]; random_direction(a * r, x); random_direction(vs * q * sqrt(2.) * pow(1 + r * r, -0.25), v);
        for(int k = 0; k < 3; k++) {g.pos.push_back(x[k] + c[k]); g.vel.push_back(v[k] + vc[k]);}
        g.mass.push_back(mtot / n); g.h.push_back(0.002); g.u.push_back((i % 5 == 0) ? 0.02 * vs * vs : 0.); g.prev.push_back(pv); g.psize.push_back(pv == HBT_NONE ? 0 : psize);
    }
}
static long long peak_kb() {long long kb = 0; char line[256]; FILE *f = fopen("/proc/self/status", "r"); if(f) {while(fgets(line, sizeof(line), f)) {if(!strncmp(line, "VmHWM:", 6)) {kb = atoll(line + 6);}} fclose(f);} return kb;}
static void report_memory(const char *what, int rank, int size)
{
    long long kb = peak_kb(); std::vector<long long> all(size);
    MPI_Gather(&kb, 1, MPI_LONG_LONG, all.data(), 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    if(rank == 0)
    {
        long long mo = 0, sum = 0; for(int r = 0; r < size; r++) {sum += all[r]; if(r > 0 && all[r] > mo) {mo = all[r];}}
        printf("%s: peak resident memory: rank 0 (owner) %.2f GB, largest other rank %.2f GB, sum %.1f GB\n", what, all[0] / 1048576., mo / 1048576., sum / 1048576.); fflush(stdout);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    if(argc < 3) {if(rank == 0) {printf("usage: %s N coll|one|both [seed]\n", argv[0]);} MPI_Finalize(); return 2;}
    const long N = atol(argv[1]); const char *mode = argv[2]; if(argc > 3) {rng_state = (uint64_t)atoll(argv[3]);}
    const bool do_one = !strcmp(mode, "one") || !strcmp(mode, "both"), do_coll = !strcmp(mode, "coll") || !strcmp(mode, "both");
    Group g; std::vector<long> idx;
    double t0 = MPI_Wtime();
    if(rank == 0)
    {
        const double z[3] = {0, 0, 0}, c2[3] = {3, 0.5, 0}, v2[3] = {-0.5, 0.1, 0};
        const long n1 = (long)(0.55 * N), n2 = (long)(0.35 * N), nf = (long)(0.05 * N), nc = N - n1 - n2 - nf;
        plummer(g, n1, 1.0, 1.0, z, z, 1, n1, 0.0); plummer(g, n2, 0.6, 0.6, c2, v2, 2, n2, 0.0);
        for(long i = 0; i < n1; i += 50) {g.prev[i] = 2; g.psize[i] = n2;}
        for(int c = 0; c < 200; c++)
        {
            double cc[3], vc[3]; random_direction(0.5 + 4 * rnd(), cc); random_direction(0.3 * rnd(), vc);
            const long m = nc / 200 + ((c < nc % 200) ? 1 : 0); plummer(g, m, 0.6 * m / N, 0.02, cc, vc, 3 + c, m, 0.0);
        }
        plummer(g, nf, 0.05, 1.0, z, z, HBT_NONE, 0, 1.0);
        /* storage order: shuffled (as members arrive sorted by type and key) */
        const long n = (long)g.mass.size(); std::vector<long> perm(n); for(long i = 0; i < n; i++) {perm[i] = i;}
        for(long i = n - 1; i > 0; i--) {std::swap(perm[i], perm[(long)(rnd() * (i + 1))]);}
        Group s; s.pos.resize(3 * n); s.vel.resize(3 * n); s.mass.resize(n); s.h.resize(n); s.u.resize(n); s.prev.resize(n); s.psize.resize(n);
        for(long i = 0; i < n; i++) {const long p = perm[i]; for(int k = 0; k < 3; k++) {s.pos[3 * i + k] = g.pos[3 * p + k]; s.vel[3 * i + k] = g.vel[3 * p + k];} s.mass[i] = g.mass[p]; s.h[i] = g.h[p]; s.u[i] = g.u[p]; s.prev[i] = g.prev[p]; s.psize[i] = g.psize[p];}
        g = Group(); std::swap(g, s);
        idx.resize(n); for(long i = 0; i < n; i++) {idx[i] = i;}
        printf("group of %ld members on %d ranks; set-up %.1f s\n", n, size, MPI_Wtime() - t0); fflush(stdout);
    }
    hbt_coll_params cp; cp.up = hbt_unbind_params_default(); cp.gp = hbt_group_params_default(); cp.tp = hbt_tree_params_default(); cp.coll_min = (long)(0.9 * N / size);
    hbt_unbind_params upg = cp.up; upg.progress_seconds = 60; upg.progress_min_len = 100000;
    const hbt_gizmo_pair_potential phi{};
    hbt_particles q; if(rank == 0) {q.pos = g.pos.data(); q.vel = g.vel.data(); q.mass = g.mass.data(); q.h = g.h.data(); q.utherm = g.u.data();}
    const long n = (long)g.mass.size();
    hbt_group_result a, b; int rc = 0;
    report_memory("after set-up", rank, size);
    if(do_one)
    {
        MPI_Barrier(MPI_COMM_WORLD); t0 = MPI_Wtime();
        if(rank == 0) {hbt_process_group(cp.gp, upg, cp.tp, q, idx.data(), n, g.prev.data(), g.psize.data(), phi, n, a);}
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank == 0) {printf("one task: %.1f s; %ld subhaloes, largest %ld, %ld candidates, %ld lost, %ld failed\n", MPI_Wtime() - t0, a.nsub(), a.nsub() ? a.len[0] : 0, a.ncand, a.ncand_lost, a.nfail); fflush(stdout);}
        report_memory("after one task", rank, size);
    }
    if(do_coll)
    {
        MPI_Barrier(MPI_COMM_WORLD); t0 = MPI_Wtime();
        if(rank == 0) {hbt_coll_params c0 = cp; c0.up = upg; hbt_group_runner run = hbt_coll_owner(MPI_COMM_WORLD, c0, phi, q); hbt_process_group(cp.gp, upg, cp.tp, q, idx.data(), n, g.prev.data(), g.psize.data(), phi, n, b, &run);}
        else {hbt_coll_serve(MPI_COMM_WORLD, 0, cp, phi);}
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank == 0) {printf("collective (%d ranks, sets above %ld members by all): %.1f s; %ld subhaloes, largest %ld, %ld candidates, %ld lost, %ld failed\n", size, cp.coll_min, MPI_Wtime() - t0, b.nsub(), b.nsub() ? b.len[0] : 0, b.ncand, b.ncand_lost, b.nfail); fflush(stdout);}
        report_memory("after collective", rank, size);
    }
    if(do_one && do_coll && rank == 0)
    {
        long nbad = 0;
        for(long i = 0; i < n; i++) {if(a.sub[i] != b.sub[i] || (a.sub[i] >= 0 && (memcmp(&a.pot[i], &b.pot[i], 8) || memcmp(&a.energy[i], &b.energy[i], 8)))) {nbad++;}}
        const bool same = a.order == b.order && a.len == b.len && a.first == b.first && a.prev_nr == b.prev_nr && a.from_pool == b.from_pool && a.ncand == b.ncand && a.ncand_short == b.ncand_short && a.ncand_lost == b.ncand_lost && a.nfail == b.nfail;
        printf("%s collective vs one task: subhaloes, member order, potentials, energies bitwise equal (members differing: %ld)\n", (same && nbad == 0) ? "PASS" : "FAIL", nbad);
        rc = (same && nbad == 0) ? 0 : 1;
    }
    MPI_Bcast(&rc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return rc;
}
