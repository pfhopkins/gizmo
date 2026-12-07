/* Standalone driver for the Kokkos kernels of SUBFIND_HBT (src/structure/hbt/hbt_kokkos_kernels.h): needs Kokkos only
   (no MPI, no GIZMO build). For every execution space of the Kokkos install (Serial, OpenMP, and the device if there
   is one) it computes the potential of a particle set and unbinds it through the Kokkos backend, and compares with the
   plain host path (hbt_tree_potential + hbt_unbind) on the same data:
     A  open box, tree walk             N particles (argument 1, default 200000)
     B  periodic box, set across the box face, tree walk        N particles
     C  periodic box, set wider than half the box, direct sum   6000 particles
   The set: a Plummer sphere (80%, sub-virial velocities: bound) and fast interlopers (20%: unbound), two kernel radii,
   10% of the particles with thermal energy.
   Bars. Execution space that reads host memory (Serial, OpenMP): potential, binding energies and the list of bound
   members bitwise identical to the host path (build with -ffp-contract=off so both paths round alike).
   Device: potential within 1e-12 of the host path (largest difference over the largest |potential|); binding energies of
   the members bound in both within 1e-9 (over the largest |energy|); at most 1e-5 N members bound in one and not in the
   other, each with |energy| <= 1e-9 of the largest (a member at the binding threshold).
   Output: one line per case and execution space ending in PASS or FAIL, then "ALL PASS" or "FAILED: n". Exit 0 only if all pass. */
#include <Kokkos_Core.hpp>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <string>
#define NUMDIMS 3
#define GIZMO_GPU_FUNCTION KOKKOS_FUNCTION
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/hbt/hbt_kokkos_kernels.h"

typedef hbt_gizmo_pair_potential kernel_t;

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static double rnd(void)
{   /* splitmix64, uniform in (0, 1) */
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= (z >> 31);
    return ((double)(z >> 11) + 0.5) / 9007199254740992.0;
}
static void rnd_dir(double *v)
{
    const double c = 2 * rnd() - 1, s = sqrt(1 - c * c), ph = 2 * M_PI * rnd();
    v[0] = s * cos(ph); v[1] = s * sin(ph); v[2] = c;
}

struct particle_set {std::vector<double> pos, vel, mass, h, u; long n; double box;};

/* shift: added to every coordinate (then wrapped into the box if box > 0); scale: size of the set */
static void make_set(particle_set &s, long n, double box, double shift, double scale)
{
    s.n = n; s.box = box; s.pos.resize(3 * n); s.vel.resize(3 * n); s.mass.assign(n, 1. / n); s.h.resize(n); s.u.assign(n, 0.);
    rng_state = 0x9E3779B97F4A7C15ULL + (uint64_t)n;
    const long nb = (long)(0.8 * n);
    for(long i = 0; i < n; i++)
    {
        double d[3], w[3]; rnd_dir(d); rnd_dir(w);
        double r, v;
        if(i < nb)
        {   /* Plummer radius from the mass fraction (cut at 0.9: r < 3.7); speed at most 0.3 of the local escape speed */
            const double m = 0.9 * rnd(); r = 1. / sqrt(pow(m, -2. / 3.) - 1.);
            v = 0.3 * sqrt(2.) * pow(1 + r * r, -0.25) * rnd();
        }
        else {r = 5 * pow(rnd(), 1. / 3.); v = 4 + 2 * rnd();}
        for(int k = 0; k < 3; k++)
        {
            double x = scale * r * d[k] + shift;
            if(box > 0) {x = fmod(x, box); if(x < 0) {x += box;}}
            s.pos[3 * i + k] = x; s.vel[3 * i + k] = v * w[k] / sqrt(scale);
        }
        s.h[i] = scale * ((i % 10 == 3) ? 0.05 : 0.02);
        if(i % 10 == 7) {s.u[i] = 0.02 / scale;}
    }
}

static int nfail = 0, ncompared = 0;

struct result {std::vector<double> pot, energy; std::vector<long> bound; int status; double t_pot, t_unbind;};

template <typename Provider>
static void run_path(const particle_set &s, Provider &prov, result &r)
{
    const long n = s.n;
    hbt_particles q; q.pos = s.pos.data(); q.vel = s.vel.data(); q.mass = s.mass.data(); q.h = s.h.data(); q.utherm = s.u.data();
    hbt_tree_params tp = hbt_tree_params_default();
    prov.q = q; prov.box = s.box; prov.phi = kernel_t(); prov.par = tp;
    std::vector<long> all(n); for(long i = 0; i < n; i++) {all[i] = i;}
    r.pot.assign(n, 0.);
    Kokkos::Timer t;
    prov.sum(all.data(), n, all.data(), n, r.pot.data());
    r.t_pot = t.seconds(); t.reset();
    hbt_unbind_params up = hbt_unbind_params_default(); up.box = s.box;
    std::vector<double> pot(n), work(n); std::vector<long> d(all), removed(n); r.energy.assign(n, 0.);
    hbt_unbind_info info;
    const long nb = hbt_unbind(up, q, prov, d.data(), n, pot.data(), r.energy.data(), removed.data(), work.data(), &info);
    r.t_unbind = t.seconds(); r.status = info.status;
    r.bound.assign(d.begin(), d.begin() + nb);
}

template <typename Exec>
static void compare(const char *casename, const particle_set &s, const result &ref)
{
    hbt_offload_potential<hbt_kokkos_backend<kernel_t, Exec>, kernel_t> prov;
    prov.be.phi = kernel_t(); prov.energy_offload_min = 0;
    result r; run_path(s, prov, r);
    const long n = s.n; const bool host = Kokkos::SpaceAccessibility<Exec, Kokkos::HostSpace>::accessible;
    double pmax = 0, dpmax = 0; long pne = 0;
    for(long i = 0; i < n; i++) {pmax = std::max(pmax, fabs(ref.pot[i])); dpmax = std::max(dpmax, fabs(r.pot[i] - ref.pot[i])); pne += (memcmp(&r.pot[i], &ref.pot[i], 8) != 0);}
    std::vector<char> ina(n, 0), inb(n, 0);
    for(long p : ref.bound) {ina[p] = 1;}
    for(long p : r.bound) {inb[p] = 1;}
    double emax = 0, demax = 0, ethr = 0; long ene = 0, nsym = 0;
    for(long i = 0; i < n; i++) {if(ina[i]) {emax = std::max(emax, fabs(ref.energy[i]));}}
    for(long i = 0; i < n; i++)
    {
        if(ina[i] && inb[i]) {demax = std::max(demax, fabs(r.energy[i] - ref.energy[i])); ene += (memcmp(&r.energy[i], &ref.energy[i], 8) != 0);}
        else if(ina[i] != inb[i]) {nsym++; ethr = std::max(ethr, fabs(ina[i] ? ref.energy[i] : r.energy[i]));}
    }
    const double prel = (pmax > 0) ? dpmax / pmax : 0, erel = (emax > 0) ? demax / emax : 0, trel = (emax > 0) ? ethr / emax : 0;
    bool ok;
    if(host) {ok = (pne == 0 && ene == 0 && nsym == 0 && r.bound == ref.bound && r.status == ref.status);}
    else {ok = (prel <= 1e-12 && erel <= 1e-9 && (double)nsym <= 1e-5 * n && trel <= 1e-9 && r.status == ref.status);}
    if(!ok) {nfail++;}
    ncompared++;
    printf("CASE %s exec=%s (%s, concurrency %d) N=%ld: potential max_rel_diff=%.3e values_not_bitwise=%ld; bound host=%ld this=%ld only_in_one=%ld (largest |energy| of those / max %.3e); energy max_rel_diff=%.3e values_not_bitwise=%ld; status %d/%d; time potential %.3f s (host path %.3f), unbinding %.3f s (host path %.3f)  %s\n",
           casename, Exec::name(), host ? "reads host memory: bar bitwise" : "device: bars 1e-12 / 1e-9", Exec().concurrency(), n, prel, pne, (long)ref.bound.size(), (long)r.bound.size(), nsym, trel, erel, ene,
           r.status, ref.status, r.t_pot, ref.t_pot, r.t_unbind, ref.t_unbind, ok ? "PASS" : "FAIL");
}

static void run_case(const char *casename, long n, double box, double shift, double scale)
{
    particle_set s; make_set(s, n, box, shift, scale);
    hbt_tree_potential<kernel_t> host; result ref; run_path(s, host, ref);
    double sum = 0; for(long i = 0; i < n; i++) {sum += ref.pot[i];}
    const long nb = (long)(0.8 * n); long bound_core = 0, bound_fast = 0;
    for(long p : ref.bound) {if(p < nb) {bound_core++;} else {bound_fast++;}}
    printf("CASE %s host path: N=%ld box=%g: sum of potentials %.17g, bound %ld (%ld of the %ld sphere particles, %ld of the %ld interlopers), status %d\n", casename, n, box, sum, (long)ref.bound.size(), bound_core, nb, bound_fast, n - nb, ref.status);
    /* the test is only meaningful if the set is unbound in part and the sphere stays */
    if(!(ref.status == 0 && bound_core > 0.9 * nb && bound_fast < 0.05 * (n - nb))) {printf("CASE %s: the host path did not separate sphere and interlopers  FAIL\n", casename); nfail++;}
#ifdef KOKKOS_ENABLE_SERIAL
    compare<Kokkos::Serial>(casename, s, ref);
#endif
#ifdef KOKKOS_ENABLE_OPENMP
    compare<Kokkos::OpenMP>(casename, s, ref);
#endif
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    compare<Kokkos::DefaultExecutionSpace>(casename, s, ref);
#endif
}

int main(int argc, char **argv)
{
    Kokkos::initialize(argc, argv);
    {
        const long n = (argc > 1 && atol(argv[1]) > 0) ? atol(argv[1]) : 200000;
        printf("hbt_kokkos_driver: Kokkos %d, default execution space %s\n", KOKKOS_VERSION, Kokkos::DefaultExecutionSpace::name());
        run_case("A open box, tree", n, 0., 0., 1.);
        run_case("B periodic box across the face, tree", n, 40., 0., 1.);   /* centre at the box corner: the set wraps on all axes, extent 10 < 20 */
        run_case("C periodic box, wider than half the box, direct sum", 6000, 12., 6., 1.);   /* extent 10 >= 6 */
        if(ncompared == 0) {printf("no execution space of this Kokkos install was compared (Serial, OpenMP, CUDA, HIP, SYCL)\n"); nfail++;}
        if(nfail == 0) {printf("ALL PASS (%d comparisons)\n", ncompared);} else {printf("FAILED: %d\n", nfail);}
    }
    Kokkos::finalize();
    return nfail ? 1 : 0;
}
