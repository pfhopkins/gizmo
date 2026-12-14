// IMF lower end above the sampled range: the draws and the sub-event count use one lower bound, so an event keeps its expected mass.
#include <math.h>
#include <stdio.h>
#include <vector>
#include "galaxy_sf/single_star_sf_event.h"

int main()
{
    int fails = 0;
    const double cases[4][2] = {{1000., 346.5}, {0.01, 0.08}, {1., 1.}, {NAN, 0.08}};
    for(auto &c : cases)
    {
        double lo = single_star_imf_lower_bound(c[0]);
        printf("RESULT lower bound for %g: %.10g (expected %g)\n", c[0], lo, c[1]);
        if(fabs(lo - c[1]) > 1e-12 * c[1]) {printf("NOT MET: lower bound for %g\n", c[0]); fails++;}
    }
    const double m_min = 1000., X = 351.; // a configured lower end above 350; an event of expected stellar mass X [Msun]
    const double lo = single_star_imf_lower_bound(m_min);
    const long n_expected = (long)ceil(X / lo), N = 1000000;
    const uint64_t accept_salt = gizmo_loop_rng_salt("imf_lower_bound_accept");
    double sum = 0, Mmin = 1e30, Mmax = 0; long bad_count = 0;
    std::vector<double> out;
    for(long e = 0; e < N; e++)
    {
        const uint64_t key = gizmo_rng_combine(12345, (uint64_t)e);
        long calls = 0;
        auto draw = [&](long k) {double M = single_star_imf_draw_massweighted(m_min, gizmo_rng_combine(key, (uint64_t)k), 7); Mmin = fmin(Mmin, M); Mmax = fmax(Mmax, M); return M;};
        auto accept = [&](long k) {calls++; return gizmo_gpu_rand_double(key, gizmo_rng_event_counter(accept_salt, 7, (uint64_t)k));};
        double M0 = single_star_imf_draw_massweighted(m_min, key, 7); Mmin = fmin(Mmin, M0); Mmax = fmax(Mmax, M0);
        single_star_sf_event(X, m_min, M0, draw, accept, out);
        for(double M : out) {sum += M;}
        if(calls != n_expected) {bad_count++;}
    }
    const double rel = sum / N / X - 1;
    printf("RESULT m_min %g: events %ld, sub-events per event %ld expected, %ld events differ; draws %.4f..%.4f; mean formed mass / X - 1 = %.2e (bar 4e-3)\n",
           m_min, N, n_expected, bad_count, Mmin, Mmax, rel);
    if(bad_count) {printf("NOT MET: sub-event count: %ld events without %ld sub-events\n", bad_count, n_expected); fails++;}
    if(Mmin < lo || Mmax > SINGLE_STAR_IMF_MASS_MAX) {printf("NOT MET: draws %g..%g outside [%g, %g]\n", Mmin, Mmax, lo, SINGLE_STAR_IMF_MASS_MAX); fails++;}
    if(fabs(rel) > 4e-3) {printf("NOT MET: mean formed mass off X by %.3e\n", rel); fails++;}
    return fails ? 1 : 0;
}
