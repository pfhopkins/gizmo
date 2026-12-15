// IMF cut at IMFSampleMinMass and IMFSampleMaxMass: the draws stay inside both cuts and the sub-event split keeps an event's expected mass.
#include <math.h>
#include <stdio.h>
#include <vector>
#include "galaxy_sf/single_star_imf.h"
#include "galaxy_sf/single_star_sf_event.h"

int main()
{
    int fails = 0;
    const double m_min = 20., m_max = 100., X = 50.; // the cuts [Msun]; an event of expected stellar mass X [Msun]
    const long n_expected = (long)ceil(X / m_min), N = 1000000;
    const uint64_t accept_salt = gizmo_loop_rng_salt("imf_lower_bound_accept");
    double sum = 0, sum_draw = 0, Mmin = 1e30, Mmax = 0; long bad_count = 0, n_draw = 0;
    std::vector<double> out;
    for(long e = 0; e < N; e++)
    {
        const uint64_t key = gizmo_rng_combine(12345, (uint64_t)e);
        long calls = 0;
        auto seen = [&](double M) {Mmin = fmin(Mmin, M); Mmax = fmax(Mmax, M); sum_draw += M; n_draw++; return M;};
        auto draw = [&](long k) {return seen(single_star_imf_draw_massweighted(m_min, m_max, gizmo_rng_combine(key, (uint64_t)k), 7));};
        auto accept = [&](long k) {calls++; return gizmo_gpu_rand_double(key, gizmo_rng_event_counter(accept_salt, 7, (uint64_t)k));};
        double M0 = seen(single_star_imf_draw_massweighted(m_min, m_max, key, 7));
        single_star_sf_event(X, m_min, M0, draw, accept, out);
        for(double M : out) {sum += M;}
        if(calls != n_expected) {bad_count++;}
    }
    const double rel = sum / N / X - 1;
    const double mean_ref = ((pow(m_max, 0.7) - pow(m_min, 0.7)) / 0.7) / ((pow(m_min, -0.3) - pow(m_max, -0.3)) / 0.3); // mass-weighted IMF ~ M^-1.3 above 0.5 Msun
    const double rel_draw = sum_draw / n_draw / mean_ref - 1;
    printf("RESULT cuts [%g, %g]: events %ld, sub-events per event %ld expected, %ld events differ; draws %ld in %.4f..%.4f, mean / analytic - 1 = %.2e (bar 2e-3); mean formed mass / X - 1 = %.2e (bar 4e-3)\n",
           m_min, m_max, N, n_expected, bad_count, n_draw, Mmin, Mmax, rel_draw, rel);
    if(bad_count) {printf("NOT MET: sub-event count: %ld events without %ld sub-events\n", bad_count, n_expected); fails++;}
    if(Mmin < m_min || Mmax > m_max) {printf("NOT MET: draws %g..%g outside [%g, %g]\n", Mmin, Mmax, m_min, m_max); fails++;}
    if(fabs(rel_draw) > 2e-3) {printf("NOT MET: mean draw off the mass-weighted IMF by %.3e\n", rel_draw); fails++;}
    if(fabs(rel) > 4e-3) {printf("NOT MET: mean formed mass off X by %.3e\n", rel); fails++;}
    return fails ? 1 : 0;
}
