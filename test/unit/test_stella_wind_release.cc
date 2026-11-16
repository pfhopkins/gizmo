// Unit test: wind release of one Stella table star (galaxy_sf/resolvedism_wind_lookup.h).
// Table convention: cumulative wind per element on the age grid up to the last grid age before death, all wind
// (elem_ej_wind_total) at the grid ages after death. The star is stepped as resolvedism_fb.cc does (pending =
// cum(age) - injected, injected each step; at death the rest at age = lifetime): over its life it must inject the
// table total per element, and the wind lost after the last grid age must leave between that age and death,
// linearly in log age, at the speed of the last grid age.
#include "test_harness.h"
#include "galaxy_sf/resolvedism_wind_lookup.h"
#include <vector>

namespace {
constexpr int N = 200, NE = 2;
struct Star {
    std::vector<double> la;            // log10 age grid
    std::vector<float> cum, v;         // cum[ia * NE + k], v[ia]
    double lifetime, total[NE];
    int last;                          // last grid age before death
};

Star make_star() {
    Star s;
    s.la.resize(N);
    for(int i = 0; i < N; i++) s.la[i] = 2.0 + 8.3 * i / (N - 1);
    s.last = 120;
    s.lifetime = std::pow(10.0, s.la[s.last] + 0.37 * (s.la[s.last + 1] - s.la[s.last]));
    s.cum.assign(N * NE, 0.f); s.v.assign(N, 0.f);
    const double late[NE] = {2.5, 0.75}, rate[NE] = {0.08, 0.02};
    for(int i = 0; i <= s.last; i++) {
        for(int k = 0; k < NE; k++) s.cum[i * NE + k] = (float)(rate[k] * i);
        s.v[i] = (float)(2000.0 - 5.0 * i);
    }
    for(int k = 0; k < NE; k++) s.total[k] = (double)s.cum[s.last * NE + k] + late[k];
    for(int i = s.last + 1; i < N; i++) for(int k = 0; k < NE; k++) s.cum[i * NE + k] = (float)s.total[k];
    return s;
}

double cum_at(const Star &s, int k, double log_age) {
    return resolvedism_cum_wind_star(&s.cum[k], NE, s.la.data(), N, s.lifetime, s.total[k], log_age);
}
}

TEST_CASE("a star injects the table total per element by its death") {
    Star s = make_star();
    double injected[NE] = {0, 0};
    double t = 1e3;
    while(t < s.lifetime) {                       // uneven steps, as the timebins give them
        for(int k = 0; k < NE; k++) {
            double pending = cum_at(s, k, std::log10(t)) - injected[k];
            if(pending > 0) injected[k] += pending;
        }
        t *= 1.0 + 0.003 * (1 + (int)(t) % 7);
    }
    for(int k = 0; k < NE; k++) {                 // death: the rest at age = lifetime
        double pending = cum_at(s, k, std::log10(s.lifetime)) - injected[k];
        if(pending > 0) injected[k] += pending;
        CHECK_CLOSE(injected[k] / s.total[k], 1.0, 1e-12);
    }
}

TEST_CASE("the late wind leaves between the last grid age and death, linearly in log age") {
    Star s = make_star();
    double lo = s.la[s.last], hi = std::log10(s.lifetime);
    for(double x : {0.0, 0.25, 0.5, 0.9, 1.0})
        for(int k = 0; k < NE; k++) {
            double c_last = s.cum[s.last * NE + k];
            CHECK_CLOSE(cum_at(s, k, lo + x * (hi - lo)), c_last + x * (s.total[k] - c_last), 1e-9);
        }
    for(int k = 0; k < NE; k++)                   // after death: the total (age clamped at the lifetime)
        CHECK_CLOSE(cum_at(s, k, hi + 0.5), s.total[k], 1e-9);
}

TEST_CASE("cumulative wind at the grid ages before death is the table value") {
    Star s = make_star();
    for(int i : {0, 10, 60, s.last})
        for(int k = 0; k < NE; k++) CHECK_CLOSE(cum_at(s, k, s.la[i]), (double)s.cum[i * NE + k], 1e-9);
}

TEST_CASE("the wind speed between the last grid age and death is the last alive one") {
    Star s = make_star();
    double lo = s.la[s.last], hi = std::log10(s.lifetime);
    for(double x : {0.0, 0.5, 1.0})
        CHECK_CLOSE(resolvedism_v_wind_star(s.v.data(), 1, s.la.data(), N, s.lifetime, lo + x * (hi - lo)), (double)s.v[s.last], 1e-9);
    CHECK_CLOSE(resolvedism_v_wind_star(s.v.data(), 1, s.la.data(), N, s.lifetime, s.la[60]), (double)s.v[60], 1e-9);
}

TEST_MAIN()
