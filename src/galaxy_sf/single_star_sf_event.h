/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* One single-star formation event: the decision of which stars form, as a pure function (sfr_eff.cc). */
#ifndef GALSF_RESOLVEDISM_SF_EVENT_H
#define GALSF_RESOLVEDISM_SF_EVENT_H
#include <math.h>
#include <vector>
#include "single_star_imf.h"

/* one event of expected stellar mass X [Msun], configured lower IMF end m_min (M_lo = single_star_imf_lower_bound(m_min), as the draws):
   M0 is the first mass-weighted draw (>= M_lo), draw(k) gives draw k >= 1,
   accept(k) the uniform of draw k. n = ceil(X/M_lo) sub-events of X/n keep each acceptance (X/n)/M <= 1, so every formed star
   follows the number IMF; n = 1 is the single draw. Formed masses go to out; returns their number. */
template<class D, class A> static inline int single_star_sf_event(double X, double m_min, double M0, D &&draw, A &&accept, std::vector<double> &out)
{
    out.clear();
    const double M_lo = single_star_imf_lower_bound(m_min);
    long n = (X > M_lo) ? (long)ceil(X / M_lo) : 1;
    for(long k = 0; k < n; k++)
    {
        double M = (k == 0) ? M0 : draw(k);
        if(accept(k) < (X / n) / M) {out.push_back(M);}
    }
    return (int)out.size();
}
#endif
