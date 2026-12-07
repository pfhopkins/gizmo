/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* Reduced-speed-of-light factor handling at Stella mechanical-feedback cosmic-ray injection
   (GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE, STL-356). Self-contained header shared by mechanical_fb_functions.h and
   test/unit/test_stella_feedback_parity_extensions.cc. */
#ifndef MECHANICAL_FB_CR_SHARE_H
#define MECHANICAL_FB_CR_SHARE_H

/* Effective multiplier applied to (CR_energy_to_inject * f_injected[k]) given the cell's CR transport reduction factor `r`
   returned by evaluate_cr_transport_reductionfactor. By default `inject_cosmic_rays_into_delta` multiplies by `r`; with
   GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE (single CR bin) a reduced factor r in (0, 1) is divided out at injection so the
   full CosmicRay_SNeFraction share of Stella SNe and fast winds enters the CR fluid (transport and losses keep `r`). */
KOKKOS_INLINE_FUNCTION double mechfb_cr_inject_effective_factor(double r)
{
#if defined(GALSF_RESOLVEDISM) && defined(GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE)
    if(r > 0.0 && r < 1.0) {return 1.0;}
#endif
    return r;
}

#endif /* MECHANICAL_FB_CR_SHARE_H */
