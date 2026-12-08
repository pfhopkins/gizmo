/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* Net-yield birth-composition swap for single-star SN, AGB and wind ejecta (GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION,
   STL-403). Self-contained header so both single_star_feedback.cc and test/unit/test_stella_feedback_parity_extensions.cc
   exercise the exact same implementation. */
#ifndef GALSF_RESOLVEDISM_EJECTA_COMPOSITION_H
#define GALSF_RESOLVEDISM_EJECTA_COMPOSITION_H

#if defined(GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION)
/* Swaps the yield table's assumed initial composition X_init(logZ) for the star's actual birth element mass fractions
   stored in `star_slots` (P[i].Metallicity):
       m_k += M_ej * (X_star,k - X_init,k(Z))
   Slots driven below zero by CNO/nuclear destruction exceeding X_star,k are clipped to zero, and the remaining positive
   slots are scaled by one common factor so sum_k m_k == M_ej is preserved to round-off. Returns the clipped mass (same
   units as m_k). */
KOKKOS_INLINE_FUNCTION double single_star_ejecta_birth_composition(
    const StellarTablesView &T, const MyFloat *star_slots, double logZ, double *m_k)
{
    double Mej = 0, sum = 0, clip = 0;
    for(int k = 0; k < STBL_NELEM; k++) {Mej += m_k[k];}
    if(!(Mej > 0)) {return 0;}
    double x_star[STBL_NELEM];
    stellar_element_abundance_from_slots(star_slots, x_star);
    for(int k = 0; k < STBL_NELEM; k++) {
        m_k[k] += Mej * (x_star[k] - stbl_X_init(T, logZ, k));
        if(m_k[k] < 0) {clip -= m_k[k]; m_k[k] = 0;}
        sum += m_k[k];
    }
    if(sum > 0) {
        double f = Mej / sum;
        for(int k = 0; k < STBL_NELEM; k++) {m_k[k] *= f;}
    }
    return clip;
}
#endif

#endif /* GALSF_RESOLVEDISM_EJECTA_COMPOSITION_H */
