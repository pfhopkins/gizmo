/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* Recombination bill electron factor for per-direction photoionisation (GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS,
   STL-409). Self-contained header shared by photoion_per_direction.cc and test/unit/test_stella_feedback_parity_extensions.cc. */
#ifndef PHOTOION_RECOMB_BILL_H
#define PHOTOION_RECOMB_BILL_H

/* Electron-to-proton ratio n_e / n_H billed in an HII cell: 1.0 by default (pure-H Stromgren convention), or (1 + ABHE)
   under GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS (CHEMISTRYNETWORK=17, where flagged HII cells have He -> He+). */
KOKKOS_INLINE_FUNCTION double photoion_recomb_bill_he_factor(void)
{
#ifdef GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS
    return 1.0 + (double)ABHE;
#else
    return 1.0;
#endif
}

/* Recombinations per second billed for an ionised cell of density rho_cgs and mass M_cgs [1/s]:
   alpha_B * n_e * n_H * V, with n_H = X_H * rho / m_p and n_e = photoion_recomb_bill_he_factor() * n_H. */
KOKKOS_INLINE_FUNCTION double photoion_recomb_bill_cgs(double alpha_B, double X_H, double m_p_cgs, double rho_cgs, double M_cgs)
{
    return alpha_B * photoion_recomb_bill_he_factor() * (X_H * X_H) / (m_p_cgs * m_p_cgs) * rho_cgs * M_cgs;
}

#endif /* PHOTOION_RECOMB_BILL_H */
