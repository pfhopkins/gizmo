/* mechanical_fb_types.h — plain (Kokkos-free) shared type for mechanical_fb.
 *
 * Only MechFBGasDelta lives here so non-GPU translation units (CPU
 * mechanical_fb.cc, mesh/ghost_writeback.cc) can use it without needing to
 * drag in Kokkos / kernel.h. The GPU-facing kernel bodies and the
 * Kokkos-using per-source setup live in mechanical_fb_functions.h, which
 * also includes this header.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
#pragma once

#ifdef GALSF_FB_MECHANICAL

/* Per-gas accumulation struct. Layout is shared across CPU + GPU paths,
 * and across the ghost-writeback MPI reduction. Field additions must update
 * mechfb_gas_delta_{nonzero,zero,add} and the mechfb_writeback_detail
 * callback path in galaxy_sf/mechfb_loop.cc. */
struct MechFBGasDelta
{
    int N_injected;
    int max_source_wakeup;  /* MAX over source events into this receiver of
                             * wakeup_flag_from_timebin(source.TimeBin) -- the wakeup
                             * value. Applied by mechanical_fb.cc's direct-dU
                             * branch as P[j].wakeup = max(P[j].wakeup, ...).
                             * Identity = 0 (no source events yet). Rides
                             * along with N_injected -- mechfb_gas_delta_nonzero
                             * remains gated on N_injected > 0 (every wakeup
                             * accumulation is coupled to a real feedback delta
                             * write, so this field does not create standalone
                             * ghost packets). */
    double m_injected, p_injected[3], KE_injected, TE_injected, Z_injected[NUM_METAL_SPECIES];
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    double Mass_Where_Dust_Shocked;
#endif
#if defined(COSMIC_RAY_FLUID)
    /* CR_dir_weighted accumulates Σ (Σ_bin dEcr) × dir̂ across
     * all sources; host scatter normalizes to a unit vector and projects onto B
     * if MAGNETIC, then applies per-bin flux = CR_energy_injected[k] × c_red(k). */
    double CR_energy_injected[N_CR_PARTICLE_BINS];
#if defined(CRFLUID_EVOLVE_SPECTRUM)
    double CR_number_injected[N_CR_PARTICLE_BINS];
#endif
    double CR_dir_weighted[3];
#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER
    double CR_energy_from_sn; /* the supernova part of the sum over CR_energy_injected, for the ledger */
#endif
#endif
#ifdef RESOLVED_ISM_FB_AFTER_CLOSING_KICK
    int N_injected_sn; /* SN and Ia deposits (mode 0) among N_injected: they repeat the hydro pass */
#endif
#ifdef GALSF_RESOLVEDISM_IA_COMPANION_SHARE
    double Z_ia_conv[NUM_METAL_SPECIES]; /* Type Ia conversion's change of the cell's metal mass per slot (also inside Z_injected) */
    int N_ia_clamped; /* conversions clamped at the cell mass */
    double M_ia_conv; /* gas mass converted to Ia matter in place (its dust goes) */
#endif
};


#endif /* GALSF_FB_MECHANICAL */
