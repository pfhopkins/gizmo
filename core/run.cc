#include <mpi.h>
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <ctype.h>
#include <vector>
#include <float.h>

#include "../declarations/allvars.h"
#include "../mesh/kernel.h"   /* kernel_gravity: softened-potential metric in incode_total_energy */
#include "../core/proto.h"

/* mbary_step_checkpoint: always-on mass-balance leak locator.  Logs to
 * <OutputDir>/mass_balance_steps.txt one line per checkpoint where EITHER
 * M_bary (total baryonic mass) OR M_Z (total gas metal mass) deviates from
 * the previous call by more than 1e-14 fractional.  M_Z change between
 * pre/post_diff_unpack catches metal-diffusion leaks; M_bary change at any
 * tag catches mass leaks.  Use it to bracket suspect operations.
 * M_Z_ledger = gas + star/remnant + in-flight diffusion metals - net yields; constant to roundoff.
 * Element ledger (mass_balance_elements.txt): the same closure for every Metallicity slot, in the same reduce. */
static double MbaryOutflow = 0; /* gas + star mass that left through an outflow boundary on this rank [code mass] */
#ifdef METALS
static double MbaryElemOutflow[NUM_METAL_SPECIES]; /* per-slot mass that left through an outflow boundary [code mass] */
#endif
void mbary_book_outflow(int i)
{
    if(P[i].Mass <= 0) {return;}
    if(P[i].Type == 0 || P[i].Type == 4) {
        #pragma omp atomic
        MbaryOutflow += P[i].Mass;
    }
#ifdef METALS
    if(P[i].Type == 0 || P[i].Type == 4 || P[i].Type == 5) {
        for(int m = 0; m < NUM_METAL_SPECIES; m++) {
            #pragma omp atomic
            MbaryElemOutflow[m] += P[i].Mass * P[i].Metallicity[m];
        }
    }
#endif
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS)
    if(P[i].Type == 0) {
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        for(int c = 0; c < N_METAL_ORIGIN_SLOTS; c++) {
#else
        for(int c = 0; c < 4; c++) {
#endif
            #pragma omp atomic
            CumulOriginFromGas[c] += P[i].Mass * CellP[i].MetalMassFrom[c];
        }
    }
#endif
}
/* a particle's remaining mass removed by the code (the deposit residue of a fully disrupted star, STL-407): booked with the outflow, as gone */
void mbary_book_removed(int i)
{
    mbary_book_outflow(i);
}

static long long mbary_ncalls = 0; /* checkpoints so far, same on all tasks (each is collective) */
void mbary_step_checkpoint(const char *tag)
{
    mbary_ncalls++;
    /* the scalar ledgers are summed in long double and reduced as MPI_LONG_DOUBLE: their terms (~1e-8 of metals after a big
     * SN) cancel to a much smaller total, which a double sum resolves only to the spacing of doubles near the terms */
    static long double last_M_tot = -1.0;
    static long double last_M_Z   = -1.0;
#ifdef GALSF_RESOLVEDISM_DUST
    static long double last_M_dust = -1.0;
#endif
    static long double last_M_L = -1.0;
    static long long call_count = 0;
    int i;
    long double M_gas_loc = 0, M_star_loc = 0, M_Z_loc = 0;
    long double ml_loc[3] = {0, 0, 0}; /* metal ledger: star+remnant metals, in-flight diffusion metals, net yields */
#ifdef GALSF_RESOLVEDISM_DUST
    long double M_dust_loc = 0;
#endif
    for(i = 0; i < NumPart; i++) {
        if(P[i].Mass <= 0) continue;
        if(P[i].Type == 0) {
            M_gas_loc += P[i].Mass;
#if defined(METALS)
            M_Z_loc += (long double)P[i].Mass * P[i].Metallicity[0];  /* gas metal mass = Σ M·Met[0] */
#endif
#ifdef GALSF_RESOLVEDISM_DUST
            /* Dust is a PARTITION of the metals (Met[k] includes dust-locked atoms),
             * so a dust diffusion leak is invisible in M_Z and M_bary — it only
             * relabels dust-phase mass as gas-phase.  Track Σ M·ΣDust separately:
             * must be constant across post_diff_unpack; changes legitimately at
             * FB (yields/shock destruction) and sputtering checkpoints. */
            {int kd; double dsum = 0; for(kd = 0; kd < NUM_RESOLVEDISM_DUST; kd++) {dsum += CellP[i].Dust[kd];}
             M_dust_loc += (long double)P[i].Mass * dsum;}
#endif
        }
        else if(P[i].Type == 4) {
            M_star_loc += P[i].Mass;
        }
#if defined(METALS)
        if(P[i].Type == 4 || P[i].Type == 5) {ml_loc[0] += (long double)P[i].Mass * P[i].Metallicity[0];}
#endif
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
        if(P[i].Type == 0) {ml_loc[1] += CellP[i].Dyield_pending[0];}
#endif
    }
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
    if(strcmp(tag, "pre_diff_unpack") == 0) {for(int j : ActiveParticleList) {if(P[j].Type == 0 && P[j].Mass > 0) {ml_loc[1] += CellP[j].Dyield[0];}}} /* walked, not yet unpacked */
#endif
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS)
    ml_loc[2] = CumulMetalYieldToGas - CumulMetalEjectedFromStars;
#endif
#if defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
    enum {EL_GAS, EL_STAR, EL_FLIGHT, EL_OUT, EL_NET, EL_N}; /* per slot: gas, stars + remnants, in-flight diffusion, outflow, booked net yield */
    const int NRED0 = 9 + EL_N * NUM_METAL_SPECIES;
#else
    const int NRED0 = 9;
#endif
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS)
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    const int NL = N_METAL_ORIGIN_SLOTS, NRED = NRED0 + 3 * NL + 5; /* metal-origin ledger: per channel gas, booked in, taken out; cells with labels above Z, with a label below zero, the excess mass; cells with fresh yields above Z, with recycled fractions outside 1 >= rec1 >= rec2 .. >= 0 */
#else
    const int NRED = NRED0 + 15; /* metal-origin ledger: per channel gas, booked in, taken out; cells with labels above Z, with a label below zero, the excess mass */
#endif
#else
    const int NRED = NRED0;
#endif
    static int ld_checked = 0;
    if(!ld_checked) {
        ld_checked = 1; int sz = 0; MPI_Type_size(MPI_LONG_DOUBLE, &sz);
        if(sz != (int)sizeof(long double)) {if(ThisTask == 0) {printf("mass trace: MPI_LONG_DOUBLE has %d bytes, long double %d\n", sz, (int)sizeof(long double));} endrun(8731);}
        if(LDBL_MANT_DIG <= DBL_MANT_DIG && ThisTask == 0) {printf("WARNING: long double is not wider than double here: the mass-trace ledgers round at double precision\n");}
    }
    std::vector<long double> red_loc(NRED, 0.0L), red(NRED, 0.0L); /* one reduction per checkpoint */
    red_loc[0] = ml_loc[0]; red_loc[1] = ml_loc[1]; red_loc[2] = ml_loc[2]; red_loc[3] = M_gas_loc; red_loc[4] = M_star_loc; red_loc[5] = M_Z_loc;
#ifdef GALSF_RESOLVEDISM_DUST
    red_loc[6] = M_dust_loc;
#endif
    red_loc[7] = MbaryOutflow;
#ifdef METALS
    red_loc[8] = MbaryElemOutflow[0]; /* metals gone through an outflow boundary */
#endif
#if defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
    {
        std::vector<double> el_d(EL_N * NUM_METAL_SPECIES, 0.0); /* the element ledger sums in double, as before */
        double *el = el_d.data();
        for(i = 0; i < NumPart; i++) {
            if(P[i].Mass <= 0) {continue;}
            int c = (P[i].Type == 0) ? EL_GAS : ((P[i].Type == 4 || P[i].Type == 5) ? EL_STAR : -1);
            if(c < 0) {continue;}
            for(int m = 0; m < NUM_METAL_SPECIES; m++) {el[c * NUM_METAL_SPECIES + m] += P[i].Mass * P[i].Metallicity[m];}
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
            if(P[i].Type == 0) {for(int m = 0; m < NUM_METAL_SPECIES; m++) {el[EL_FLIGHT * NUM_METAL_SPECIES + m] += CellP[i].Dyield_pending[m];}}
#endif
        }
#ifdef TURB_DIFF_METALS_EXACT_CONSERVATION
        if(strcmp(tag, "pre_diff_unpack") == 0) {for(int j : ActiveParticleList) {if(P[j].Type == 0 && P[j].Mass > 0) {for(int m = 0; m < NUM_METAL_SPECIES; m++) {el[EL_FLIGHT * NUM_METAL_SPECIES + m] += CellP[j].Dyield[m];}}}}
#endif
        for(int m = 0; m < NUM_METAL_SPECIES; m++) {
            el[EL_OUT * NUM_METAL_SPECIES + m] = MbaryElemOutflow[m];
#ifdef GALSF_RESOLVEDISM_FB
            el[EL_NET * NUM_METAL_SPECIES + m] = CumulElemToGas[m] - CumulElemFromStars[m];
#endif
        }
        for(int q = 0; q < EL_N * NUM_METAL_SPECIES; q++) {red_loc[9 + q] = el_d[q];}
    }
#endif
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS)
    for(i = 0; i < N_gas; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
        double fsum = 0; int neg = 0;
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        double fresh = 0; int rbad = 0;
        for(int c = 0; c < NL; c++) {red_loc[NRED0 + c] += (long double)P[i].Mass * CellP[i].MetalMassFrom[c]; if(c < 4) {fsum += CellP[i].MetalMassFrom[c];} else if(c < 8) {fresh += CellP[i].MetalMassFrom[c];} if(CellP[i].MetalMassFrom[c] < 0) {neg = 1;}}
        if(fsum > P[i].Metallicity[0] + 1.0e-12) {red_loc[NRED0 + 3 * NL] += 1; red_loc[NRED0 + 3 * NL + 2] += (long double)P[i].Mass * (fsum - P[i].Metallicity[0]);} /* more labelled metal than metal */
        red_loc[NRED0 + 3 * NL + 1] += neg;
        if(fresh > P[i].Metallicity[0] + 1.0e-12) {red_loc[NRED0 + 3 * NL + 3] += 1;} /* more fresh yields than metal (STL-485b) */
        for(int c = 8; c < NL; c++) {if(CellP[i].MetalMassFrom[c] > ((c == 8) ? 1.0 : CellP[i].MetalMassFrom[c-1]) + 1.0e-12 || CellP[i].MetalMassFrom[c] < -1.0e-12) {rbad = 1;}}
        red_loc[NRED0 + 3 * NL + 4] += rbad;
#else
        for(int c = 0; c < 4; c++) {red_loc[NRED0 + c] += (long double)P[i].Mass * CellP[i].MetalMassFrom[c]; fsum += CellP[i].MetalMassFrom[c]; if(CellP[i].MetalMassFrom[c] < 0) {neg = 1;}}
        if(fsum > P[i].Metallicity[0] + 1.0e-12) {red_loc[NRED0 + 12] += 1; red_loc[NRED0 + 14] += (long double)P[i].Mass * (fsum - P[i].Metallicity[0]);} /* more labelled metal than metal */
        red_loc[NRED0 + 13] += neg;
#endif
    }
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
    for(int c = 0; c < NL; c++) {red_loc[NRED0 + NL + c] = CumulOriginToGas[c]; red_loc[NRED0 + 2 * NL + c] = CumulOriginFromGas[c];}
#else
    for(int c = 0; c < 4; c++) {red_loc[NRED0 + 4 + c] = CumulOriginToGas[c]; red_loc[NRED0 + 8 + c] = CumulOriginFromGas[c];}
#endif
#endif
    MPI_Reduce(red_loc.data(), red.data(), NRED, MPI_LONG_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD); /* only rank 0 reads the sums */
    long double ml[3] = {red[0], red[1], red[2]};
    long double M_gas = red[3], M_star = red[4], M_Z = red[5];
#ifdef GALSF_RESOLVEDISM_DUST
    long double M_dust = red[6];
#endif
    long double M_tot = M_gas + M_star + red[7]; /* baryons in the box plus those gone through an outflow boundary */
    long double M_L = M_Z + ml[0] + ml[1] + red[8] - ml[2];
#if defined(GALSF_RESOLVEDISM_FB) && defined(METALS)
    if(ThisTask == 0) { /* metal-origin ledger per channel: L = gas - booked in + taken out, constant to round-off (STL-336) */
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        static long double last_OL[N_METAL_ORIGIN_SLOTS]; static int have_OL = 0; static double last_above = 0, last_neg = 0, last_fresh = 0, last_rbad = 0;
        static const char *ch_name[12] = {"SN", "AGB", "Wind", "Ia", "fSN", "fAGB", "fWnd", "fIa", "rec1", "rec2", "rec3", "rec+"};
        double rel[N_METAL_ORIGIN_SLOTS] = {0}, worst_rel = 0; int worst = -1;
        long double OL[N_METAL_ORIGIN_SLOTS];
        for(int c = 0; c < NL; c++) {
            OL[c] = red[NRED0 + c] - red[NRED0 + NL + c] + red[NRED0 + 2 * NL + c];
            long double S = fabsl(red[NRED0 + c]) + fabsl(red[NRED0 + 2 * NL + c]), d = have_OL ? OL[c] - last_OL[c] : 0.0L;
#else
        static long double last_OL[4]; static int have_OL = 0; static double last_above = 0, last_neg = 0;
        static const char *ch_name[4] = {"SN", "AGB", "Wind", "Ia"};
        double rel[4] = {0, 0, 0, 0}, worst_rel = 0; int worst = -1;
        long double OL[4];
        for(int c = 0; c < 4; c++) {
            OL[c] = red[NRED0 + c] - red[NRED0 + 4 + c] + red[NRED0 + 8 + c];
            long double S = fabsl(red[NRED0 + c]) + fabsl(red[NRED0 + 8 + c]), d = have_OL ? OL[c] - last_OL[c] : 0.0L;
#endif
            rel[c] = (S > 0) ? (double)(d / S) : ((d != 0) ? HUGE_VAL : 0);
            if(worst < 0 || fabs(rel[c]) > fabs(worst_rel)) {worst_rel = rel[c]; worst = c;}
            last_OL[c] = OL[c];
        }
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        double n_above = (double)red[NRED0 + 3 * NL], n_neg = (double)red[NRED0 + 3 * NL + 1];
        double n_fresh = (double)red[NRED0 + 3 * NL + 3], n_rbad = (double)red[NRED0 + 3 * NL + 4];
        int cnt_new = (n_fresh != last_fresh || n_rbad != last_rbad); /* logged when they change */
        last_fresh = n_fresh; last_rbad = n_rbad;
        if(!have_OL || fabs(worst_rel) > 1.0e-14 || n_above != last_above || n_neg != last_neg || cnt_new) {
#else
        double n_above = (double)red[NRED0 + 12], n_neg = (double)red[NRED0 + 13];
        if(!have_OL || fabs(worst_rel) > 1.0e-14 || n_above != last_above || n_neg != last_neg) { /* the counts are logged when they change, not at every checkpoint */
#endif
            last_above = n_above; last_neg = n_neg;
            char path[DEFAULT_PATH_BUFFERSIZE_TOUSE];
            snprintf(path, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/mass_balance_origin.txt", All.OutputDir);
            FILE *f = fopen(path, "a");
            if(f) {
                if(ftell(f) == 0) {
                    fprintf(f, "### Metal-origin ledger per channel: L = labelled metal mass in the gas - booked into the gas + taken out of it (stars, outflow), constant to round-off.\n");
                    fprintf(f, "### Logs the first call and every checkpoint where some |dL|/S > 1e-14 (S = gas + taken out) or the number of cells with more labelled metal than metal, or with a label below zero, changes.\n");
                    fprintf(f, "### Labels are metal mass by channel per unit cell mass. Booked: feedback deposits, the Ia conversion, the stars' accretion draw, the SN ejecta cell, outflow. Not booked: whole-cell star\n");
                    fprintf(f, "### formation without the sampled IMF, sink accretion, the MFV mass flux; the labels diffuse only with METALS_EXACT_PAIRWISE_EXCHANGE. After a start from a single-precision snapshot cells\n");
                    fprintf(f, "### that are almost fully labelled can count as above Z (labels and Z are rounded separately). The first checkpoint after a restart is logged: its L (17-20) shows the ledger came through.\n");
                    fprintf(f, "###  (1) call_num  (2) tag  (3) t  (4) worst channel  (5) its dL/S  (6-9) dL/S SN AGB Wind Ia  (10-13) gas mass by channel  (14) cells with sum of labels > Z + 1e-12  (15) cells with a label < 0  (16) labelled mass above Z  (17-20) L by channel (0 through a run that began without labels, restarts included)\n");
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
                    fprintf(f, "### STELLA_ORIGIN_LABELS_THROUGH_STARS: each block above has %d columns, not 4: SN AGB Wind Ia, then fresh yields fSN fAGB fWnd fIa, then mass that has been in a star >= 1..%d times; (6+%d..) gas, then counts, then L, then cells with fresh yields > Z + 1e-12, cells with recycled fractions not 1 >= rec1 >= rec2 .. >= 0 (1e-12)\n", NL, STELLA_RECYCLING_GENERATIONS, NL);
#endif
                }
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
                fprintf(f, "%8lld  %-22s  %.10e  %-4s  %+.6e", call_count, tag, All.Time, ch_name[worst < 12 ? worst : 11], worst_rel);
                for(int c = 0; c < NL; c++) {fprintf(f, "  %+.3e", rel[c]);}
                for(int c = 0; c < NL; c++) {fprintf(f, "  %.10e", (double)red[NRED0 + c]);}
                fprintf(f, "  %.0f  %.0f  %.6e", n_above, n_neg, (double)red[NRED0 + 3 * NL + 2]);
                for(int c = 0; c < NL; c++) {fprintf(f, "  %+.6e", (double)OL[c]);}
                fprintf(f, "  %.0f  %.0f", n_fresh, n_rbad);
#else
                fprintf(f, "%8lld  %-22s  %.10e  %-4s  %+.6e", call_count, tag, All.Time, ch_name[worst], worst_rel);
                for(int c = 0; c < 4; c++) {fprintf(f, "  %+.3e", rel[c]);}
                for(int c = 0; c < 4; c++) {fprintf(f, "  %.10e", (double)red[NRED0 + c]);}
                fprintf(f, "  %.0f  %.0f  %.6e", n_above, n_neg, (double)red[NRED0 + 14]);
                for(int c = 0; c < 4; c++) {fprintf(f, "  %+.6e", (double)OL[c]);}
#endif
                fprintf(f, "\n");
                fclose(f);
            }
        }
        have_OL = 1;
    }
#endif
#if defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
    if(ThisTask == 0) {
        static std::vector<double> last_EL;
        static const char *slot_name[] = {"Z", "H", "He", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
                                          "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"};
        std::vector<double> el_r(EL_N * NUM_METAL_SPECIES);
        for(int q = 0; q < EL_N * NUM_METAL_SPECIES; q++) {el_r[q] = (double)red[9 + q];}
        const double *el = el_r.data();
        std::vector<double> EL(NUM_METAL_SPECIES), S(NUM_METAL_SPECIES);
        for(int m = 0; m < NUM_METAL_SPECIES; m++) { /* L = gas + stars + in flight + gone - net yields: constant to round-off */
            double g = el[EL_GAS * NUM_METAL_SPECIES + m], s = el[EL_STAR * NUM_METAL_SPECIES + m], fl = el[EL_FLIGHT * NUM_METAL_SPECIES + m], o = el[EL_OUT * NUM_METAL_SPECIES + m];
            EL[m] = g + s + fl + o - el[EL_NET * NUM_METAL_SPECIES + m];
            S[m] = fabs(g) + fabs(s) + fabs(fl) + fabs(o);
        }
        int worst = -1; double worst_rel = 0;
        std::vector<double> rel(NUM_METAL_SPECIES, 0.0);
        if(!last_EL.empty()) {
            for(int m = 0; m < NUM_METAL_SPECIES; m++) {
                double d = EL[m] - last_EL[m];
                rel[m] = (S[m] > 0) ? d / S[m] : ((d != 0) ? HUGE_VAL : 0);
                if(fabs(rel[m]) > fabs(worst_rel) || worst < 0) {worst_rel = rel[m]; worst = m;}
            }
        }
        if(last_EL.empty() || fabs(worst_rel) > 1.0e-14) {
            char path[DEFAULT_PATH_BUFFERSIZE_TOUSE];
            snprintf(path, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/mass_balance_elements.txt", All.OutputDir);
            FILE *f = fopen(path, "a");
            if(f) {
                if(ftell(f) == 0) {
                    fprintf(f, "### Per-slot element ledger L = gas + stars/remnants + in flight + outflow - booked net yields, constant to round-off.\n");
                    fprintf(f, "### Logs the first call and every checkpoint where some |dL|/S > 1e-14, S = gas + stars + |in flight| + outflow of that slot.\n");
                    fprintf(f, "###  (1) call_num  (2) tag  (3) t  (4) worst slot  (5) its dL/S  (6..) dL/S per slot:");
                    for(int m = 0; m < NUM_METAL_SPECIES; m++) {fprintf(f, " %s", (m < (int)(sizeof(slot_name) / sizeof(slot_name[0]))) ? slot_name[m] : "x");}
                    fprintf(f, "\n");
                }
                const char *wn = (worst >= 0 && worst < (int)(sizeof(slot_name) / sizeof(slot_name[0]))) ? slot_name[worst] : "none";
                fprintf(f, "%8lld  %-22s  %.10e  %-3s  %+.6e", call_count, tag, All.Time, wn, worst_rel);
                for(int m = 0; m < NUM_METAL_SPECIES; m++) {fprintf(f, "  %+.3e", rel[m]);}
                fprintf(f, "\n");
                fclose(f);
            }
        }
        last_EL = EL;
    }
#endif
    if(ThisTask == 0) {
        int should_log = 0;
        long double dM = 0.0, dZ = 0.0, dL = 0.0;
#ifdef GALSF_RESOLVEDISM_DUST
        long double dDust = 0.0;
#endif
        if(last_M_tot < 0) { should_log = 1; }
        else {
            dM = M_tot - last_M_tot;
            dZ = M_Z   - last_M_Z;
            double frac_M = (last_M_tot > 0) ? (double)(fabsl(dM) / last_M_tot) : 0.0;
            double frac_Z = (last_M_Z   > 0) ? (double)(fabsl(dZ) / last_M_Z) : 0.0;
            if(frac_M > 1.0e-14 || frac_Z > 1.0e-14) should_log = 1;
            dL = M_L - last_M_L;
            if(last_M_L > 0 && fabsl(dL) / last_M_L > 1.0e-14) should_log = 1;
#ifdef GALSF_RESOLVEDISM_DUST
            dDust = M_dust - last_M_dust;
            double frac_D = (last_M_dust > 0) ? (double)(fabsl(dDust) / last_M_dust) : 0.0;
            if(frac_D > 1.0e-14) should_log = 1;
#endif
        }
        if(should_log) {
            char path[DEFAULT_PATH_BUFFERSIZE_TOUSE];
            snprintf(path, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/mass_balance_steps.txt", All.OutputDir);
            FILE *f = fopen(path, "a");
            if(f) {
                if(ftell(f) == 0) {
                    fprintf(f, "### Per-checkpoint M_bary + M_Z delta trace for leak localization.\n");
                    fprintf(f, "###  Logs only when |delta|/value > 1e-14 for M_bary, M_Z, M_dust or M_Z_ledger (or first call). M_bary and M_Z_ledger include what left through an outflow boundary or was removed (disrupted-star residue).\n");
                    fprintf(f, "###  M_Z = gas only.  M_Z_ledger = M_Z + M_Z_star + M_Z_inflight - M_Z_netyield: total metals, conserved to roundoff.\n");
#ifdef GALSF_RESOLVEDISM_DUST
                    fprintf(f, "###  (1) call_num  (2) tag  (3) t  (4) M_bary[code]  (5) deltaM_bary[code]  (6) M_Z[code]  (7) deltaM_Z[code]  (8) M_dust[code]  (9) deltaM_dust[code]");
                    fprintf(f, "  (10) M_Z_star[code] (stars+remnants)  (11) M_Z_inflight[code] (diffusion exchange not yet applied)  (12) M_Z_netyield_cumul[code] (yield metals deposited - star metals ejected)  (13) M_Z_ledger[code]  (14) deltaM_Z_ledger[code]\n");
#else
                    fprintf(f, "###  (1) call_num  (2) tag  (3) t  (4) M_bary[code]  (5) deltaM_bary[code]  (6) M_Z[code]  (7) deltaM_Z[code]");
                    fprintf(f, "  (8) M_Z_star[code] (stars+remnants)  (9) M_Z_inflight[code] (diffusion exchange not yet applied)  (10) M_Z_netyield_cumul[code] (yield metals deposited - star metals ejected)  (11) M_Z_ledger[code]  (12) deltaM_Z_ledger[code]\n");
#endif
                }
#ifdef GALSF_RESOLVEDISM_DUST
                fprintf(f, "%8lld  %-22s  %.10e  %.16e  %+.16e  %.16e  %+.16e  %.16e  %+.16e",
                    call_count, tag, All.Time, (double)M_tot, (double)dM, (double)M_Z, (double)dZ, (double)M_dust, (double)dDust);
#else
                fprintf(f, "%8lld  %-22s  %.10e  %.16e  %+.16e  %.16e  %+.16e",
                    call_count, tag, All.Time, (double)M_tot, (double)dM, (double)M_Z, (double)dZ);
#endif
                fprintf(f, "  %.16e  %+.16e  %+.16e  %.16e  %+.16e\n", (double)ml[0], (double)ml[1], (double)ml[2], (double)M_L, (double)dL);
                fclose(f);
            }
        }
        last_M_tot = M_tot;
        last_M_Z   = M_Z;
        last_M_L   = M_L;
#ifdef GALSF_RESOLVEDISM_DUST
        last_M_dust = M_dust;
#endif
        call_count++;
    }
}

/* diff_unpack_breakdown_log: writes per-step pair-flux Σ Dyield[0] and clamp-correction
 * Σ M·(post-pre-Dyield/Mass) to <OutputDir>/diff_unpack_breakdown.txt.  Pair-flux total
 * should be ~0 if diffusion solver is conservative; clamp contribution should be ~0 if
 * the DMAX(.., 0.0) floor never fires.  Pinpoints which mechanism leaks metal mass. */
void diff_unpack_breakdown_log(double dMZ_pair_loc, double dMZ_clamp_loc)
{
    double dMZ_pair = 0, dMZ_clamp = 0;
    MPI_Allreduce(&dMZ_pair_loc,  &dMZ_pair,  1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&dMZ_clamp_loc, &dMZ_clamp, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask == 0) {
        char path[DEFAULT_PATH_BUFFERSIZE_TOUSE];
        snprintf(path, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/diff_unpack_breakdown.txt", All.OutputDir);
        FILE *f = fopen(path, "a");
        if(f) {
            if(ftell(f) == 0) {
                fprintf(f, "### Per-step diffusion unpack breakdown of dM_Z contribution.\n");
                fprintf(f, "###   dM_Z_pair_flux: Σ_cells Dyield[0] (should be 0 if solver is conservative).\n");
                fprintf(f, "###   dM_Z_clamp:     Σ_cells M·(post_Met[0] − pre_Met[0] − Dyield[0]/M) — non-zero iff DMAX(,0) floor fires.\n");
                fprintf(f, "###   (1) time  (2) dM_Z_pair_flux[code]  (3) dM_Z_clamp[code]\n");
            }
            fprintf(f, "%.10e  %+.16e  %+.16e\n", All.Time, dMZ_pair, dMZ_clamp);
            fclose(f);
        }
    }
}

#if defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL) && defined(GALSF_RESOLVEDISM_ISOLATED_FB_TEST)
/* Mass-conservation diagnostic for isolated-FB tests.  Logs at each call:
 *   - Total baryonic mass (gas + stars)
 *   - Total per-element mass Σ_cells P[i].Mass × P[i].Metallicity[k]  for k=0..27
 *   - Per-cell Σ Met[1..27] stats (min/max/#violating |Σ−1|>tol)
 * Subtracting consecutive log lines reveals which operation (hydro/diffusion/
 * chemistry/FB/merge_split) leaks mass.  Tagged with `MCBAL` for grep. */
void resolvedism_mass_balance_log(const char *tag)
{
    int i, k;
    double M_gas_loc = 0, M_star_loc = 0;
    double M_per_elem_loc[NUM_METAL_SPECIES];
    for(k = 0; k < NUM_METAL_SPECIES; k++) M_per_elem_loc[k] = 0;
    double sigMet_min_loc = 1e30, sigMet_max_loc = -1e30;
    long n_viol_loc = 0;

    for(i = 0; i < NumPart; i++) {
        if(P[i].Mass <= 0) continue;
        if(P[i].Type == 0) {
            M_gas_loc += P[i].Mass;
            for(k = 0; k < NUM_METAL_SPECIES; k++)
                M_per_elem_loc[k] += P[i].Mass * P[i].Metallicity[k];
            double sigMet = 0;
            for(k = 1; k < NUM_METAL_SPECIES; k++) sigMet += P[i].Metallicity[k];
            if(sigMet < sigMet_min_loc) sigMet_min_loc = sigMet;
            if(sigMet > sigMet_max_loc) sigMet_max_loc = sigMet;
            if(fabs(sigMet - 1.0) > 1.0e-6) n_viol_loc++;
        } else if(P[i].Type == 4) {
            M_star_loc += P[i].Mass;
        }
    }

    double M_gas, M_star;
    double M_per_elem[NUM_METAL_SPECIES];
    double sigMet_min, sigMet_max;
    long n_viol;
    MPI_Reduce(&M_gas_loc,  &M_gas,  1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&M_star_loc, &M_star, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(M_per_elem_loc, M_per_elem, NUM_METAL_SPECIES, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&sigMet_min_loc, &sigMet_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&sigMet_max_loc, &sigMet_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&n_viol_loc, &n_viol, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if(ThisTask == 0) {
        double M_tot = (M_gas + M_star) * UNIT_MASS_IN_SOLAR;
        printf("MCBAL %s  t=%.6e  M_tot=%.10e  M_gas=%.10e  M_star=%.10e  "
               "ΣMet[1..27]: min=%.9e max=%.9e #viol=%ld\n",
            tag, All.Time, M_tot, M_gas*UNIT_MASS_IN_SOLAR, M_star*UNIT_MASS_IN_SOLAR,
            sigMet_min, sigMet_max, n_viol);
        printf("MCBAL %s  per-element[k=0..27]:", tag);
        for(k = 0; k < NUM_METAL_SPECIES; k++)
            printf(" %.6e", M_per_elem[k]*UNIT_MASS_IN_SOLAR);
        printf("\n");
        fflush(stdout);
    }
}
/* MCBAL_LOG is defined in proto.h so other translation units can call it. */
#endif

#ifdef EOS_CACHE_AUDIT
/* Test aid (opt-in): when timesteps are set, compare each active gas cell's cached pressure with a fresh equation-of-state
   call on a copy of the cell. A cell whose energy or density was set without refreshing its cache is counted as stale. */
static long long eos_cache_audit_n[2] = {0, 0}; static double eos_cache_audit_worst = 0;
static void eos_cache_audit(int report)
{
    for(int i : ActiveParticleList)
    {
        if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
        struct gas_cell_data c = CellP[i]; struct particle_data p = P[i]; set_eos_pressure(0, &p, &c);
        double rel = fabs(CellP[i].Pressure / c.Pressure - 1); eos_cache_audit_n[0]++;
        if(rel > 1.e-6) {eos_cache_audit_n[1]++;}
        if(rel > eos_cache_audit_worst) {eos_cache_audit_worst = rel;}
    }
    if(report)
    {
        long long n[2]; double w; MPI_Allreduce(eos_cache_audit_n, n, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD); MPI_Allreduce(&eos_cache_audit_worst, &w, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("EOS_CACHE_AUDIT checked=%lld stale=%lld worst_rel=%.3e\n", n[0], n[1], w);}
    }
}
#endif

#ifdef ENERGY_BUDGET_DIAGNOSTIC
/*! Total gas energy, reported ONLY at full synchronization (HighestActiveTimeBin ==
    HighestOccupiedTimeBin) -- the only point where Vel and InternalEnergy share a clock and the sum is
    conserved. Snapshots never satisfy this, since io.cc writes Velocities from Vel (kick-time) but
    InternalEnergy from InternalEnergyPred (drift-time). Compare successive lines against energy injected. */
void energy_budget_sync_report(void)
{
    if(All.HighestActiveTimeBin != All.HighestOccupiedTimeBin) {return;} /* not synchronized: sum is meaningless */
    double loc[7] = {0,0,0,0,0,0,0}, glob[7]; int i, k;
    for(i = 0; i < NumPart; i++)
    {
        if(P[i].Type == 0 && P[i].Mass > 0)
        {
            loc[0] += P[i].Mass * CellP[i].InternalEnergy;
            loc[1] += 0.5 * P[i].Mass * P[i].Vel.norm_sq() * All.cf_a2inv;
            loc[2] += P[i].Mass;
            for(k = 0; k < 3; k++) {loc[3+k] += P[i].Mass * P[i].Vel[k] / All.cf_atime;} /* physical momentum */
        }
    }
#if defined(GALSF_FB_MECHANICAL) && !defined(GALSF_USE_SNE_ONELOOP_SCHEME)
    loc[6] = energy_budget_mechfb_injected_local();
#endif
    MPI_Allreduce(loc, glob, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask == 0)
    {
        /* E_fb: cumulative energy mechanical feedback has written into gas Vel/InternalEnergy (0 without it) */
        printf("Energy (synced) t=%.10g E_int=%.10e E_kin=%.10e E_tot=%.10e M_gas=%.10e Px_gas=%.16e Py_gas=%.16e Pz_gas=%.16e E_fb=%.10e\n",
               All.Time, glob[0], glob[1], glob[0]+glob[1], glob[2], glob[3], glob[4], glob[5], glob[6]); fflush(stdout);
    }
#ifdef WAKEUP
    energy_budget_wakeup_placement_report();
#endif
}

#ifdef EVALPOTENTIAL
/*! Kinetic + gravitational energy over ALL particle types, again only at full synchronization.
 *
 *  The report above is gas thermal+kinetic and carries no potential term, so it is blind to a
 *  collisionless self-gravitating run -- a pure N-body problem has no gas at all and would report
 *  zeros. This is the conserved quantity for that case.
 *
 *  Why this cannot be done from snapshots: io.cc writes Velocities from P[].Vel, which is at
 *  kick-time, while positions (and hence the potential) are at drift-time. The resulting error is
 *  of order dt/(2 t_dyn) per particle -- percent-level under a typical accuracy criterion. Across
 *  a large-N system those per-particle errors are random and average away, which is why the
 *  snapshot estimate is adequate for a 512-star cluster; across a 3-10 body system, where one star
 *  can hold a third of the binding energy, they do not, and the snapshot sum cannot resolve a 1%
 *  budget however carefully the potential is recomputed.
 *
 *  Called at the end of the step, after the Hermite correction, so Vel is the final velocity of
 *  the step and Potential comes from the gravity solve at the (predicted) end-of-step positions. */
void energy_budget_gravity_report(void)
{
    if(All.HighestActiveTimeBin != All.HighestOccupiedTimeBin) {return;} /* not synchronized: sum is meaningless */
    double loc[3] = {0,0,0}, glob[3]; int i;
    for(i = 0; i < NumPart; i++)
    {
        if(P[i].Mass <= 0) {continue;}
        loc[0] += 0.5 * P[i].Mass * P[i].Vel.norm_sq() * All.cf_a2inv;
        loc[1] += 0.5 * P[i].Mass * P[i].Potential; /* 1/2 removes the double counting of each pair */
#ifdef PMGRID
        loc[1] -= 0.5 * P[i].Mass * pm_self_potential(i); /* no self-energy */
#endif
#ifdef TREE_SHORTRANGE_POT_FROM_FORCE_DIAG
        loc[1] += 0.5 * P[i].Mass * P[i].TreePotForceCorr; /* tree pair potential consistent with the applied force */
#endif
#ifdef GALSF_RESOLVEDISM_TALLBOX
        loc[1] += P[i].Mass * analytic_external_potential(i); /* external field: full weight */
#endif
        loc[2] += P[i].Mass;
    }
    MPI_Allreduce(loc, glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask == 0)
    {
        printf("Energy (synced,grav) t=%.10g E_kin=%.10e E_pot=%.10e E_tot=%.10e M_tot=%.10e\n",
               All.Time, glob[0], glob[1], glob[0]+glob[1], glob[2]); fflush(stdout);
    }
}
#endif
#endif


/*! \file run.c
 *  \brief  iterates over timesteps, main loop
 */
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * heavily (adding/removing calls, re-ordering some routines, and
 * adding hooks to new elements such as particle splitting, as necessary)
 * for GIZMO by Phil Hopkins (phopkins@caltech.edu) and Mike Grudic (also
 * adding options needed for higher-order Runge-Kutta and Hermite integration)
 */


#ifdef OUTPUT_STAR_ENERGY_DIRECT_SUM
#ifndef KETJU_REGULARIZATION
#define KETJU_ETOT_PTYPE(i) (P[(i)].Type == 4)
#else
/* Stella: KETJU stars are PartType 4 (dead remnants included); Type 5 only with sinks enabled */
#ifdef SINK_PARTICLES
#define KETJU_ETOT_PTYPE(i) (P[(i)].Type == 4 || P[(i)].Type == 5)
#else
#define KETJU_ETOT_PTYPE(i) (P[(i)].Type == 4)
#endif
#endif
/* DIAGNOSTIC: direct double-precision total energy over Type-5 particles, evaluated at the
 * sync point at the top of the loop. Unsoftened PE (exact for r >> softening).
 *
 * KETJU chain pairs (same KetjuChainID) are evaluated unsoftened. */
static void incode_total_energy(void)
{
    /* MPI-aware: gather all Type-5 particles to rank 0 and do the exact double-precision
       KE + unsoftened PE there. Works for any NTask. */
    static double E0 = 0; static int have0 = 0; static double last_t = -1e30;
    /* NOTE: this routine now runs its gather + pair loop EVERY step (no early throttle): the
     * Hamiltonian-SWITCH LEDGER below must catch region-membership transitions at the step they occur
     * (the potential-convention switch of an inside-kernel pair must be evaluated at the separation
     * where it actually happened). Only the PRINT remains throttled to snapshot cadence. Cost is
     * O(N_type5^2) per step — the diagnostic already bails for N>4096. */
    /* print only where every counted particle ends its step here: elsewhere inactive particles carry half-kicked
     * velocities and KETJU members part-way through their step sit on the host's chord, so E is not the conserved one */
    int nsync_loc = 0, nsync = 0;
    for(int q = 0; q < NumPart; q++) if(KETJU_ETOT_PTYPE(q) && P[q].Ti_begstep + P[q].dt_step != All.Ti_Current) nsync_loc++;
    MPI_Allreduce(&nsync_loc, &nsync, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int do_print = (nsync == 0) && !(have0 && (All.Time - last_t < All.TimeBetSnapshot - 1e-9));

    /* per particle, 11 doubles: pos[3], Vel[3], (unused), mass, integrated-flag.
     * At a print every member ends its step here, so P.Pos/P.Vel are MSTAR's end-of-step state. */
    const int W = 12;  /* [11] = particle ID (for the switch-ledger pair tracking across steps) */
    int nloc = 0, i, j;
    for(i = 0; i < NumPart; i++) if(KETJU_ETOT_PTYPE(i)) nloc++;
    double *sloc = (double*)malloc((nloc > 0 ? nloc : 1) * W * sizeof(double));
    int k = 0;
    for(i = 0; i < NumPart; i++) if(KETJU_ETOT_PTYPE(i)) {
        /* P.Pos/P.Vel: exact for members only when their step ends here (mid-step they are the chord), see do_print */
        double px=P[i].Pos[0], py=P[i].Pos[1], pz=P[i].Pos[2];
        double vx=P[i].Vel[0], vy=P[i].Vel[1], vz=P[i].Vel[2];
        sloc[k*W+10]=0.0;
#ifdef KETJU_REGULARIZATION
        sloc[k*W+10]=(P[i].KetjuIntegrated ? 1.0 : 0.0);
#endif
        sloc[k*W+0]=px; sloc[k*W+1]=py; sloc[k*W+2]=pz;
        sloc[k*W+3]=vx; sloc[k*W+4]=vy; sloc[k*W+5]=vz;
        /* [6] = kernel radius (compact-support h) for the softened-potential metric;
         * [7] = KETJU region tag (0 = not a chain member; same nonzero tag = same chain);
         * [8] = 1 => chain-internal pairs are UNSOFTENED (ALWAYS, by design: gravity
         *       inside a KETJU region is never softened -- see ketju_coupling.cc). */
        sloc[k*W+6]=ForceSoftening_KernelRadius(i);
        sloc[k*W+7]=0.0; sloc[k*W+8]=0.0;
#ifdef KETJU_REGULARIZATION
        sloc[k*W+7]=(double)P[i].KetjuChainID; /* same nonzero id = same chain */
        sloc[k*W+8]=1.0;
#endif
        sloc[k*W+9]=P[i].Mass;
        sloc[k*W+11]=(double)P[i].ID;
        k++;
    }
    int *cnt = NULL, *disp = NULL;
    if(ThisTask == 0) { cnt = (int*)malloc(NTask*sizeof(int)); disp = (int*)malloc(NTask*sizeof(int)); }
    int sendcnt = nloc * W;
    MPI_Gather(&sendcnt, 1, MPI_INT, cnt, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int ntot = 0; double *all = NULL;
    if(ThisTask == 0) {
        for(i = 0; i < NTask; i++) { disp[i] = ntot; ntot += cnt[i]; }
        all = (double*)malloc((ntot > 0 ? ntot : 1) * sizeof(double));
    }
    MPI_Gatherv(sloc, sendcnt, MPI_DOUBLE, all, cnt, disp, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    free(sloc);

    if(ThisTask == 0) {
        int n = ntot / W;
        if(n >= 2 && n <= 4096) {
            double KE = 0, PE = 0, PE_prop = 0; int n_int = 0;
            /* HAMILTONIAN-SWITCH LEDGER: when an inside-kernel pair changes potential convention
             * (softened <-> unsoftened) because its chain membership changed, the proper-metric energy
             * jumps by the REAL, one-time difference between the two Hamiltonians at that separation —
             * physics of the handover (host integrates softened, MSTAR unsoftened), not integration
             * error. Track each particle's tag between calls (this routine runs every step); when a
             * pair's convention flips, accumulate dPhi = phi_new(r) - phi_old(r) into `ledger`.
             * dEcorr = dE_prop - ledger then measures pure integration quality. */
            static double ledger = 0; static int prev_n = 0;
            static unsigned long long *prev_id = NULL; static int *prev_tag = NULL;
            for(i = 0; i < n; i++) {
                double v2=0; if(all[i*W+10] > 0.5) n_int++;
                for(j = 0; j < 3; j++) { v2 += all[i*W+3+j]*all[i*W+3+j]; }
                KE += 0.5*all[i*W+9]*v2;
            }
            /* precompute current-index -> previous-index map once (O(n^2)); O(1) lookups in the pair loop */
            int *cur2prev = (int*)malloc((n > 0 ? n : 1) * sizeof(int));
            for(i = 0; i < n; i++) {
                cur2prev[i] = -1;
                if(prev_id) for(int q = 0; q < prev_n; q++)
                    if(prev_id[q] == (unsigned long long)all[i*W+11]) { cur2prev[i] = q; break; }
            }
            for(i = 0; i < n; i++) for(int b = i+1; b < n; b++) {
                double dr2 = 0; for(j = 0; j < 3; j++){ double d = all[i*W+j]-all[b*W+j]; dr2 += d*d; }
                double r = sqrt(dr2), Gmm = All.G * all[i*W+9] * all[b*W+9];
                PE += -Gmm / r;   /* unsoftened metric (backward-compatible column) */
                /* PROPER metric = the Hamiltonian the run actually conserves: kernel-softened potential
                 * for every pair (as the tree applies), EXCEPT unsoftened for chain-internal pairs
                 * (chains are ALWAYS integrated unsoftened inside a KETJU region, by design). */
                double h = (all[i*W+6] > all[b*W+6]) ? all[i*W+6] : all[b*W+6];
                double hinv = (h > 0) ? 1.0/h : 0;
                double pe_soft = (r >= h || h <= 0) ? (-Gmm / r) : Gmm * kernel_gravity(r*hinv, hinv, hinv*hinv*hinv, -1);
                int same_chain = (all[i*W+7] > 0.5) && (fabs(all[i*W+7]-all[b*W+7]) < 0.5);
                int unsoft_now = (same_chain && (all[i*W+8] > 0.5));
                PE_prop += unsoft_now ? (-Gmm / r) : pe_soft;
                /* ledger: compare this pair's convention to the previous step's (matched by ID) */
                if(prev_id && r < h) {  /* conventions only differ inside the kernel */
                    int pi = cur2prev[i], pb = cur2prev[b];
                    if(pi >= 0 && pb >= 0) {
                        int same_prev = (prev_tag[pi] > 0) && (prev_tag[pi] == prev_tag[pb]);
                        int unsoft_prev = (same_prev && (all[i*W+8] > 0.5));
                        if(unsoft_now != unsoft_prev) {
                            double pe_unsoft = -Gmm / r;
                            ledger += unsoft_now ? (pe_unsoft - pe_soft) : (pe_soft - pe_unsoft);
                        }
                    }
                }
            }
            /* store this step's tags for the next call */
            if(!prev_id) { prev_id = (unsigned long long*)malloc(4096*sizeof(unsigned long long)); prev_tag = (int*)malloc(4096*sizeof(int)); }
            for(i = 0; i < n && i < 4096; i++) { prev_id[i] = (unsigned long long)all[i*W+11]; prev_tag[i] = (int)(all[i*W+7] + 0.5); }
            prev_n = (n < 4096) ? n : 4096;
            free(cur2prev);

            double E = KE + PE, E_prop = KE + PE_prop;
            static double E0_prop = 0; if(!have0) { E0 = E; E0_prop = E_prop; have0 = 1; }

            if(do_print) {
#ifdef KETJU_REGULARIZATION
                ketju_note_total_energy(E, E0); /* printed evaluations only: all counted particles synchronised */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
                rumi_note_total_energy(E0); /* the collision energy RUMI++ booked, over |E0| (as KETJU ENERGY's collisions-dE) */
#endif
                printf("ETOT_INCODE: t=%.6f E=%.16g dE/|E0|=%.6e dEprop/|E0p|=%.6e dEcorr/|E0p|=%.6e ledger=%.6g | n_int=%d KE=%.6g PE=%.6g PEp=%.6g\n",
                       All.Time, E, (E - E0)/fabs(E0), (E_prop - E0_prop)/fabs(E0_prop),
                       (E_prop - E0_prop - ledger)/fabs(E0_prop), ledger, n_int, KE, PE, PE_prop);
                fflush(stdout);
            }
        }
        free(all); free(cnt); free(disp);
    }
    have0 = 1; if(do_print) last_t = All.Time;  /* keep print throttle in sync on all ranks */
}
#endif /* OUTPUT_STAR_ENERGY_DIRECT_SUM */


/*! Seconds between stop-file checks; 0 checks every step, which is the historical behaviour.
    The check is a filesystem open on a shared parallel filesystem, and every other rank blocks in
    the broadcast that follows it until rank 0 is done. Measured at 96 ranks on Ceph, restarted
    from a STARFORGE M2e3_R3 run: 1.63 ms on rank 0 and 1.76 ms of waiting on the other 95, every
    step -- 26% of the wall time of a run taking millions of short steps, to open a file that is
    not there. Harmless at 1e5 steps, pathological at 7e6. Polling on a wall clock rather than a
    step count bounds the cost when steps are cheap and bounds the response to a stop file when
    they are expensive. GIZMO_STOPFILE_INTERVAL_SEC overrides the interval. */
static double stopfile_check_interval(void)
{
    static double dt = -1;
    if(dt < 0) {const char *e = getenv("GIZMO_STOPFILE_INTERVAL_SEC"); dt = e ? atof(e) : 1.0; if(dt < 0) {dt = 0;}}
    return dt;
}


/*! This routine contains the main simulation loop that iterates over
 * single timesteps. The loop terminates when the cpu-time limit is
 * reached, when a `stop' file is found in the output directory, or
 * when the simulation ends because we arrived at TimeMax.
 */
void run(void)
{
    CPU_Step[CPU_MISC] += measure_time();

#ifdef GALSF_RESOLVEDISM_DUST_SELFTEST
    /* dump the resolvedism dust physics table (real table yields -> condensation/
     * destruction/rates) and exit cleanly; a python checker validates it. */
    resolvedism_dust_selftest();
    MPI_Barrier(MPI_COMM_WORLD);
    endrun(0);
#endif

    if(RestartFlag != 1)		/* need to compute forces at initial synchronization time, unless we restarted from restart files */
    {
        output_log_messages();

        domain_Decomposition(0, 0, 0);

        set_non_standard_physics_for_current_time();

        compute_grav_accelerations();	/* compute gravitational accelerations for synchronous particles */

        compute_hydro_densities_and_forces();	/* densities, gradients, & hydro-accels for synchronous particles */

        calculate_non_standard_physics();	/* source terms are here treated in a strang-split fashion */
#ifdef RT_LTE_GREY
        rt_lte_ledger_report();
#endif
    }

#ifdef GALSF_RESOLVEDISM_CR_SIGMA_SFR
    cr_update_sigma_sfr(); /* the rings are not in restart files: rebuild them before the first cooling call */
#endif

    while(1)			/* main timestep iteration loop */
    {
        long long mbary_ncalls_step = mbary_ncalls;
#ifdef OUTPUT_STAR_ENERGY_DIRECT_SUM
        incode_total_energy();	/* DIAGNOSTIC: KETJU-aware total energy, printed at the first full sync after each TimeBetSnapshot */
#endif
        compute_statistics();	/* regular statistics outputs (like total energy) */
#if defined(EOS_GAMMA_PROBE) && defined(EOS_GENERAL)
        eos_gamma_probe_report();
#endif
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
        rt_diag_ir_double_count_report();
#endif
#ifdef RT_OPEN_BOX_BOUNDARY
        rt_open_boundary_report();
#endif

        write_cpu_log();		/* output some CPU usage log-info (accounts for everything needed up to the current sync-point) */

        if((All.Ti_Current >= TIMEBASE) || (All.Time > All.TimeMax)) /* check whether we reached the final time */
        {
#ifdef EOS_CACHE_AUDIT
            eos_cache_audit(1);
#endif
            if(ThisTask == 0) {printf("\nFinal time=%g reached. Simulation ends.\n", All.TimeMax);}
            restart(0); /* write a restart file to allow continuation of the run for a larger value of TimeMax */
            if(All.Ti_lastoutput != All.Ti_Current) {savepositions(All.SnapshotFileCount++);} /* make a snapshot at the final time in case none has produced at this time; this will be overwritten if All.TimeMax is increased and the run is continued */
            break;
        }
        /* Bounds raised outside the kick during the previous step reach the other ranks' copies of
           the top-level tree here, ahead of every walk and node drift this step makes. Collective
           and never gated on a rank-local condition; a rank with nothing of its own to send still
           enters it. A raise made later in a step reaches this rank's own tree at once and the
           other ranks' copies only here, one step later. */
        force_flush_motion_bounds();

#ifdef EOS_CACHE_AUDIT
        eos_cache_audit(0);
#endif
        find_timesteps();		/* find-timesteps */
#if defined(KETJU_REGULARIZATION)  /* STARFORGE scheme: after find_timesteps */
        ketju_limit_timesteps();    /* force chain particles to shared timebin */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_limit_timesteps();     /* all stars onto one bin */
#endif
#ifdef HERMITE_INTEGRATION
        HermiteOnlyFlag = 1;
        gravity_tree();	/* re-compute gravitational accelerations for synchronous particles */
        HermiteOnlyFlag = 0;
#if defined(STARS_HERMITE_DIRECT_GRAVITY) && defined(KETJU_TYPE4_STARS)
        for(int i : ActiveParticleList) /* this pass set the kick a new KETJU member's start subtraction cancels */
            if((P[i].Type == 4) && eligible_for_hermite(i)) {double s2[2], z2[2]; tree_pair_softening(i, s2, z2); for(int k = 0; k < 2; k++) {P[i].KetjuTreeSoft[k] = s2[k]; P[i].KetjuTreeZeta[k] = z2[k];} P[i].KetjuTreeMass = P[i].Mass;}
#endif
#endif
        ESTEP_BEGIN(ESTEP_INT_KICK1);
        do_first_halfstep_kick();	/* half-step kick at beginning of timestep for synchronous particles */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_after_opening_kick(); /* receivers' opening-kick shares; coverage advanced */
#endif
        ESTEP_END(ESTEP_INT_KICK1);
#ifdef TEST_PRINT_GAS_CONSERVED_TOTALS_EACH_SYNC
        print_gas_conserved_totals();
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_integrate();           /* stars' mutual gravity over their step by RUMI++, chord velocities for the drift */
#endif


#ifdef KETJU_REGULARIZATION
        MBARY_STEP("pre_ketju");
        ketju_find_regions();       /* detect chain regions around massive stars/BHs */
        ketju_run_integration();    /* subtract tree force, run MSTAR, apply velocity trick */
        ketju_write_output();       /* write KETJU diagnostics to HDF5 */
        MBARY_STEP("post_ketju");
#endif

        ESTEP_BEGIN(ESTEP_INT_DRIFT);
        find_next_sync_point_and_drift();	/* find next synchronization point and drift particles to this time.
                                             * If needed, this function will also write an output file
                                             * at the desired time.
                                             */


        ESTEP_END(ESTEP_INT_DRIFT);
        output_log_messages();	/* write some info to log-files */

        set_non_standard_physics_for_current_time();	/* update auxiliary physics for current time */

        int reconstructed_tree = 0;
        /* The rebuild ladder. Two requests with different price tags, reduced together:
           DomainReconstructFlag -- ownership/balance decomposition owed; consumed ONLY here.
           TreeReconstructFlag   -- the standing tree is condemned; also consumable mid-step
                                    (gravity_tree/compute_potential rebuild it and clear).
           Both are read HERE rather than snapshotted at step top: nothing clears Domain except
           the decomposition below, and a Tree raise/consume inside the drift+statistics window
           resolves itself before this reduce. Two cadence checks feed the TREE tier: force
           updates since the last whole-tree build (walk quality decays as the tree ages), and
           insertions accepted by the standing tree (each attaches at an existing node, so depth
           and opening quality degrade with their count). Decomposition cadence is the big-step
           test alone. The reduce is a SUM so the insertion count aggregates; for the flags a
           rank-count is as good as a max. */
        long long rflags_local[3] = {TreeReconstructFlag, DomainReconstructFlag, ForceAddElementToTree_CallsSinceBuild}, rflags_glob[3];
#if defined(SINGLE_STAR_SINK_DYNAMICS) || defined(GRAVITY_ACCURATE_FEWBODY_INTEGRATION) || defined(HERMITE_INTEGRATION)
        /* cadence: the periodic rebuild is a tree ACCURACY measure, so it belongs to every
           configuration that integrates close encounters (gate widened per kokkos f7213a89) --
           and only to those: for everything else the big-step decomposition cadence suffices. */
        if(All.NumForcesSinceLastDomainDecomp > All.TreeDomainUpdateFrequency * All.TotNumPart) {rflags_local[0] = 1;}
#endif
        MPI_Allreduce(rflags_local, rflags_glob, 3, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD); // if one process reconstructs then everybody has to
        if(rflags_glob[2] > 0.01 * All.TotNumPart) {rflags_glob[0] = 1;} /* fixed threshold by design: a tunable would grow All (restartfile layout) for a knob nobody should turn */
        TreeReconstructFlag = (rflags_glob[0] != 0); DomainReconstructFlag = (rflags_glob[1] != 0);
        if(GlobNumForceUpdate > All.TreeDomainUpdateFrequency * All.TotNumPart)	/* check whether we have a big step */
        {
#ifdef DOMAIN_LIGHTWEIGHT_REPARTITION
            if(!DomainReconstructFlag) {domain_Decomposition_light(0);}  /* lightweight repartition: reuse top tree, just rebalance */
            else
#endif
            {domain_Decomposition(0, 0, 1);}  /* full decomposition needed */
            reconstructed_tree = 1;
#ifdef KETJU_REGULARIZATION
            ketju_mark_regions_stale();  /* particle indices changed — invalidate cached KETJU communicators */
#endif
        }
        else if(DomainReconstructFlag) {
            domain_Decomposition(0, 0, 1); reconstructed_tree = 1;
#ifdef KETJU_REGULARIZATION
            ketju_mark_regions_stale(); /* particle indices changed — invalidate cached KETJU communicators */
#endif
        }
        else if(TreeReconstructFlag)
        {
            /* Condemned tree, no decomposition owed. The cheap answer -- skip force_update_tree,
               let gravity_tree below do the rearrange+rebuild -- is only safe while every local
               particle still keys into a top-leaf this rank owns: a rebuild buckets by position,
               and an escaped particle's subtree is destroyed by the pseudo exchange, so its mass
               enters no rank's moments (cf. kokkos 068b4f33). Ownership drift therefore escalates
               to an ownership repair or a decomposition; benign steps keep the cheap rebuild. */
            move_particles(All.Ti_Current); /* drift first, so the escape check sees the positions
                the build will bucket (a pre-drift check misses crossings within this step);
                idempotent, so the build's own drift is then a no-op. */
            int esc_loc = domain_any_local_particle_escaped(), esc_any = 0;
            MPI_Allreduce(&esc_loc, &esc_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(esc_any)
            {
                TreeOpsCount[TREEOPS_ESCALATE]++;
                int repaired = 0, mergesplit_done = 0;
#ifdef DOMAIN_ESCAPE_REPAIR
                /* Escapes are usually a handful of particles: move only those to their leaves' owners and keep
                   the layout. A particle outside the extent (esc_any==2) needs the decomposition outright. A
                   decline is rank-uniform and comes after the merge/split prelude, which is not repeated. */
                if(esc_any == 1) {repaired = domain_repair_escaped_ownership(); mergesplit_done = 1;}
#endif
                if(!repaired)
                {
#ifdef DOMAIN_LIGHTWEIGHT_REPARTITION
                    domain_Decomposition_light(0);
#else
                    domain_Decomposition(0, 0, !mergesplit_done);
#endif
                }
                reconstructed_tree = 1;
#ifdef KETJU_REGULARIZATION
                ketju_mark_regions_stale();
#endif
            }
            else
            {
                TreeOpsCount[TREEOPS_DEFER]++;
                /* This path keeps the standing tree and skips force_update_tree, so nothing has
                   raised the motion bounds for the particles kicked at the sync point just passed
                   -- and the nodes are left behind to be drifted lazily by this step's walks, over
                   an interval those particles have already crossed at their post-kick speeds. The
                   raise has to happen here, before any of that, and while ActiveParticleList still
                   names the particles that were kicked (make_list_of_active_particles below
                   replaces it with this step's list). */
                for(int i : ActiveParticleList) {force_raise_motion_bound(i);}
                make_list_of_active_particles();
            }
        }
        else
        {
            force_update_tree();	/* update tree dynamically with kicks of last step so that it can be reused */
            make_list_of_active_particles();	/* now we can set the new chain list of active particles */
        }


#ifdef GALSF_RESOLVEDISM
        /* Log resolved-ISM SFR at domain decomposition steps */
        if(reconstructed_tree) {
            double windows_myr[] = {50.0, 40.0, 30.0, 20.0, 5.0, 1.0};
            int nwin = 6;
            double local_mass[6] = {0,0,0,0,0,0};
            int local_nstars = 0;
            for(int ii = 0; ii < NumPart; ii++) {
                if(!STELLA_OWNS_STAR(P[ii]) || P[ii].Mass <= 0) continue;
                local_nstars++;
                double age_gyr = evaluate_stellar_age_Gyr(ii);
                double age_myr = age_gyr * 1e3;
                double Mstar_solar = 0;
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
                Mstar_solar = P[ii].MstarSampleIMF[0];
                if(Mstar_solar <= 0) Mstar_solar = P[ii].Mass * UNIT_MASS_IN_SOLAR;
#else
                Mstar_solar = P[ii].Mass * UNIT_MASS_IN_SOLAR;
#endif
                for(int w = 0; w < nwin; w++) {
                    if(age_myr <= windows_myr[w]) local_mass[w] += Mstar_solar;
                }
            }
            double glob_mass[6]; int glob_nstars;
            MPI_Reduce(local_mass, glob_mass, 6, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Reduce(&local_nstars, &glob_nstars, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
            if(ThisTask == 0) {
                fprintf(FdSFRrism, "%12.6f  %8d", All.Time, glob_nstars);
                for(int w = 0; w < nwin; w++) {
                    double sfr_w = (windows_myr[w] > 0) ? glob_mass[w] / (windows_myr[w] * 1e6) : 0;
                    fprintf(FdSFRrism, "  %12.6e", sfr_w);
                }
                fprintf(FdSFRrism, "\n"); fflush(FdSFRrism);
            }
        }
#endif


        ESTEP_BEGIN(ESTEP_INT_GRAV);
        compute_grav_accelerations();	/* compute gravitational accelerations for synchronous particles */
        ESTEP_END(ESTEP_INT_GRAV);


#ifdef GALSF_SUBGRID_WINDS
#if (GALSF_SUBGRID_WIND_SCALING==2)
/*
#ifdef PMGRID
        //if(All.Ti_Current == All.PM_Ti_endstep && get_random_number(1+All.Ti_Current) < 0.05) // compute the DM velocity dispersion around gas particles every 20 PM steps, should be sufficient ? not ideal for many applications, in fact, now only acts on active //
#else
        //if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) // only acts on top-level timebin -- only enable this if you are trying to radically reduce the number of operations of this mode //
#endif
*/
        {
            disp_density();
        }
#endif
#endif

        /* flag particles which will be feedback centers, so kernel lengths can be computed for them */
#ifdef GALSF_FB_MECHANICAL
        determine_where_SNe_occur(); // for mechanical FB models
#endif
#ifdef GALSF_RESOLVEDISM_FB
        resolvedism_determine_SNe(); // resolved ISM SN event flagging
        /* Injection happens later in compute_stellar_feedback() (called from
           compute_hydro_densities_and_forces()), AFTER density() refreshes
           DensityAroundParticle. Mirrors FIRE's pattern; avoids stale wt_sum. */
#endif
#ifdef GALSF_FB_THERMAL
        determine_where_addthermalFB_events_occur(); // (same, but for simple thermal feedback models)
#endif

#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_mark_closing_kick_expected(); /* this pass's records carry closing-kick shares */
#endif
        ESTEP_BEGIN(ESTEP_INT_HYDRO);
        compute_hydro_densities_and_forces();	/* densities, gradients, & hydro-accels for synchronous particles */
        ESTEP_END(ESTEP_INT_HYDRO);
#ifdef TREE_INTEGRITY_AUDITS
        force_tree_walk_audit("forces"); /* the bounds this step's gravity and hydro walks just used */
#endif

#ifdef PARTICLE_MERGE_SPLIT_EVERY_TIMESTEP // do merge/split routines every single timestep - need to do it here if we didn't do it during domain decomp on a coarse timestep
        if(!reconstructed_tree)
        {
            MBARY_STEP("pre_merge_split");
            ESTEP_BEGIN(ESTEP_MERGE_SPLIT);
            merge_and_split_particles();
            rearrange_particle_sequence();
            ESTEP_END(ESTEP_MERGE_SPLIT);
            MBARY_STEP("post_merge_split");
        }
#endif
        
        ESTEP_BEGIN(ESTEP_INT_KICK2);
        do_second_halfstep_kick();	/* this does the half-step kick at the end of the timestep */
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
        pairflux_after_closing_kick(); /* own coverage gap and receivers' closing-kick shares */
#endif
#ifdef TEST_PAIRFLUX_ADD_MASS_AND_WAKE
        test_pairflux_add_mass_and_wake();
#endif
        ESTEP_END(ESTEP_INT_KICK2);

#ifdef RT_LTE_GREY
        rt_lte_ledger_report();
#endif

        calculate_non_standard_physics();	/* source terms are here treated in a strang-split fashion */
        EB_SYNC_REPORT();
#if defined(OUTPUT_ENERGY_STEP_TRACE) || defined(ENERGY_BUDGET_DIAGNOSTIC)
        if(mbary_ncalls == mbary_ncalls_step) {MBARY_STEP("end_of_step");} /* mass trace for runs with no other checkpoint this step; no extra collective otherwise */
#endif


#ifdef HERMITE_INTEGRATION // we do a prediction step using the saved "old" pos, accel and jerk from the beginning of the timestep. Then we recompute accel and jerk and do the correction
        do_hermite_prediction();
        for(int hermite_pass = 0; hermite_pass < HERMITE_CORRECTOR_ITERATIONS; hermite_pass++) /* P(EC)^n: each pass evaluates at the latest (predicted, then corrected) state */
        {
            HermiteOnlyFlag = 2;
            gravity_tree();	/* re-compute gravitational accelerations for synchronous particles */
            HermiteOnlyFlag = 0;
            do_hermite_correction(hermite_pass == HERMITE_CORRECTOR_ITERATIONS - 1);
        }
#endif
#ifdef KETJU_REGULARIZATION
        ketju_finish_step();        /* clean up KETJU region data (flags persist for next step's guards) */
#endif
        EB_GRAV_REPORT(); /* after Hermite, so Vel is the corrected end-of-step velocity */
        ESTEP_REPORT(); /* energy step trace: window closure; E_tot at full syncs */
#ifdef TEST_RESTART_AT_STEP
        if((RestartFlag == 0 || RestartFlag == 2) && All.NumCurrentTiStep == (long long) (TEST_RESTART_AT_STEP)) {restart(0); endrun(0);} /* restart files part-way through the long steps */
#endif
        /* Check whether we need to interrupt the run */
        int stopflag = 0;
        if(ThisTask == 0)
        {
            static double t_last_stopcheck = -1;
            double t_now = MPI_Wtime();
            if(t_last_stopcheck < 0) {t_last_stopcheck = t_now;}
            if(t_now - t_last_stopcheck >= stopfile_check_interval())
            {
                t_last_stopcheck = t_now;
                FILE *fd;
                char stopfname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
                snprintf(stopfname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sstop", All.OutputDir);
                if((fd = fopen(stopfname, "r")))	/* Is the stop-file present? If yes, interrupt the run. */
                {
                    fclose(fd);
                    stopflag = 1;
                    unlink(stopfname);
                }
            }

            if(CPUThisRun > 0.85 * All.TimeLimitCPU)	/* are we running out of CPU-time ? If yes, interrupt run. */
            {
                printf("reaching time-limit. stopping.\n");
                stopflag = 2;
            }
        }

        MPI_Bcast(&stopflag, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if(stopflag)
        {
            restart(0);		/* write restart file */
            MPI_Barrier(MPI_COMM_WORLD);

            if(stopflag == 2 && ThisTask == 0)
            {
                FILE *fd;
                char contfname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
                snprintf(contfname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%scont", All.OutputDir);
                if((fd = fopen(contfname, "w")))
                    fclose(fd);

                if(All.ResubmitOn)
                    execute_resubmit_command();
            }
            return;
        }

        if(ThisTask == 0)
        {
            /* is it time to write one of the regularly space restart-files? */
            if((CPUThisRun - All.TimeLastRestartFile) >= All.CpuTimeBetRestartFile)
            {
                All.TimeLastRestartFile = CPUThisRun;
                stopflag = 3;
            }
            else
                stopflag = 0;
#ifdef SINK_LEDGER_ACTIVE
            static double t_last_ledger_flush = -1; double t_now = MPI_Wtime();
            if(t_last_ledger_flush < 0 || stopflag == 3) {t_last_ledger_flush = t_now;} /* restart writes flush the ledger themselves */
            if(stopflag == 0 && t_now - t_last_ledger_flush >= SINK_LEDGER_FLUSH_INTERVAL_SEC) {t_last_ledger_flush = t_now; stopflag = 4;} /* 4 = flush the sink ledger */
#endif
        }

        MPI_Bcast(&stopflag, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if(stopflag == 4) {sink_ledger_flush(); stopflag = 0;}
        if(stopflag == 3)
        {
            restart(0);		/* write an occasional restart file */
            stopflag = 0;
            All.TimeLastRestartFile += report_time();
        }

        if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) {report_memory_usage(&HighMark_run, "RUN");} /* a per-rank Allgather: top-level steps only, as for the cpu log */
    }

}



void set_non_standard_physics_for_current_time(void)
{
#if defined(COOLING) && !defined(CHIMES)
    /* set UV background for the current time */
    IonizeParams();
#endif

#if defined(COOL_METAL_LINES_BY_SPECIES) && !defined(CHIMES)
    /* load the metal-line cooling tables appropriate for the UV background */
    if(All.ComovingIntegrationOn) {LoadMultiSpeciesTables();}
#endif

#if defined(GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF)
    update_stellarnumber_and_timedistribofstarformation();
#endif
}



void calculate_non_standard_physics(void)
{
#if defined(GALSF) && defined(RESOLVED_ISM_FB_AFTER_CLOSING_KICK)
    /* ---- gizmo2017-mimicry boundary injection (2026-07-10) ----
     * Restores the upstream ordering (gizmo2017 run.c:114-118 + 220): the FB walk AND
     * deposit run here, AFTER do_second_halfstep_kick() and BEFORE cooling, so no
     * half-kick integrates across the injection discontinuity.  The stale-density bug
     * that motivated the mid-step placement (2026-05-07) does not recur: density() ran
     * earlier THIS step, so DensityAroundParticle/KernelRadius/NumNgb are fresh, and the
     * serialized per-event weighting pre-pass measures live neighbor masses anyway. */
    compute_stellar_feedback();
    /* ---- gizmo2017 conditional hydro recompute (run.c:299-319, verbatim scope) ----
     * If any cell received FB this step, re-run the FULL synchronous hydro pass
     * (density + gradients + hydro forces for active particles).  This refreshes
     * Pressure/gradients/MaxSignalVel/DtInternalEnergy against the post-deposit state,
     * so the next step's first half-kick uses hot-state derivatives and neighbors get
     * correct signal-velocity wakeups immediately instead of one step late. */
    {
        int count_fb = 0, tot_count_fb = 0, i_fb;
        for(i_fb = 0; i_fb < N_gas; i_fb++) {if(P[i_fb].Type == 0 && CellP[i_fb].FBinjFlag == 1) {count_fb++;}}
        MPI_Allreduce(&count_fb, &tot_count_fb, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(tot_count_fb > 0)
        {
            if(ThisTask == 0) {printf("HYDRO_RECOMPUTE_POST_FB: %d feedback-affected cells -> re-running compute_hydro_densities_and_forces\n", tot_count_fb); fflush(stdout);}
            HydroPassRepeatsStep = 1; /* the metal exchange is applied in the hydro pass itself, not by the kicks: once per step */
            compute_hydro_densities_and_forces();
            HydroPassRepeatsStep = 0;
        }
        for(i_fb = 0; i_fb < N_gas; i_fb++) {CellP[i_fb].FBinjFlag = 0;}
    }
#endif
#ifdef SNE_BROADCAST_TIMESTEP /* mechanical feedback after the closing kick, which used pre-SN forces (Durier & Dalla Vecchia 2012); then wake the gas the SNe can reach before its step ends */
    {   int any_fb_local = 0, any_fb_global = 0;
        for(int i : ActiveParticleList) {if(addFB_evaluate_active_check(i, -1)) {any_fb_local = 1; break;}}
        MPI_Allreduce(&any_fb_local, &any_fb_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(any_fb_global) {mechanical_fb_calc_toplevel();}
        sne_causal_wake();
    }
#endif
#ifdef PARTICLE_EXCISION
    apply_excision();
#endif


#if defined(TURB_DRIVING) && defined(TURB_DRIVING_SPECTRUMGRID)
    if(All.Time >= All.TimeNextTurbSpectrum) {powerspec_turb(All.FileNumberTurbSpectrum++); All.TimeNextTurbSpectrum += All.TimeBetTurbSpectrum;}
#endif


#ifdef SINK_PARTICLES /***** sink accretion and feedback *****/
    CPU_Step[CPU_MISC] += measure_time();
#ifdef GALSF_LIMIT_FBTIMESTEPS_FROM_BELOW
    if(All.Dt_Since_LastFBCalc_Gyr >= All.Dt_Min_Between_FBCalc_Gyr)
#endif
    {
        sink_accretion();
#ifdef TREE_INTEGRITY_AUDITS
        force_tree_geometry_audit("after_sink"); /* positions the sink pass set directly must still lie inside their node boxes */
#endif
        /* rank-uniform: Allreduce'd in the swallow tally. Swallow victims sit at Mass=0, still
           linked in the tree, until a rearrange eliminates them -- previously that only happened
           if the SPAWN gate below chanced to open, so zero-mass slots could linger indefinitely. */
        int need_cleanup_rearrange = (NtotSwallowedThisStep > 0);
#ifdef SINK_WIND_SPAWN
        double Max_Unspawned_MassUnits_fromSink_global;
        MPI_Allreduce(&Max_Unspawned_MassUnits_fromSink, &Max_Unspawned_MassUnits_fromSink_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(Max_Unspawned_MassUnits_fromSink_global > 1)
        {
            spawn_sink_wind_feedback();
            need_cleanup_rearrange = 1;
            Max_Unspawned_MassUnits_fromSink=Max_Unspawned_MassUnits_fromSink_global=0.;
        }
#if defined(SNE_NONSINK_SPAWN)
        {int i; for(i=0;i<NumPart;i++) {if(P[i].Type != 4) {continue;}
            double n_unspawned = P[i].unspawned_wind_mass / ((SINK_WIND_SPAWN)*target_mass_for_wind_spawning(i)); // number of spawned gas cells that can be made from the mass in the reservoir
            if(n_unspawned> Max_Unspawned_MassUnits_fromSink) {Max_Unspawned_MassUnits_fromSink = n_unspawned;} // track the maximum integer number of elements this sink could spawn
        }}
#endif
#endif
        /* one deterministic cleanup for the whole sink pass: eliminates swallow victims and folds
           in freshly spawned cells. Runs on spawn OR swallow (both rank-uniform triggers); the
           tree consequences are decided inside rearrange itself. */
        if(need_cleanup_rearrange) {rearrange_particle_sequence();}
#if defined(TREE_INTEGRITY_AUDITS) && defined(MAINTAIN_TREE_IN_REARRANGE)
        if(need_cleanup_rearrange) {force_tree_full_audit(0, "sink_cleanup");}
#endif
        CPU_Step[CPU_SINKS] += measure_time();
    }
#endif


#if (defined(SINK_PARTICLES) || defined(GALSF_SUBGRID_WINDS)) && defined(FOF)
    if(All.Time >= All.TimeNextOnTheFlyFoF) {fof_fof(-1); /* this will find new sink seed halos and/or assign host halo masses for the variable wind model */
        if(All.ComovingIntegrationOn) {All.TimeNextOnTheFlyFoF *= All.TimeBetOnTheFlyFoF;} else {All.TimeNextOnTheFlyFoF += All.TimeBetOnTheFlyFoF;}}
#endif
#if defined(FOF) && defined(SUBFIND_HBT)
    if(All.TimeBetOnTheFlySubfind > (All.ComovingIntegrationOn ? 1. : 0.) && All.Time >= All.TimeNextOnTheFlySubfind && hbt_stars_on_true_state())
    {   /* catalogue-only output of the finders between snapshots (denser history than the snapshots give); held back while a KETJU or RUMI++ star is mid-step */
        const int hbt_nr = hbt_next_catalogue_only_number(All.TimeNextOnTheFlySubfind);   /* -1: a snapshot's catalogue was written since the scheduled time */
        if(hbt_nr >= 0) {fof_fof(hbt_nr);}
        while(All.Time >= All.TimeNextOnTheFlySubfind) {if(All.ComovingIntegrationOn) {All.TimeNextOnTheFlySubfind *= All.TimeBetOnTheFlySubfind;} else {All.TimeNextOnTheFlySubfind += All.TimeBetOnTheFlySubfind;}}
    }
#endif

#ifdef TRANSPORT_SUBCYCLE
    /* --- compute the global number of transport subcycles --- */
    {
        double min_transport_dt_local = MAX_REAL_NUMBER, max_hydro_dt_local = 0;
        for(int idx : ActiveParticleList) {
            if(P[idx].Type != 0 || P[idx].Mass <= 0) continue;
            double hydro_dt = get_particle_timestep_in_physical(idx);
            min_transport_dt_local = DMIN(min_transport_dt_local, CellP[idx].Transport_Dt_Subcycle);
            max_hydro_dt_local = DMAX(max_hydro_dt_local, hydro_dt);
        }
        double min_transport_dt_global, max_hydro_dt_global;
        MPI_Allreduce(&min_transport_dt_local, &min_transport_dt_global, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&max_hydro_dt_local, &max_hydro_dt_global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        All.Transport_Subcycle_N = 1;
        if(min_transport_dt_global > 0 && min_transport_dt_global < MAX_REAL_NUMBER && max_hydro_dt_global > min_transport_dt_global)
            All.Transport_Subcycle_N = IMIN((int)ceil(max_hydro_dt_global / min_transport_dt_global), TRANSPORT_SUBCYCLE);
        All.Transport_Subcycle_dt_fraction = 1.0 / (double)All.Transport_Subcycle_N;
        if(ThisTask == 0 && All.Transport_Subcycle_N > 1)
            printf("Transport subcycling: %d sub-steps (hydro_dt/transport_dt = %.1f)\n",
                   All.Transport_Subcycle_N, max_hydro_dt_global / min_transport_dt_global);
    }
    for(int transport_sub = 0; transport_sub < All.Transport_Subcycle_N; transport_sub++) {
#endif // TRANSPORT_SUBCYCLE

#ifdef RADTRANSFER
    CPU_Step[CPU_MISC] += measure_time();
#if defined(RT_SOURCE_INJECTION)
#ifndef TRANSPORT_SUBCYCLE /* subcycled: after the sub-step loop (below) */
    {
        int flag; flag=1;
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
        flag = Flag_FullStep; /* for continous injection, requires all sources and gas be active synchronously or else 2x-counts */
#endif
#if !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
        ESTEP_BEGIN(ESTEP_RT_INJECT);
        if(flag) {rt_source_injection();} /* source injection into neighbor gas particles (only on full timesteps, if using non-discrete scheme) */
        ESTEP_END(ESTEP_RT_INJECT);
#endif
    }
#endif
#endif
#if defined(RT_DIFFUSION_CG) /* use the CG method to solve the RT diffusion equation implicitly for all particles; do only on full timesteps, requires synchronous timestepping right now */
    if(Flag_FullStep) {All.Radiation_Ti_endstep = All.Ti_Current; rt_diffusion_cg_solve(); All.Radiation_Ti_begstep = All.Radiation_Ti_endstep;}
#endif
#if defined(RT_CHEM_PHOTOION) && !defined(COOLING)
#ifdef TRANSPORT_SUBCYCLE
    if(transport_sub == 0) /* chemistry update only on first sub-step (cooling handles it on subsequent sub-steps if TRANSPORT_SUBCYCLE_COOLING) */
#endif
    rt_update_chemistry(); /* chemistry updated at sub-stepping as well */
#ifdef OUTPUT_ADDITIONAL_RUNINFO
    if(Flag_FullStep) {rt_write_chemistry_stats();}
#endif
#endif
    CPU_Step[CPU_RTNONFLUXOPS] += measure_time();
#endif // RADTRANSFER block

    MCBAL_LOG("pre_photoion");
#if defined(GALSF_RESOLVEDISM_PHOTOION) && !defined(TREE_RAY_PI)
    /* TreeRay-PI supersedes the subgrid Stromgren search: continuous per-cell
     * ionization rates from the tree bands feed rt_phot_HI in sgchem instead. */
    ESTEP_BEGIN(ESTEP_PHOTOION);
    resolvedism_photoionize(); // resolved ISM Stromgren sphere photo-ionization
    ESTEP_END(ESTEP_PHOTOION);
#endif

    MCBAL_LOG("pre_cooling");
#ifdef TRANSPORT_SUBCYCLE
    /* --- recompute transport fluxes every sub-step and apply kick --- */
    transport_subcycle_exchange_fluxes();
    transport_subcycle_kick();
#endif

#if defined(TRANSPORT_SUBCYCLE_COOLING) && defined(COOLING) && !defined(RESOLVEDISM_ADIABATIC_NOCOOL)
    /* save DtInternalEnergy before cooling (it gets overwritten with CGS-converted value inside cooling).
       Restore the original code-units value before each sub-step so the CGS conversion isn't applied twice. */
    {
#ifndef COOLING_OPERATOR_SPLIT
        for(int idx : ActiveParticleList) {
            if(P[idx].Type == 0 && P[idx].Mass > 0)
                CellP[idx].Dt_Transport_Subcycle_Saved = CellP[idx].DtInternalEnergy;
        }
#endif
        cooling_parent_routine();
#ifndef COOLING_OPERATOR_SPLIT
        for(int idx : ActiveParticleList) {
            if(P[idx].Type == 0 && P[idx].Mass > 0)
                CellP[idx].DtInternalEnergy = CellP[idx].Dt_Transport_Subcycle_Saved;
        }
#endif
    }
    MPI_Barrier(MPI_COMM_WORLD); CPU_Step[CPU_COOLINGSFR] += measure_time();
#endif

#ifdef TRANSPORT_SUBCYCLE
    } /* end transport subcycle loop */
#if defined(RT_SOURCE_INJECTION) && !defined(GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION)
    { /* the sub-steps above advanced the step that ends now: the sources' photons for the coming step are transported by the
         sub-steps of the next sync, as the half-kick scheme does without subcycling */
        int flag = 1;
#if !defined(RT_INJECT_PHOTONS_DISCRETELY)
        flag = Flag_FullStep;
#endif
        if(flag) {rt_source_injection();}
    }
#endif
#if defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(COOLING_OPERATOR_SPLIT)
    /* zero DtInternalEnergy after the subcycle loop — the hydro work has been fully applied across all sub-steps */
    for(int idx : ActiveParticleList) {
        if(P[idx].Type == 0 && P[idx].Mass > 0 && CellP[idx].CoolingIsOperatorSplitThisTimestep==0)
            CellP[idx].DtInternalEnergy = 0;
    }
#endif
#endif

#if defined(COOLING) && !defined(TRANSPORT_SUBCYCLE_COOLING) && !defined(RESOLVEDISM_ADIABATIC_NOCOOL) /* NOCOOL = adiabatic test twin: skip the energy/chemistry update */
    ESTEP_BEGIN(ESTEP_COOLING);
    cooling_parent_routine(); // top-level cooling and chemistry subroutine //
    ESTEP_END(ESTEP_COOLING);
    CPU_Step[CPU_COOLINGSFR] += measure_time(); /* this rank's own cooling work; the wait for the slowest rank lands in the next collective */
#endif
    MCBAL_LOG("post_cooling");
#ifdef GALSF_RESOLVEDISM_DUST
    ESTEP_BEGIN(ESTEP_DUST);
    resolvedism_dust_evolve(); // ISM dust sputtering (operator-split after chemistry)
    ESTEP_END(ESTEP_DUST);
#endif


#ifdef GALSF /* star/sink particle formation */
    MCBAL_LOG("pre_starform_FB");
    MBARY_STEP("pre_sf_spawn");
#if defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
    double E_pre_sf = resolvedism_mech_energy_local(); /* SF energy sink for ENERGYinfo */
#endif
    ESTEP_BEGIN(ESTEP_SF_SPAWN);
    star_formation_parent_routine(); // top-level star formation routine (because this involves common particle conversions, want to keep this at end of this subroutine); books its own work to CPU_COOLINGSFR //
    ESTEP_END(ESTEP_SF_SPAWN);
    MBARY_STEP("post_sf_spawn");
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
    MBARY_STEP("pre_imf_accrete");
    ESTEP_BEGIN(ESTEP_IMF_ACCRETE);
    assign_stellar_masses(); // sample individual stellar masses from Kroupa IMF for newly formed star particles
    if(IMF_CellsConvertedThisCall > 0) {rearrange_particle_sequence();} /* cells a star took completely are at zero mass: remove them now (the count is global) */
    ESTEP_END(ESTEP_IMF_ACCRETE);
    MBARY_STEP("post_imf_accrete");
#endif
#if defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
    CumulSFEnergyRemoved += E_pre_sf - resolvedism_mech_energy_local();
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
#if defined(GALSF_RESOLVEDISM_SAMPLE_IMF) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && (defined(RADTRANSFER) || defined(TREE_RAY_PI))
    resolvedism_update_ion_photon_energy(); // BUGFIX 2026-07-29: table-driven <hnu>_ion (was hard-wired 27.2 eV -> 3x photoheating); before recompute so TreeRay Ion_luminosity uses fresh value
#endif
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
    recompute_resolvedism_fuv_luminosities(); // BUGFIX: re-evaluate stellar FUV/LW at current age each step (else stuck at PMS-zero -> G0 floor)
#endif
#endif
    CPU_Step[CPU_COOLINGSFR] += measure_time(); /* the Stella steps after star formation */
    CPU_Step[CPU_COOLSFRIMBAL] += measure_time();
    MCBAL_LOG("post_starform_FB");
#endif

#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    int i; for (int i : ActiveParticleList){if(P[i].Type == 5 && P[i].do_gas_search_this_timestep){P[i].dt_since_last_gas_search = 0;}}
#endif

}



void compute_statistics(void)
{
    if((All.Time - All.TimeLastStatistics) >= All.TimeBetStatistics)
    {
#if !defined(EVALPOTENTIAL)          // compute_potential is not defined if EVALPOTENTIAL is on //
#ifdef COMPUTE_POTENTIAL_ENERGY
        compute_potential();
#endif
#endif
        energy_statistics();	/* compute and output energy statistics */
        All.TimeLastStatistics += All.TimeBetStatistics;
    }
}



void execute_resubmit_command(void)
{
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s", All.ResubmitCommand);
    system(buf);
}



/*! This function finds the next synchronization point of the system
 * (i.e. the earliest point of time any of the particles needs a force
 * computation), and drifts the system to this point of time.  If the
 * system drifts over the desired time of a snapshot file, the
 * function will drift to this moment, generate an output, and then
 * resume the drift.
 */
#ifdef SINK_TRIGGERED_FINE_OUTPUT
/* Diagnostic branch runs: once the first sink exists, re-anchor the snapshot grid to that moment
   and refine it by SINK_TRIGGERED_FINE_OUTPUT, then stop after SINK_TRIGGERED_FINE_OUTPUT_COUNT
   snapshots. Output scheduling never feeds back into ti_next_kick_global -- the loop below only
   drifts to the output time and writes -- so this changes what is written, not what is integrated.

   State is file-scope rather than in All: restart files are a raw byte dump of that struct with no
   version guard (file_io/restart.cc:155), so a field added there would make restart files written
   by an unpatched build unreadable. The cost is that the counter resets if this run is itself
   restarted; acceptable for a one-shot diagnostic. */
#if !defined(SINK_TRIGGERED_FINE_OUTPUT_COUNT)
#define SINK_TRIGGERED_FINE_OUTPUT_COUNT (300)
#endif
static int FineOutputActive = 0, FineOutputCount = 0;

static int fine_output_sink_exists(void)
{
    int i, n_local = 0, n_global = 0;
    for(i = 0; i < NumPart; i++) {if(P[i].Type == 5) {n_local++;}}
    MPI_Allreduce(&n_local, &n_global, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    return n_global > 0;
}
#endif


void find_next_sync_point_and_drift(void)
{
  int n, i, prev;
  integertime dt_bin, ti_next_for_bin, ti_next_kick, ti_next_kick_global;
  int highest_active_bin, highest_occupied_bin;
  double timeold;

  timeold = All.Time;

  All.NumCurrentTiStep++;	/* we are now moving to the next sync point */

  /* find the next kick time. One reduction of the global bin occupancy gives it, and below the active count and
     the highest active and occupied bins: each is a min/sum/max over bins, so global counts give what separate
     per-quantity reductions gave. */
  long long bincount_glob[TIMEBINS];
  {
    long long bincount_loc[TIMEBINS];
    for(n = 0; n < TIMEBINS; n++) {bincount_loc[n] = TimeBinCount[n];}
    MPI_Allreduce(bincount_loc, bincount_glob, TIMEBINS, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  }
  for(n = 0; n < TIMEBINS; n++) {if(bincount_glob[n]) {break;}}
  All.LowestOccupiedTimeBin = (n < TIMEBINS) ? n : 0;
  for(n = 0, ti_next_kick = TIMEBASE, highest_occupied_bin = 0; n < TIMEBINS; n++)
    {
      if(bincount_glob[n])
	{
	  if(n > 0)
	    {
	      highest_occupied_bin = n;
	      dt_bin = GET_INTEGERTIME_FROM_TIMEBIN(n);
	      ti_next_for_bin = (All.Ti_Current / dt_bin) * dt_bin + dt_bin;	/* next kick time for this timebin */
	    }
	  else
	    {
	      dt_bin = 0;
	      ti_next_for_bin = All.Ti_Current;
	    }

	  if(ti_next_for_bin < ti_next_kick)
	    ti_next_kick = ti_next_for_bin;
	}
    }

  ti_next_kick_global = ti_next_kick;

#ifdef SINK_TRIGGERED_FINE_OUTPUT
  if(!FineOutputActive && fine_output_sink_exists())
    {
      All.TimeBetSnapshot /= (double) SINK_TRIGGERED_FINE_OUTPUT;
      All.TimeOfFirstSnapshot = All.Time;  /* anchor the fine grid at formation, so the first fine
                                              snapshot is written at this sync point */
      All.Ti_nextoutput = find_next_outputtime(All.Ti_Current);
      FineOutputActive = 1;
      if(ThisTask == 0)
        {
          printf("SINK_TRIGGERED_FINE_OUTPUT: first sink present at Time=%g. TimeBetSnapshot -> %g; "
                 "stopping after %d snapshots.\n", All.Time, All.TimeBetSnapshot,
                 (int) SINK_TRIGGERED_FINE_OUTPUT_COUNT);
          fflush(stdout);
        }
    }
#endif

  while(ti_next_kick_global >= All.Ti_nextoutput && All.Ti_nextoutput >= 0)
    {
        All.Ti_Current = All.Ti_nextoutput;

        if(All.ComovingIntegrationOn) {All.Time = All.TimeBegin * exp(All.Ti_Current * All.Timebase_interval);}
            else {All.Time = All.TimeBegin + All.Ti_Current * All.Timebase_interval;}

        set_cosmo_factors_for_current_time();

        move_particles(All.Ti_nextoutput);
        MPI_Barrier(MPI_COMM_WORLD); CPU_Step[CPU_DRIFT] += measure_time();

#ifdef OUTPUT_POTENTIAL
#if !defined(EVALPOTENTIAL) || (defined(EVALPOTENTIAL) && defined(OUTPUT_RECOMPUTE_POTENTIAL))
        domain_Decomposition(0, 0, 0);
        compute_potential();
#endif
#endif

#ifdef KETJU_REGULARIZATION
        ketju_swap_output_velocities(); /* members ending their step here: write the MSTAR velocity, not the chord one */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_swap_output_state();   /* stars ending their step here: RUMI++'s position and velocity, not the chord ones */
#endif
        savepositions(All.SnapshotFileCount++);	/* write snapshot file */
#ifdef STARS_INTEGRATED_BY_RUMI
        rumi_swap_output_state();
#endif
#ifdef KETJU_REGULARIZATION
        ketju_swap_output_velocities();
#endif
#ifdef SINK_TRIGGERED_FINE_OUTPUT
        if(FineOutputActive && ++FineOutputCount >= SINK_TRIGGERED_FINE_OUTPUT_COUNT)
          {
            if(ThisTask == 0)
              {
                printf("SINK_TRIGGERED_FINE_OUTPUT: wrote %d post-formation snapshots at Time=%g. "
                       "Stopping.\n", FineOutputCount, All.Time);
                fflush(stdout);
              }
            /* every rank is inside this loop together, so the collective finalize is safe */
            endrun(0);
          }
#endif
        All.Ti_nextoutput = find_next_outputtime(All.Ti_nextoutput + 1);
    }


  All.Previous_Ti_Current = All.Ti_Current;
  All.Ti_Current = ti_next_kick_global;

  if(All.ComovingIntegrationOn) {All.Time = All.TimeBegin * exp(All.Ti_Current * All.Timebase_interval);}
    else {All.Time = All.TimeBegin + All.Ti_Current * All.Timebase_interval;}

  set_cosmo_factors_for_current_time();
#ifdef BOX_SHEARING
    calc_shearing_box_pos_offset();
#endif

#ifdef GR_TABULATED_COSMOLOGY_G
  All.G = All.Gini * dGfak(All.Time);
#endif

  All.TimeStep = All.Time - timeold;

  /* mark the bins that will be active */
  for(n = 1, TimeBinActive[0] = 1, NumForceUpdate = TimeBinCount[0], GlobNumForceUpdate = bincount_glob[0], highest_active_bin = 0; n < TIMEBINS; n++)
    {
      dt_bin = GET_INTEGERTIME_FROM_TIMEBIN(n);
      if((ti_next_kick_global % dt_bin) == 0)
	{
	  TimeBinActive[n] = 1;
	  NumForceUpdate += TimeBinCount[n];
	  GlobNumForceUpdate += bincount_glob[n];
	  if(bincount_glob[n])
	    highest_active_bin = n;
	}
      else
	TimeBinActive[n] = 0;
    }

  All.NumForcesSinceLastDomainDecomp += GlobNumForceUpdate;
  All.HighestActiveTimeBin = highest_active_bin;
  All.HighestOccupiedTimeBin = highest_occupied_bin;

  if(GlobNumForceUpdate == All.TotNumPart)
    {
      Flag_FullStep = 1;
      if(All.HighestActiveTimeBin != All.HighestOccupiedTimeBin)
	terminate("Something is wrong with the time bins.\n");
    }
  else
    Flag_FullStep = 0;




  /* move the new set of active/synchronized particles. Note: We do not yet call make_list_of_active_particles(), since we
   * may still need to old list in the dynamic tree update */
  for(n = 0, prev = -1; n < TIMEBINS; n++)
    {if(TimeBinActive[n]) {for(i = FirstInTimeBin[n]; i >= 0; i = NextInTimeBin[i]) {drift_particle(i, All.Ti_Current);}}}

#ifdef KETJU_REGULARIZATION
  ketju_set_final_velocities(); /* swap in true physical velocities after drift (velocity trick) */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
  rumi_finish_drift();          /* stars ending their RUMI++ step: its position and velocity */
#endif

}


void make_list_of_active_particles(void)
{
    ActiveParticleList.clear();
    for(int n = 0; n < TIMEBINS; n++)
    {
        if(TimeBinActive[n])
        {
            for(int i = FirstInTimeBin[n]; i >= 0; i = NextInTimeBin[i])
            {
                if(P[i].Mass > 0) {ActiveParticleList.push_back(i);}
            }
        }
    }
    /* index order, not the order in which particles happened to join their bins: that history is not in a restart
       file (a resume rebuilds the bin lists by index), and loops over this list are not order-blind (a neighbour
       shared by two active cells accumulates their contributions in list order) */
    std::sort(ActiveParticleList.begin(), ActiveParticleList.end());
}





/*! this function returns the next output time that is equal or larger to
 *  ti_curr
 */
integertime find_next_outputtime(integertime ti_curr)
{
  long long i, iter = 0;
  integertime ti, ti_next;
  double next, time;

  DumpFlag = 1;
  ti_next = -1;


  if(All.OutputListOn)
    {
      for(i = 0; i < All.OutputListLength; i++)
	{
	  time = All.OutputListTimes[i];

	  if(time >= All.TimeBegin && time <= All.TimeMax)
	    {
	      if(All.ComovingIntegrationOn) {ti = (integertime) (log(time / All.TimeBegin) / All.Timebase_interval);}
          else {ti = (integertime) ((time - All.TimeBegin) / All.Timebase_interval);}

	      if(ti >= ti_curr)
		{
		  if(ti_next == -1)
		    {
		      ti_next = ti;
		      DumpFlag = All.OutputListFlag[i];
		      if(i > All.SnapshotFileCount) {All.SnapshotFileCount = i;}
		    }

		  if(ti_next > ti)
		    {
		      ti_next = ti;
		      DumpFlag = All.OutputListFlag[i];
		      if(i > All.SnapshotFileCount) {All.SnapshotFileCount = i;}
		    }
		}
	    }
	}
    }
  else
    {
      if(All.ComovingIntegrationOn)
	{
	  if(All.TimeBetSnapshot <= 1.0)
	    {
	      printf("TimeBetSnapshot > 1.0 required for your simulation.\n");
	      endrun(13123);
	    }
	}
      else
	{
	  if(All.TimeBetSnapshot <= 0.0)
	    {
	      printf("TimeBetSnapshot > 0.0 required for your simulation.\n");
	      endrun(13123);
	    }
	}
      time = All.TimeOfFirstSnapshot;

      iter = 0;

      while(time < All.TimeBegin)
	{
	  if(All.ComovingIntegrationOn)
	    time *= All.TimeBetSnapshot;
	  else
	    time += All.TimeBetSnapshot;

	  iter++;

	  if(iter > 10000000000)
	    {
          printf("Can't determine next output time. iter=%lld time=%g All.TimeBegin=%g All.TimeBetSnapshot=%g All.TimeOfFirstSnapshot=%g \n",iter,time,All.TimeBegin,All.TimeBetSnapshot,All.TimeOfFirstSnapshot);
	      endrun(110);
	    }
	}
      while(time <= All.TimeMax)
	{
	  if(All.ComovingIntegrationOn) {ti = (integertime) (log(time / All.TimeBegin) / All.Timebase_interval);}
        else {ti = (integertime) ((time - All.TimeBegin) / All.Timebase_interval);}

	  if(ti >= ti_curr)
	    {
	      ti_next = ti;
	      break;
	    }

	  if(All.ComovingIntegrationOn)
	    time *= All.TimeBetSnapshot;
	  else
	    time += All.TimeBetSnapshot;

	  iter++;

	  if(iter > 10000000000)
	    {
          printf("Can't determine next output time. iter=%lld time=%g All.TimeBegin=%g All.TimeMax=%g All.TimeBetSnapshot=%g All.TimeOfFirstSnapshot=%g All.Timebase_interval=%g \n",iter,time,All.TimeBegin,All.TimeMax,All.TimeBetSnapshot,All.TimeOfFirstSnapshot,All.Timebase_interval);
	      endrun(111);
	    }
	}
    }


  if(ti_next == -1)
    {
      ti_next = 2 * TIMEBASE;	/* this will prevent any further output */
      if(ThisTask == 0) {printf("\nThere is no valid time for a further snapshot file.\n");}
    }
  else
    {
      if(All.ComovingIntegrationOn) {next = All.TimeBegin * exp(ti_next * All.Timebase_interval);}
      else {next = All.TimeBegin + ti_next * All.Timebase_interval;}

      if(ThisTask == 0) {printf("\nSetting next time for snapshot file to Time_next= %.16g  (DumpFlag=%d)\n", next, DumpFlag);}

    }

  return ti_next;
}




/*! This routine writes for every synchronisation point in the timeline information to two log-files:
 * In FdInfo, we just list the timesteps that have been done, while in
 * FdTimebins we inform about the distribution of particles over the timebins, and which timebins are active on this step.
 * code is stored.
 */
void output_log_messages(void)
{
  double z;
  int i, j;
  long long tot, tot_gas;
  long long tot_count[TIMEBINS];
  long long tot_count_gas[TIMEBINS];
  long long tot_cumulative[TIMEBINS];
  double weight, corr_weight; /* 2^(bins below the highest occupied): beyond an int after 31 bins */
  double sum, avg_CPU_TimeBin[TIMEBINS], frac_CPU_TimeBin[TIMEBINS];

#if defined(IO_SUPPRESS_TIMEBIN_STDOUT)
  int print_timebins = (All.HighestActiveTimeBin>=(TIMEBINS-IO_SUPPRESS_TIMEBIN_STDOUT)); /* identical on every rank */
#else
  int print_timebins = 1;
#endif
  if(!print_timebins) {output_extra_log_messages(); return;} /* the bin census below only feeds rank 0's print */
  {
    long long cnt_loc[2*TIMEBINS], cnt_glob[2*TIMEBINS];
    for(i = 0; i < TIMEBINS; i++) {cnt_loc[i] = TimeBinCount[i]; cnt_loc[TIMEBINS+i] = TimeBinCountGas[i];}
    MPI_Reduce(cnt_loc, cnt_glob, 2*TIMEBINS, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask == 0) {for(i = 0; i < TIMEBINS; i++) {tot_count[i] = cnt_glob[i]; tot_count_gas[i] = cnt_glob[TIMEBINS+i];}}
  }

    if(ThisTask == 0)
    {
        if(All.ComovingIntegrationOn)
        {
            z = 1.0 / (All.Time) - 1;
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdInfo, "Sync-Point %lld, Time: %.16g, Redshift: %g, Nf = %d%09d, Systemstep: %g, Dloga: %g\n",
                    (long long) All.NumCurrentTiStep, All.Time, z, (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
            fflush(FdInfo);
            fprintf(FdTimebin, "Sync-Point %lld, Time: %.16g, Redshift: %g, Systemstep: %g, Dloga: %g\n", (long long) All.NumCurrentTiStep, All.Time, z, All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
#endif
            printf("\nSync-Point %lld, Time: %.16g, Redshift: %g, Systemstep: %g, Dloga: %g\n", (long long) All.NumCurrentTiStep, All.Time, z, All.TimeStep, log(All.Time) - log(All.Time - All.TimeStep));
        }
        else
        {
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdInfo, "Sync-Point %lld, Time: %.16g, Nf = %d%09d, Systemstep: %g\n", (long long) All.NumCurrentTiStep,
                    All.Time, (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), All.TimeStep);
            fflush(FdInfo);
            fprintf(FdTimebin, "Sync-Point %lld, Time: %.16g, Systemstep: %g\n", (long long) All.NumCurrentTiStep, All.Time, All.TimeStep);
#endif
            printf("\nSync-Point %lld, Time: %.16g, Systemstep: %g\n", (long long) All.NumCurrentTiStep, All.Time, All.TimeStep);
        }

        for(i = 1, tot_cumulative[0] = tot_count[0]; i < TIMEBINS; i++) {tot_cumulative[i] = tot_count[i] + tot_cumulative[i - 1];}


      for(i = 0; i < TIMEBINS; i++)
	{
	  for(j = 0, sum = 0; j < All.CPU_TimeBinCountMeasurements[i]; j++) {sum += All.CPU_TimeBinMeasurements[i][j];}
	  if(All.CPU_TimeBinCountMeasurements[i]) {avg_CPU_TimeBin[i] = sum / All.CPU_TimeBinCountMeasurements[i];} else {avg_CPU_TimeBin[i] = 0;}
	}

      /* each bin's share of the CPU time: its average cost weighted by how often it is active relative to the highest
         occupied bin, for every occupied bin, including those below an empty one */
      for(i = 0; i < TIMEBINS; i++) {frac_CPU_TimeBin[i] = 0;}
      for(i = All.HighestOccupiedTimeBin, weight = 1, sum = 0; i >= 0; i--, weight *= 2)
	{
	  if(tot_count[i] <= 0) {continue;}
	  corr_weight = (weight > 1) ? weight / 2 : weight;
	  frac_CPU_TimeBin[i] = corr_weight * avg_CPU_TimeBin[i];
	  sum += frac_CPU_TimeBin[i];
	}

      for(i = All.HighestOccupiedTimeBin; i >= 0; i--) {if(sum) {frac_CPU_TimeBin[i] /= sum;}}


        printf("Occupied timebins: non-cells     cells       dt                 cumulative A D    avg-time  cpu-frac\n");
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin,"Occupied timebins: non-cells     cells       dt                 cumulative A D    avg-time  cpu-frac\n");
#endif
        for(i = TIMEBINS - 1, tot = tot_gas = 0; i >= 0; i--)
            if(tot_count_gas[i] > 0 || tot_count[i] > 0)
            {
                printf(" %c  bin=%2d      %10llu  %10llu   %16.12f       %10llu %c %c  %10.2f    %5.1f%%\n", TimeBinActive[i] ? 'X' : ' ', i, tot_count[i] - tot_count_gas[i], tot_count_gas[i],
                       GET_INTEGERTIME_FROM_TIMEBIN(i) * All.Timebase_interval, tot_cumulative[i], (i == All.HighestActiveTimeBin) ? '<' : ' ',
                       (tot_cumulative[i] > All.TreeDomainUpdateFrequency * All.TotNumPart) ? '*' : ' ', avg_CPU_TimeBin[i], 100.0 * frac_CPU_TimeBin[i]);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
                fprintf(FdTimebin," %c  bin=%2d      %10llu  %10llu   %16.12f       %10llu %c %c  %10.2f    %5.1f%%\n", TimeBinActive[i] ? 'X' : ' ', i, tot_count[i] - tot_count_gas[i], tot_count_gas[i],
                        GET_INTEGERTIME_FROM_TIMEBIN(i) * All.Timebase_interval, tot_cumulative[i], (i == All.HighestActiveTimeBin) ? '<' : ' ',
                        (tot_cumulative[i] > All.TreeDomainUpdateFrequency * All.TotNumPart) ? '*' : ' ', avg_CPU_TimeBin[i], 100.0 * frac_CPU_TimeBin[i]);
#endif
                if(TimeBinActive[i])
                {
                    tot += tot_count[i];
                    tot_gas += tot_count_gas[i];
                }
            }
        printf("               ------------------------\n");
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin, "               ------------------------\n");
#endif
#ifdef PMGRID
        if(All.PM_Ti_endstep == All.Ti_Current)
        {
            printf("PM-Step. Total: %10llu  %10llu    Sum: %10llu\n\n", tot - tot_gas, tot_gas, tot);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdTimebin, "PM-Step. Total: %10llu  %10llu    Sum: %10llu\n", tot - tot_gas, tot_gas, tot);
#endif
        }
        else
#endif
        {
            printf("Total active:   %10llu  %10llu    Sum: %10llu\n\n", tot - tot_gas, tot_gas, tot);
#ifdef OUTPUT_ADDITIONAL_RUNINFO
            fprintf(FdTimebin, "Total active:   %10llu  %10llu    Sum: %10llu\n", tot - tot_gas, tot_gas, tot);
#endif
        }
#ifdef OUTPUT_ADDITIONAL_RUNINFO
        fprintf(FdTimebin, "\n");
        fflush(FdTimebin);
#endif
    }

  output_extra_log_messages();
}




void write_cpu_log(void)
{
  double max_CPU_Step[CPU_PARTS], avg_CPU_Step[CPU_PARTS], t0, t1, tsum; int i; t0=0; t1=0; tsum=0;
  CPU_Step[CPU_MISC] += measure_time();

  for(i = 1, CPU_Step[0] = 0; i < CPU_PARTS; i++) {CPU_Step[0] += CPU_Step[i];}

  MPI_Reduce(CPU_Step, max_CPU_Step, CPU_PARTS, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(CPU_Step, avg_CPU_Step, CPU_PARTS, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  double maint_loc[3] = {TreeMaintTime_SwapPointers, TreeMaintTime_Rearrange, (double) TreeMaintCount_SwapPointers}, maint_max[3];
  MPI_Reduce(maint_loc, maint_max, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD); /* rank-local work: report the worst rank */
#ifdef TREE_INTEGRITY_AUDITS
  /* the geometry audit's box-containment check only reports (see force_tree_geometry_audit), so its
     running totals are the only place a growing containment problem would show */
  double geo_loc[13] = {(double) TreeGeoAuditCount, (double) TreeGeoAuditBoxCount, TreeGeoAuditWorstLen, TreeGeoAuditWorstH,
                        (double) TreeMomAuditCount, (double) TreeMomAuditCarried, TreeMomAuditWorstCOM, TreeMomAuditWorstCOMWiden, TreeMomAuditWorstDV,
                        (double) TreeMomAuditVmaxShort, (double) TreeMomAuditSoftShort, TreeMomAuditWorstVmaxShort, TreeMomAuditWorstSoftShort}, geo_max[13];
  MPI_Reduce(geo_loc, geo_max, 13, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
#endif

  if(ThisTask == 0)
    {
      for(i = 0; i < CPU_PARTS; i++) {avg_CPU_Step[i] /= NTask;}

#ifdef OUTPUT_ADDITIONAL_RUNINFO
      put_symbol(0.0, 1.0, '#');
      for(i = 1, tsum = 0.0; i < CPU_PARTS; i++)
      {
            if(max_CPU_Step[i] > 0)
            {
              t0 = tsum; t1 = t0 + avg_CPU_Step[i] * (avg_CPU_Step[i] / max_CPU_Step[i]);
              put_symbol(t0 / avg_CPU_Step[0], t1 / avg_CPU_Step[0], CPU_Symbol[i]);
              tsum += t1 - t0;

              t0 = tsum; t1 = t0 + avg_CPU_Step[i] * ((max_CPU_Step[i] - avg_CPU_Step[i]) / max_CPU_Step[i]);
              put_symbol(t0 / avg_CPU_Step[0], t1 / avg_CPU_Step[0], CPU_SymbolImbalance[i]);
              tsum += t1 - t0;
            }
      }
      put_symbol(tsum / max_CPU_Step[0], 1.0, '-');
      fprintf(FdBalance, "Step=%7lld  sec=%10.3f  Nf=%2d%09d  %s\n", (long long) All.NumCurrentTiStep, max_CPU_Step[0], (int) (GlobNumForceUpdate / 1000000000), (int) (GlobNumForceUpdate % 1000000000), CPU_String); fflush(FdBalance);
#endif

      if(All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin] == NUMBER_OF_MEASUREMENTS_TO_RECORD)
	{
	  All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin]--;
	  memmove(&All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][0], &All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][1], (NUMBER_OF_MEASUREMENTS_TO_RECORD - 1) * sizeof(double));
	}

      All.CPU_TimeBinMeasurements[All.HighestActiveTimeBin][All.CPU_TimeBinCountMeasurements[All.HighestActiveTimeBin]++] = max_CPU_Step[0];
    }

    CPUThisRun += CPU_Step[0];

    /* Per-step timing log, opt-in with GIZMO_STEP_LOG=1: one line per step on rank 0 with the active
       count, the top active bin, and the rank-average and rank-max of every CPU_* part (indices as
       in constants.h). cpu.txt only prints at global syncs, which hides how the cost is distributed
       over the timestep hierarchy; this is the raw material for that question. */
    if(ThisTask == 0)
    {
        static FILE *fd_steps = NULL; static int steplog_checked = 0;
        if(!steplog_checked)
        {
            steplog_checked = 1;
            const char *e = getenv("GIZMO_STEP_LOG");
            if(e && atoi(e) > 0)
            {
                char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%ssteps.txt", All.OutputDir);
                fd_steps = fopen(buf, RestartFlag == 1 ? "a" : "w");
                if(fd_steps) {fprintf(fd_steps, "# step time nactive top_active_bin top_occupied_bin wall_max wall_avg then avg[1..%d] then max[1..%d]\n", CPU_PARTS-1, CPU_PARTS-1);}
            }
        }
        if(fd_steps)
        {
            fprintf(fd_steps, "%lld %.10g %lld %d %d %.6g %.6g", (long long) All.NumCurrentTiStep, All.Time, (long long) GlobNumForceUpdate, All.HighestActiveTimeBin, All.HighestOccupiedTimeBin, max_CPU_Step[0], avg_CPU_Step[0]);
            for(i = 1; i < CPU_PARTS; i++) {fprintf(fd_steps, " %.4g", avg_CPU_Step[i]);}
            for(i = 1; i < CPU_PARTS; i++) {fprintf(fd_steps, " %.4g", max_CPU_Step[i]);}
            fprintf(fd_steps, "\n");
            if(All.NumCurrentTiStep % 50 == 0) {fflush(fd_steps);}
        }
    }

    for(i = 0; i < CPU_PARTS; i++) {CPU_Step[i] = 0;}
    if(ThisTask == 0)
    {
        for(i = 0; i < CPU_PARTS; i++) {All.CPU_Sum[i] += avg_CPU_Step[i];}
    }

#ifndef OUTPUT_ADDITIONAL_RUNINFO
    if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) // only do the actual -print- operation on global timesteps
#endif
  {
#if defined(COOLING) && defined(COOLING_ITERATION_COUNTERS)
    /* evaluation counts since the last print: rank-summed (work) and rank-max (imbalance), then reset */
    long long cool_cnt_sum[COOL_ITER_NCOUNTERS], cool_cnt_max[COOL_ITER_NCOUNTERS];
    MPI_Reduce(CoolIterCount, cool_cnt_sum, COOL_ITER_NCOUNTERS, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(CoolIterCount, cool_cnt_max, COOL_ITER_NCOUNTERS, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    for(i = 0; i < COOL_ITER_NCOUNTERS; i++) {CoolIterCount[i] = 0;}
#endif
  if(ThisTask == 0)
    {
      fprintf(FdCPU, "Step %lld, Time: %.16g, CPUs: %d\n",(long long) All.NumCurrentTiStep, All.Time, NTask);
      fprintf(FdCPU, "Nactive=%lld, Imbal(Max/Mean)=%g \n", (long long) GlobNumForceUpdate, (max_CPU_Step[0]/(MIN_REAL_NUMBER + avg_CPU_Step[0])-1.)*NTask+1.);
#if defined(COOLING) && defined(COOLING_ITERATION_COUNTERS)
      fprintf(FdCPU, "CoolIter(sum/max over ranks): cells=%lld/%lld rate_evals=%lld/%lld u2T_calls=%lld/%lld u2T_iters=%lld/%lld fabr_calls=%lld/%lld ne_iters=%lld/%lld dustsolves=%lld/%lld dust_dE_evals=%lld/%lld\n",
              cool_cnt_sum[0], cool_cnt_max[0], cool_cnt_sum[1], cool_cnt_max[1], cool_cnt_sum[2], cool_cnt_max[2], cool_cnt_sum[3], cool_cnt_max[3],
              cool_cnt_sum[4], cool_cnt_max[4], cool_cnt_sum[5], cool_cnt_max[5], cool_cnt_sum[6], cool_cnt_max[6], cool_cnt_sum[7], cool_cnt_max[7]);
#endif
      fprintf(FdCPU, "TreeOps: build=%lld refresh=%lld decomp=%lld light=%lld defer=%lld escalate=%lld rearrange=%lld condemned_walk=%lld swap_s=%.2f rearr_s=%.2f swaps=%lld repair=%lld\n", TreeOpsCount[TREEOPS_BUILD], TreeOpsCount[TREEOPS_REFRESH], TreeOpsCount[TREEOPS_DECOMP], TreeOpsCount[TREEOPS_DECOMP_LIGHT], TreeOpsCount[TREEOPS_DEFER], TreeOpsCount[TREEOPS_ESCALATE], TreeOpsCount[TREEOPS_REARRANGE], TreeOpsCount[TREEOPS_CONDEMNED_WALK], maint_max[0], maint_max[1], (long long) maint_max[2], TreeOpsCount[TREEOPS_REPAIR]);
#ifdef TREE_INTEGRITY_AUDITS
      fprintf(FdCPU, "TreeGeoAudit: audits=%lld box_excess_audits=%lld worst_excess=%.3g len %.3g h\n", (long long) geo_max[0], (long long) geo_max[1], geo_max[2], geo_max[3]);
      fprintf(FdCPU, "TreeMomAudit: audits=%lld carried_node_checks=%lld worst_carried_com=%.3g len %.3g widening worst_carried_dv=%.3g vmax_short=%lld (worst x%.3g) maxsoft_short_predicted=%lld (worst x%.3g)\n",
              (long long) geo_max[4], (long long) geo_max[5], geo_max[6], geo_max[7], geo_max[8], (long long) geo_max[9], geo_max[11], (long long) geo_max[10], geo_max[12]);
#endif
      fprintf(FdCPU,
	      "total         %10.2f  %5.1f%%\n"
	      "tree+gravity  %10.2f  %5.1f%%\n"
	      "   treebuild  %10.2f  %5.1f%%\n"
	      "   treewalk   %10.2f  %5.1f%%\n"
	      "   treecomm   %10.2f  %5.1f%%\n"
	      "   treeimbal  %10.2f  %5.1f%%\n"
#ifdef PMGRID
          "pm-gravity    %10.2f  %5.1f%%\n"
#endif
#if !defined(EVALPOTENTIAL) && (defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL))
          "potentialeval %10.2f  %5.1f%%\n"
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
	      "ags-nongas    %10.2f  %5.1f%%\n"
	      "   agsdensity %10.2f  %5.1f%%\n"
	      "   agscomm    %10.2f  %5.1f%%\n"
	      "   agsimbal   %10.2f  %5.1f%%\n"
          "   agsmisc    %10.2f  %5.1f%%\n"
#endif
#ifdef TURB_DIFF_DYNAMIC
          "dyndiff       %10.2f  %5.1f%%\n"
          "   compute    %10.2f  %5.1f%%\n"
          "   comm       %10.2f  %5.1f%%\n"
          "   wait       %10.2f  %5.1f%%\n"
          "   misc       %10.2f  %5.1f%%\n"
          "velsmooth     %10.2f  %5.1f%%\n"
          "   compute    %10.2f  %5.1f%%\n"
          "   comm       %10.2f  %5.1f%%\n"
          "   wait       %10.2f  %5.1f%%\n"
          "   misc       %10.2f  %5.1f%%\n"
#endif
	      "hydro/fluids  %10.2f  %5.1f%%\n"
	      "   dens+grad  %10.2f  %5.1f%%\n"
	      "   denscomm   %10.2f  %5.1f%%\n"
	      "   densimbal  %10.2f  %5.1f%%\n"
	      "   hydrofrc   %10.2f  %5.1f%%\n"
	      "   hydcomm    %10.2f  %5.1f%%\n"
	      "   hydimbal   %10.2f  %5.1f%%\n"
	      "   hmaxupdate %10.2f  %5.1f%%\n"
          "   hydmisc    %10.2f  %5.1f%%\n"
	      "domain        %10.2f  %5.1f%%\n"
          "peano         %10.2f  %5.1f%%\n"
#ifdef FOF
          "fof/subfind   %10.2f  %5.1f%%\n"
#endif
          "drift/splitmg %10.2f  %5.1f%%\n"
	      "kicks         %10.2f  %5.1f%%\n"
	      "io/snapshots  %10.2f  %5.1f%%\n"
#ifdef COOLING
	      "cooling+chem  %10.2f  %5.1f%%\n"
#endif
#ifdef COOLING
	      " coolsfrimbal %10.2f  %5.1f%%\n"
#endif
#ifdef SINK_PARTICLES
	      "sinks         %10.2f  %5.1f%%\n"
#endif
#ifdef GRAIN_FLUID
          "grains        %10.2f  %5.1f%%\n"
#endif
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
          "mech_fb_loop  %10.2f  %5.1f%%\n"
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
          "hII_fb_loop   %10.2f  %5.1f%%\n"
#endif
#if defined(GALSF_FB_FIRE_RT_LOCALRP)
          "localwindkik  %10.2f  %5.1f%%\n"
#endif
#if defined(RADTRANSFER)
          "rt_nonfluxops %10.2f  %5.1f%%\n"
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
          "rumi          %10.2f  %5.1f%%\n"
#endif
#ifdef KETJU_REGULARIZATION
          "ketju         %10.2f  %5.1f%%\n"
          "   kj_limit   %10.2f  %5.1f%%\n"
          "   kj_find    %10.2f  %5.1f%%\n"
          "   kj_exch    %10.2f  %5.1f%%\n"
          "   kj_mstar   %10.2f  %5.1f%%\n"
          "   kj_scatter %10.2f  %5.1f%%\n"
          "   kj_finish  %10.2f  %5.1f%%\n"
#endif
          "misc          %10.2f  %5.1f%%\n",

    All.CPU_Sum[CPU_ALL], 100.0,
    All.CPU_Sum[CPU_TREEWALK1] + All.CPU_Sum[CPU_TREEWALK2] + All.CPU_Sum[CPU_TREESEND] + All.CPU_Sum[CPU_TREERECV]
              + All.CPU_Sum[CPU_TREEWAIT1] + All.CPU_Sum[CPU_TREEWAIT2] + All.CPU_Sum[CPU_TREEBUILD] + All.CPU_Sum[CPU_TREEMISC],
    (All.CPU_Sum[CPU_TREEWALK1] + All.CPU_Sum[CPU_TREEWALK2] + All.CPU_Sum[CPU_TREESEND] + All.CPU_Sum[CPU_TREERECV]
              + All.CPU_Sum[CPU_TREEWAIT1] + All.CPU_Sum[CPU_TREEWAIT2] + All.CPU_Sum[CPU_TREEBUILD] + All.CPU_Sum[CPU_TREEMISC]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_TREEBUILD], (All.CPU_Sum[CPU_TREEBUILD]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_TREEWALK1] + All.CPU_Sum[CPU_TREEWALK2], (All.CPU_Sum[CPU_TREEWALK1] + All.CPU_Sum[CPU_TREEWALK2]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_TREESEND] + All.CPU_Sum[CPU_TREERECV], (All.CPU_Sum[CPU_TREESEND] + All.CPU_Sum[CPU_TREERECV]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_TREEWAIT1] + All.CPU_Sum[CPU_TREEWAIT2], (All.CPU_Sum[CPU_TREEWAIT1] + All.CPU_Sum[CPU_TREEWAIT2]) / All.CPU_Sum[CPU_ALL] * 100,
#ifdef PMGRID
    All.CPU_Sum[CPU_MESH], (All.CPU_Sum[CPU_MESH]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#if !defined(EVALPOTENTIAL) && (defined(COMPUTE_POTENTIAL_ENERGY) || defined(OUTPUT_POTENTIAL))
    All.CPU_Sum[CPU_POTENTIAL], (All.CPU_Sum[CPU_POTENTIAL]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
    All.CPU_Sum[CPU_AGSDENSCOMPUTE] + All.CPU_Sum[CPU_AGSDENSWAIT] + All.CPU_Sum[CPU_AGSDENSCOMM] + All.CPU_Sum[CPU_AGSDENSMISC],
              (All.CPU_Sum[CPU_AGSDENSCOMPUTE] + All.CPU_Sum[CPU_AGSDENSWAIT] + All.CPU_Sum[CPU_AGSDENSCOMM] + All.CPU_Sum[CPU_AGSDENSMISC]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_AGSDENSCOMPUTE], (All.CPU_Sum[CPU_AGSDENSCOMPUTE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_AGSDENSCOMM], (All.CPU_Sum[CPU_AGSDENSCOMM]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_AGSDENSWAIT], (All.CPU_Sum[CPU_AGSDENSWAIT]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_AGSDENSMISC], (All.CPU_Sum[CPU_AGSDENSMISC]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#ifdef TURB_DIFF_DYNAMIC
    (All.CPU_Sum[CPU_DYNDIFFCOMPUTE] + All.CPU_Sum[CPU_DYNDIFFWAIT] + All.CPU_Sum[CPU_DYNDIFFCOMM] + All.CPU_Sum[CPU_DYNDIFFMISC]), (All.CPU_Sum[CPU_DYNDIFFCOMPUTE] + All.CPU_Sum[CPU_DYNDIFFWAIT] + All.CPU_Sum[CPU_DYNDIFFCOMM] + All.CPU_Sum[CPU_DYNDIFFMISC]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DYNDIFFCOMPUTE], (All.CPU_Sum[CPU_DYNDIFFCOMPUTE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DYNDIFFWAIT], (All.CPU_Sum[CPU_DYNDIFFWAIT]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DYNDIFFCOMM], (All.CPU_Sum[CPU_DYNDIFFCOMM]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DYNDIFFMISC], (All.CPU_Sum[CPU_DYNDIFFMISC]) / All.CPU_Sum[CPU_ALL] * 100,
    (All.CPU_Sum[CPU_IMPROVDIFFCOMPUTE] + All.CPU_Sum[CPU_IMPROVDIFFWAIT] + All.CPU_Sum[CPU_IMPROVDIFFCOMM] + All.CPU_Sum[CPU_IMPROVDIFFMISC]), (All.CPU_Sum[CPU_IMPROVDIFFCOMPUTE] + All.CPU_Sum[CPU_IMPROVDIFFWAIT] + All.CPU_Sum[CPU_IMPROVDIFFCOMM] + All.CPU_Sum[CPU_IMPROVDIFFMISC]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_IMPROVDIFFCOMPUTE], (All.CPU_Sum[CPU_IMPROVDIFFCOMPUTE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_IMPROVDIFFWAIT], (All.CPU_Sum[CPU_IMPROVDIFFWAIT]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_IMPROVDIFFCOMM], (All.CPU_Sum[CPU_IMPROVDIFFCOMM]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_IMPROVDIFFMISC], (All.CPU_Sum[CPU_IMPROVDIFFMISC]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
    All.CPU_Sum[CPU_DENSCOMPUTE] + All.CPU_Sum[CPU_GRADCOMPUTE] + All.CPU_Sum[CPU_DENSCOMM] + All.CPU_Sum[CPU_DENSWAIT] + All.CPU_Sum[CPU_DENSMISC]
              + All.CPU_Sum[CPU_HYDCOMPUTE] + All.CPU_Sum[CPU_HYDCOMM] + All.CPU_Sum[CPU_HYDMISC]
              + All.CPU_Sum[CPU_HYDWAIT] + All.CPU_Sum[CPU_TREEHMAXUPDATE],
    (All.CPU_Sum[CPU_DENSCOMPUTE] + All.CPU_Sum[CPU_GRADCOMPUTE] + All.CPU_Sum[CPU_DENSCOMM] + All.CPU_Sum[CPU_DENSWAIT] + All.CPU_Sum[CPU_DENSMISC]
              + All.CPU_Sum[CPU_HYDCOMPUTE] + All.CPU_Sum[CPU_HYDCOMM] + All.CPU_Sum[CPU_HYDMISC]
              + All.CPU_Sum[CPU_HYDWAIT] + All.CPU_Sum[CPU_TREEHMAXUPDATE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DENSCOMPUTE] + All.CPU_Sum[CPU_GRADCOMPUTE], (All.CPU_Sum[CPU_DENSCOMPUTE] + All.CPU_Sum[CPU_GRADCOMPUTE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DENSCOMM], (All.CPU_Sum[CPU_DENSCOMM]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DENSWAIT], (All.CPU_Sum[CPU_DENSWAIT]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_HYDCOMPUTE], (All.CPU_Sum[CPU_HYDCOMPUTE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_HYDCOMM], (All.CPU_Sum[CPU_HYDCOMM]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_HYDWAIT], (All.CPU_Sum[CPU_HYDWAIT]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_TREEHMAXUPDATE], (All.CPU_Sum[CPU_TREEHMAXUPDATE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_HYDMISC] + All.CPU_Sum[CPU_DENSMISC], (All.CPU_Sum[CPU_HYDMISC] + All.CPU_Sum[CPU_DENSMISC]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_DOMAIN], (All.CPU_Sum[CPU_DOMAIN]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_PEANO], (All.CPU_Sum[CPU_PEANO]) / All.CPU_Sum[CPU_ALL] * 100,
#ifdef FOF
    All.CPU_Sum[CPU_FOF], (All.CPU_Sum[CPU_FOF]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
    All.CPU_Sum[CPU_DRIFT], (All.CPU_Sum[CPU_DRIFT]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_TIMELINE], (All.CPU_Sum[CPU_TIMELINE]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_SNAPSHOT], (All.CPU_Sum[CPU_SNAPSHOT]) / All.CPU_Sum[CPU_ALL] * 100,
#ifdef COOLING
    All.CPU_Sum[CPU_COOLINGSFR], (All.CPU_Sum[CPU_COOLINGSFR]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#ifdef COOLING
    All.CPU_Sum[CPU_COOLSFRIMBAL], (All.CPU_Sum[CPU_COOLSFRIMBAL]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#ifdef SINK_PARTICLES
    All.CPU_Sum[CPU_SINKS], (All.CPU_Sum[CPU_SINKS]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#ifdef GRAIN_FLUID
    All.CPU_Sum[CPU_DRAGFORCE], (All.CPU_Sum[CPU_DRAGFORCE]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
    All.CPU_Sum[CPU_SNIIHEATING], (All.CPU_Sum[CPU_SNIIHEATING]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#if defined(GALSF_FB_FIRE_RT_HIIHEATING)
    All.CPU_Sum[CPU_HIIHEATING], (All.CPU_Sum[CPU_HIIHEATING]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#if defined(GALSF_FB_FIRE_RT_LOCALRP)
    All.CPU_Sum[CPU_LOCALWIND], (All.CPU_Sum[CPU_LOCALWIND]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#if defined(RADTRANSFER)
    All.CPU_Sum[CPU_RTNONFLUXOPS], (All.CPU_Sum[CPU_RTNONFLUXOPS]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
    All.CPU_Sum[CPU_RUMI], (All.CPU_Sum[CPU_RUMI]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
#ifdef KETJU_REGULARIZATION
    All.CPU_Sum[CPU_KETJULIMIT] + All.CPU_Sum[CPU_KETJUFIND] + All.CPU_Sum[CPU_KETJUEXCH] + All.CPU_Sum[CPU_KETJUMSTAR] + All.CPU_Sum[CPU_KETJUSCATTER] + All.CPU_Sum[CPU_KETJUFINISH],
    (All.CPU_Sum[CPU_KETJULIMIT] + All.CPU_Sum[CPU_KETJUFIND] + All.CPU_Sum[CPU_KETJUEXCH] + All.CPU_Sum[CPU_KETJUMSTAR] + All.CPU_Sum[CPU_KETJUSCATTER] + All.CPU_Sum[CPU_KETJUFINISH]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_KETJULIMIT], (All.CPU_Sum[CPU_KETJULIMIT]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_KETJUFIND], (All.CPU_Sum[CPU_KETJUFIND]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_KETJUEXCH], (All.CPU_Sum[CPU_KETJUEXCH]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_KETJUMSTAR], (All.CPU_Sum[CPU_KETJUMSTAR]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_KETJUSCATTER], (All.CPU_Sum[CPU_KETJUSCATTER]) / All.CPU_Sum[CPU_ALL] * 100,
    All.CPU_Sum[CPU_KETJUFINISH], (All.CPU_Sum[CPU_KETJUFINISH]) / All.CPU_Sum[CPU_ALL] * 100,
#endif
    All.CPU_Sum[CPU_MISC], (All.CPU_Sum[CPU_MISC]) / All.CPU_Sum[CPU_ALL] * 100);

    fprintf(FdCPU, "\n");
    fflush(FdCPU);
    }
  } /* print-condition scope (counters) */
}


void put_symbol(double t0, double t1, char c)
{
    int i, j;
    i = (int) (t0 * CPU_STRING_LEN + 0.5);
    j = (int) (t1 * CPU_STRING_LEN);
    if(i < 0) {i = 0;}
    if(j < 0) {j = 0;}
    if(i >= CPU_STRING_LEN) {i = CPU_STRING_LEN;}
    if(j >= CPU_STRING_LEN) {j = CPU_STRING_LEN;}
    while(i <= j) {CPU_String[i++] = c;}
    CPU_String[CPU_STRING_LEN] = 0;
}




/*! This routine first calls a computation of various global
 * quantities of the particle distribution, and then writes some
 * statistics about the energies in the various particle components to
 * the file FdEnergy.
 */
void energy_statistics(void)
{
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
  { /* test: global E_th, E_kin, E_pot, E_B and cumulative MHD energy ledger [erg] to mhd_energy_ledger.txt */
    compute_global_quantities_of_system();
    double loc[2+MHD_ENERGY_LEDGER_N]={0}, glob[2+MHD_ENERGY_LEDGER_N]={0};
    for(int ii=0;ii<NumPart;ii++) {if(P[ii].Type==0 && P[ii].Mass>0 && CellP[ii].Density>0) {
        loc[0] += 0.5 * (CellP[ii].Bfield() * All.cf_a2inv).norm_sq() * P[ii].Mass / (CellP[ii].Density * All.cf_a3inv);
#ifdef DIVBCLEANING_DEDNER
        loc[1] += fabs(CellP[ii].divB);
#endif
    }}
    for(int kl=0;kl<MHD_ENERGY_LEDGER_N;kl++) {loc[2+kl] = MHDEnergyLedger[kl];}
    MPI_Reduce(loc, glob, 2+MHD_ENERGY_LEDGER_N, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
    double psi_loc[2]={0,PsiDampEnergyCumul}, psi_glob[2]={0,0};
    for(int ii=0;ii<NumPart;ii++) {if(P[ii].Type==0 && P[ii].Mass>0) {psi_loc[0] += 0.5*CellP[ii].PsiZ*CellP[ii].PsiZ/All.cf_atime;}}
    MPI_Reduce(psi_loc, psi_glob, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#endif
    if(ThisTask==0) {
        static FILE *fd_ledger = NULL; char fn[DEFAULT_PATH_BUFFERSIZE_TOUSE]; double ue = UNIT_ENERGY_IN_CGS;
        if(!fd_ledger) {snprintf(fn, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%smhd_energy_ledger.txt", All.OutputDir); fd_ledger = fopen(fn, "w");
            fprintf(fd_ledger, "# time E_th E_kin E_pot E_B [erg] sum|divB| | cumul [erg]: clip(limiter+floor) Powell DednerFace DednerPhiCorr closure halfB2dV_booked BdVB_booked EB_volume_change EB_kick_change\n");}
        fprintf(fd_ledger, "%.8g %.8e %.8e %.8e %.8e %.4e", All.Time, SysState.EnergyIntComp[0]*ue, SysState.EnergyKinComp[0]*ue, SysState.EnergyPot*ue, glob[0]*ue, glob[1]);
        for(int kl=0;kl<MHD_ENERGY_LEDGER_N;kl++) {fprintf(fd_ledger, " %+.8e", glob[2+kl]*ue);}
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
        fprintf(fd_ledger, " %+.8e %+.8e", psi_glob[0]*ue, psi_glob[1]*ue); /* E_psi, cumulative damping loss */
#endif
        fprintf(fd_ledger, "\n"); fflush(fd_ledger);
    }
  }
#endif
#ifdef OUTPUT_ADDITIONAL_RUNINFO
  compute_global_quantities_of_system();

  if(ThisTask == 0)
    {
      fprintf(FdEnergy,
	      "%.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g %.16g",
	      All.Time, SysState.EnergyInt, SysState.EnergyPot, SysState.EnergyKin, SysState.EnergyIntComp[0],
	      SysState.EnergyPotComp[0], SysState.EnergyKinComp[0], SysState.EnergyIntComp[1],
	      SysState.EnergyPotComp[1], SysState.EnergyKinComp[1], SysState.EnergyIntComp[2],
	      SysState.EnergyPotComp[2], SysState.EnergyKinComp[2], SysState.EnergyIntComp[3],
	      SysState.EnergyPotComp[3], SysState.EnergyKinComp[3], SysState.EnergyIntComp[4],
	      SysState.EnergyPotComp[4], SysState.EnergyKinComp[4], SysState.EnergyIntComp[5],
	      SysState.EnergyPotComp[5], SysState.EnergyKinComp[5], SysState.MassComp[0],
	      SysState.MassComp[1], SysState.MassComp[2], SysState.MassComp[3], SysState.MassComp[4],
	      SysState.MassComp[5]);

      fprintf(FdEnergy," \n");
      fflush(FdEnergy);
    }
#endif

#if defined(SGCHEM) && defined(GALSF_RESOLVEDISM_FB)
  /* Conservation budget: mass and energy tracking.
   * BUGFIX 2026-07-03: this used to ALSO require HighestActiveTimeBin==HighestOccupiedTimeBin,
   * but energy_statistics() is triggered by the TimeBetStatistics threshold, which is almost
   * always crossed on a small-timebin substep — the full-step condition then skipped the write
   * while the cadence marker advanced anyway, so ENERGYinfo.txt got ONE row per run (t=0 only).
   * The cadence itself already bounds the cost; write whenever we're called. */
  {
    compute_global_quantities_of_system(); /* ensure SysState is populated for conservation budget */
    double cool_glob = 0;
    MPI_Reduce(&CumulCoolingEnergyLoss, &cool_glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double floor_glob = 0;
    MPI_Reduce(&CumulKickFloorEnergy, &floor_glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#ifdef MAGNETIC
    double mhdnum_glob = 0;
    MPI_Reduce(&CumulMHDNumEnergy, &mhdnum_glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#endif
    double pi_glob = 0, sf_glob = 0;
    MPI_Reduce(&CumulPIHeatErg, &pi_glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&CumulSFEnergyRemoved, &sf_glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#ifdef COSMIC_RAY_FLUID
    double cr_loc[3] = {resolvedism_cr_energy_local(), CumulCRLossEnergy * UNIT_ENERGY_IN_CGS, 0}, cr_glob[3] = {0, 0, 0};
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && defined(GALSF_RESOLVEDISM)
    cr_loc[2] = CumulCRShockEnergy * UNIT_ENERGY_IN_CGS;
#endif
    MPI_Reduce(cr_loc, cr_glob, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double crclip_glob = 0;
    MPI_Reduce(&CumulCRClipEnergy, &crclip_glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#endif
#ifdef MAGNETIC
    double emag_loc = 0, emag_glob = 0;
    for(int ii = 0; ii < NumPart; ii++) {if(P[ii].Type == 0 && P[ii].Mass > 0) {emag_loc += 0.5 * (CellP[ii].Bfield() * All.cf_a2inv).norm_sq() * P[ii].Mass / (CellP[ii].Density * All.cf_a3inv);}}
    MPI_Reduce(&emag_loc, &emag_glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
#endif

    /* min/max metallicity for gas (Type 0) and stars (Type 4) */
    double Zmin_gas_loc = 1e30, Zmax_gas_loc = -1e30, Zmin_star_loc = 1e30, Zmax_star_loc = -1e30;
    {int ii; for(ii = 0; ii < NumPart; ii++) {
        if(P[ii].Mass <= 0) continue;
        double Z = P[ii].Metallicity[0];  /* total Z (slot 0 in both layouts) */
        if(P[ii].Type == 0) { if(Z < Zmin_gas_loc) Zmin_gas_loc = Z; if(Z > Zmax_gas_loc) Zmax_gas_loc = Z; }
        if(P[ii].Type == 4) { if(Z < Zmin_star_loc) Zmin_star_loc = Z; if(Z > Zmax_star_loc) Zmax_star_loc = Z; }
    }}
    double Zmin_gas, Zmax_gas, Zmin_star, Zmax_star;
    MPI_Reduce(&Zmin_gas_loc, &Zmin_gas, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&Zmax_gas_loc, &Zmax_gas, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&Zmin_star_loc, &Zmin_star, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&Zmax_star_loc, &Zmax_star, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if(ThisTask == 0) {
      double M_gas = SysState.MassComp[0], M_star = SysState.MassComp[4];
      double M_total = M_gas + M_star + SysState.MassComp[1] + SysState.MassComp[2] + SysState.MassComp[3] + SysState.MassComp[5];
      double E_therm = SysState.EnergyInt;
      double E_kin = SysState.EnergyKin;
      double E_pot = SysState.EnergyPot;
      double E_total = E_therm + E_kin + E_pot;
      double cool_erg = cool_glob * UNIT_ENERGY_IN_CGS;
      double fb_erg = CumulFeedbackEnergy + pi_glob, fbc_erg = CumulFeedbackCoupled + pi_glob;
      printf("BUDGET t=%.16g  M_gas=%.16g M_star=%.16g M_tot=%.16g  E_therm=%.16g E_kin=%.16g E_pot=%.16g E_tot=%.16g  E_cool_cum=%.16e[erg]  E_fb_cum=%.16e[erg]  M_fb_ret=%.16g[Msun]\n",
        All.Time, M_gas, M_star, M_total, E_therm, E_kin, E_pot, E_total, cool_erg, fb_erg, CumulFeedbackMass);
      fprintf(FdENERGYinfo, "%12.6f  %14.6e %14.6e %14.6e  %14.6e %14.6e %14.6e %14.6e  %14.6e  %14.6e  %14.6e  %14.6e  %14.6e  %14.6e",
        All.Time, M_gas*UNIT_MASS_IN_SOLAR, M_star*UNIT_MASS_IN_SOLAR, M_total*UNIT_MASS_IN_SOLAR,
        E_therm*UNIT_ENERGY_IN_CGS, E_kin*UNIT_ENERGY_IN_CGS, E_pot*UNIT_ENERGY_IN_CGS, E_total*UNIT_ENERGY_IN_CGS,
        cool_erg, fb_erg, CumulFeedbackMass, fbc_erg, pi_glob, sf_glob);
#ifdef COSMIC_RAY_FLUID
      fprintf(FdENERGYinfo, "  %.16e  %.16e  %.16e", cr_glob[0], CumulCRInjectedErg, cr_glob[1]);
#endif
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && defined(GALSF_RESOLVEDISM)
      fprintf(FdENERGYinfo, "  %.16e", cr_glob[2]);
#endif
#ifdef MAGNETIC
      fprintf(FdENERGYinfo, "  %14.6e", emag_glob * UNIT_ENERGY_IN_CGS);
#endif
      fprintf(FdENERGYinfo, "  %14.6e", floor_glob * UNIT_ENERGY_IN_CGS);
#ifdef MAGNETIC
      fprintf(FdENERGYinfo, "  %14.6e", mhdnum_glob * UNIT_ENERGY_IN_CGS);
#endif
#ifdef COSMIC_RAY_FLUID
      fprintf(FdENERGYinfo, "  %14.6e", crclip_glob * UNIT_ENERGY_IN_CGS);
#endif
      fprintf(FdENERGYinfo, "\n");
      fflush(FdENERGYinfo);
      printf("BUDGET_Z t=%.16g  Z_gas=[%.16e,%.16e]", All.Time, Zmin_gas, Zmax_gas);
      if(M_star > 0) printf("  Z_star=[%.16e,%.16e]", Zmin_star, Zmax_star);
      else printf("  Z_star=n/a");
      printf("\n");
    }
  }
#endif
}



void output_extra_log_messages(void)
{
#if defined(TURB_DRIVING) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    log_turb_temp();
#endif

#if defined(GR_TABULATED_COSMOLOGY) && defined(OUTPUT_ADDITIONAL_RUNINFO)
    if((ThisTask == 0) && (All.ComovingIntegrationOn == 1)
    {
        double hubble_a;

        hubble_a = hubble_function(All.Time);
        fprintf(FdDE, "%lld %.16g %e ", (long long) All.NumCurrentTiStep, All.Time, hubble_a);
#ifndef GR_TABULATED_COSMOLOGY_W
        fprintf(FdDE, "%e ", All.DarkEnergyConstantW);
#else
        fprintf(FdDE, "%e %e ", get_wa(All.Time), DarkEnergy_a(All.Time));
#endif
#ifdef GR_TABULATED_COSMOLOGY_G
        fprintf(FdDE, "%e %e", dHfak(All.Time), dGfak(All.Time));
#endif
        fprintf(FdDE, "\n");
        fflush(FdDE);
    }
#endif
}
