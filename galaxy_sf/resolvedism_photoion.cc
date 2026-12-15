/* Copyright (c) 2026 Ulrich Steinwandel
 * Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "resolvedism_star_age.h"
#include "../mesh/kernel.h"
#include "../gravity/healpix_utils.h"

/* Resolved-ISM photo-ionization for individually sampled single stars.
 * Each star particle represents ONE star drawn from the Kroupa IMF.
 * If the single star is massive enough (>=8 Msun) and still alive, it
 * ionizes surrounding gas using direction-dependent Stromgren radii via
 * HEALPix angular decomposition (NSIDE=1, 12 pixels). Each pixel gets
 * 1/12 of the ionizing photon budget.
 *
 * ALGORITHM (v2, 2026-07-28): per-pixel CUMULATIVE recombination integral.
 * For each pixel the discrete Stromgren condition
 *     Sum_{cells, sorted by radius} n_e n_H alpha_B V_cell = Q / NPIX
 * is solved by accumulating each candidate cell's recombination cost
 * (alpha_B X^2 rho M / m_p^2, i.e. its actual density — no mean-density
 * bias) into a radial histogram of PI_NBIN bins per pixel. The histograms
 * are summed across MPI ranks (remote parts sent back sparse after the
 * sweep, pi_return_partials), which makes the result INDEPENDENT of the local/remote
 * evaluation order: the v1 walk spent the running photon budget on local
 * cells first and shipped only the remainder to remote ranks, so whenever
 * a domain boundary cut the HII region the budget was spent on far local
 * cells before near remote cells — the front overshot on one side,
 * undershot on the other, and "breathed" as the domain decomposition
 * shifted. The histogram is order-free by construction. The driver then
 * finds, per pixel, the radius where the cumulative cost crosses the pixel
 * budget (interpolated inside the crossing bin), and a second tree sweep
 * marks every cell inside that per-pixel front radius as ionized.
 *
 * v3 (2026-07-29): DETERMINISTIC PARTIAL-CELL CHARGING AT THE CROSSING BIN.
 * v2 placed the *reported* front fractionally (partial charge inside the
 * crossing bin) but FLAGGED cells binarily at r <= front. During D-type
 * expansion the crossing bin is dominated by ONE dense swept-shell cell:
 * whether it was heated depended on its random sub-bin position, and since
 * its bill c is large compared to the leftover budget (frac = leftover/c
 * << 1) the interpolated front pinned just inside the shell cell's radius
 * — the shell cell was (almost) never heated, the front sat at the shell's
 * INNER edge, and the interior ran ~16% under-pressured relative to
 * ionization balance at the actual front radius (-19% vs Spitzer at n=10).
 * v3 reconciles heating with the fractional front by a deterministic
 * MAJORITY rule at the crossing bin: let frac = (budget remaining at the
 * crossing bin's inner edge) / (the bin's total recombination bill). If
 * frac >= 0.5 the whole crossing bin is charged and flagged (marking front
 * = bin OUTER edge); if frac < 0.5 it stays neutral (marking front = bin
 * INNER edge). Heating stays all-or-nothing per cell (chemistry sanity);
 * the heated mass now matches the fractional front to within half of one
 * crossing-cell bill, and the rounding sign alternates as the interior
 * expands and frees budget (frac sweeps through 0.5), so the front is
 * unbiased on average instead of systematically pinned inward. The
 * fractional front is kept separately (PIFrontRadius) for diagnostics and
 * refinement; the quantized marking front lives in PIFrontMark.
 * NOTE on a residual credit: the per-step rounding residual ((1-frac) or
 * -frac of one bin bill) could in principle be banked per star+pixel and
 * credited to the next STEP's budget for strict time-averaged
 * unbiasedness; that needs persistent per-pixel state on the star particle
 * (migration + restart plumbing) and is deferred — the stateless majority
 * rule already bounds the error to half a cell bill with alternating sign.
 *
 * NOTE on the shell recombination bill (second D-type candidate, examined
 * 2026-07-29): the bill uses n_e n_p = (X rho/m_p)^2 at the cell's CURRENT
 * density, including freshly-flagged swept-shell cells at their compressed
 * density. This is CORRECT: an ionized cell recombines at alpha_B n^2 of
 * its actual density, so under-billing it (e.g. at an anticipated
 * post-expansion "ionized equilibrium" density) would over-ionize and
 * break photon conservation against the chemistry the flag actually
 * drives. The transient over-bill of a just-ionized compressed cell
 * relaxes on its re-expansion (sound-crossing) time — that is real
 * photo-evaporation of the shell's inner surface, not a bug. The v2
 * self-limiting came from the binary-flagging pin above, not from the
 * bill's density.
 *
 * v4 (2026-07-29): DETERMINISTIC MULTI-SOURCE SERIALIZATION (overlap-suite
 * fix). v3 finalized ALL stars converging in the same driver iteration
 * TOGETHER: the Ionized==2 zero-cost skip in the histogram sweep only
 * shields cells claimed by stars finalized in EARLIER iterations, so two
 * identical overlapping sources (which always converge in the same
 * iteration) each billed the shared overlap cells at full cost and carved
 * two INDEPENDENT Stromgren spheres. The union ionized mass was the
 * geometric union of two spheres — 1.37x single at d=0.5 R_S (the measured
 * hii_overlap deficit, 1.35 at 50 kyr) instead of the photon-conserving
 * 2.0x demanded by the equilibrium theorem. v4 gates finalization on a
 * deterministic global order: each iteration, the (ID,pos,SearchRadius) of
 * every still-unfinalized ionizing star is allgathered, and a star may
 * finalize only if NO unfinalized star with a smaller identity (ID, child
 * number, generation) has an overlapping search sphere (or kept fronts beyond it). The smallest star of each overlap cluster
 * finalizes and marks its cells; gated stars are not swept meanwhile and see
 * the claimed cells at zero cost, and the EXISTING budget-aware expansion
 * (>1% unspent budget in any pixel grows the sphere toward the
 * MaxPISearchRadius cap) pushes their unspent budget beyond the
 * neighbor's far edge. Deterministic (ID order + MPI-summed histograms,
 * independent of rank layout). The smallest unfinished star never waits, and
 * its growth ends at the latest at the cap and its refinement at the cells
 * nearest to it, so the loop ends. A star that waited finds its fronts again. Passes are not limited: N stars that all overlap take N times
 * the searches of one, each pass with its collectives. Single-star
 * behavior is unchanged (the gate never triggers without an overlapping
 * unfinalized neighbor).
 *
 * Ionization state machine (following gizmo2017 photoionize.c):
 *   Ionized=0 : not ionized
 *   Ionized=1 : confirmed ionized (persists from previous step)
 *   Ionized=2 : newly ionized THIS step (set by the marking sweep)
 * Global reset each step: 1->0, then evaluate marks 2, then 2->1.
 * This ensures dead/inactive stars' HII regions recombine naturally.
 *
 * Convergence tolerance (relative, 2026-07-06 semantics preserved): a pixel
 * whose total cost inside the search sphere leaves <1% of its budget
 * unspent counts as converged; only pixels with >1% unspent budget drive
 * search-radius expansion (up to MaxPISearchRadius, or the size of the domain without it).
 *
 * Uses the code_block_xchange framework for MPI-parallel tree walks. */

#ifdef GALSF_RESOLVEDISM_PHOTOION

#define HEALPIX_NSIDE 1
#define HEALPIX_NPIX  12
/* radial bins of the per-pixel cumulative recombination-cost histogram;
 * bin width = SearchRadius/PI_NBIN. Each direction keeps the front of the
 * smallest sphere that closed it, and spheres are refined until the farthest
 * front lies beyond half of its sphere and every other closed one beyond a
 * quarter: bins of at most 3% (farthest) and 6% of the front radius, plus
 * in-bin linear interpolation. A front in the innermost cell needs no bins. */
#define PI_NBIN 64
#define PI_NHIST (HEALPIX_NPIX * (PI_NBIN + 1)) /* the bins of all pixels, then the innermost cell of every pixel */
#define PI_MAX_SEARCHES 300 /* of one star, guard only: each growth is at least x1.25 and ends at the cap, 50 of them give x7e4; each refinement takes the sphere of a direction to 0.65 or less */

/* case B recombination coefficient at T=10^4 K [cm^3/s] */
#define PI_ALPHA_B 2.6e-13

#ifdef GALSF_RESOLVEDISM_PHOTOION_RECOMB_AT_CELL_TEMPERATURE
#include "../cooling/sgchem/sgchem_consts.h"
#include "../cooling/sgchem/chem_commons.h"
/* chemistry's H+ case-B rate chtab(13) at T, rate_eq_simple.F table lookup */
static double pi_chem_case_b_rate(double T)
{
    const double *ch = &COOLR.chtab[0][0], *dch = &COOLR.dtchtab[0][0];
    int it = NMD; double dT = 0;
    if(T < COOLR.tmax) {it = (int)(log10(T) / COOLR.dtlog) + 1; if(it < 1) {it = 1;} if(it > NMD) {it = NMD;} dT = T - COOLR.temptab[it-1];}
    return ch[(it-1)*NCHTAB + 12] + dT * dch[(it-1)*NCHTAB + 12];
}
/* PI_ALPHA_B scaled by the chemistry's case-B T-dependence, T floored at 1e4 K */
static double pi_alpha_b_cell(double T)
{
    if(!(T > 1.0e4)) return PI_ALPHA_B;
    return PI_ALPHA_B * pi_chem_case_b_rate(T) / pi_chem_case_b_rate(1.0e4);
}
#endif

#ifdef GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS
#if !defined(SGCHEM) || (CHEMISTRYNETWORK != 17)
#error "GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS is for CHEMISTRYNETWORK=17, where a flagged cell's helium is made He+"
#endif
#ifndef GALSF_RESOLVEDISM_PHOTOION_RECOMB_AT_CELL_TEMPERATURE /* included above otherwise */
#include "../cooling/sgchem/sgchem_consts.h"
#endif
#endif
/* recombinations per second billed for an ionised cell of density rho and mass M [cgs]: alpha_B n_e n_H V, n_H = X rho / m_p,
 * n_e = n_H (with ..._BILL_HE_ELECTRONS: + the He+ electrons network 17 sets, n_e = n_H (1 + ABHE), STL-409) */
double resolvedism_photoion_recomb_bill(double alpha_B, double rho_cgs, double M_cgs)
{
    double bill = alpha_B * HYDROGEN_MASSFRAC * HYDROGEN_MASSFRAC * rho_cgs * M_cgs / (PROTONMASS_CGS * PROTONMASS_CGS);
#ifdef GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS
    bill *= 1.0 + ABHE;
#endif
    return bill;
}

/* Stromgren radius: Rs = (3 S_ly / (4 pi alpha_B n_H^2))^(1/3) */
static double compute_stromgren_radius_cgs(double S_ly, double nH_cgs)
{
    if(nH_cgs <= 0 || S_ly <= 0) return 0;
    return pow(3.0 * S_ly / (4.0 * M_PI * PI_ALPHA_B * nH_cgs * nH_cgs), 1.0/3.0);
}

/* Per-star driver state, allocated in resolvedism_photoionize().
 * PISearchRadius : current search-sphere radius [code units], per star.
 *                  (The mean-density Stromgren estimate is now ONLY the
 *                  initial guess for this sphere; the front itself comes
 *                  from the cumulative integral.)
 * PIFrontRadius  : finalized per-pixel ionization-front radius [code units],
 *                  FRACTIONAL (partial-charge interpolation inside the
 *                  crossing bin) — diagnostics + refinement.
 * PIFrontMark    : finalized per-pixel MARKING radius [code units] — v6:
 *                  fractional front rounded UP through the crossing bin's
 *                  innermost cell (gizmo2017 straddling-cell convention);
 *                  consumed by the marking sweep.
 * PISlot         : star index -> compact histogram slot (-1 = not ionizing).
 * PIDoWalk       : per-star participation flag for the current tree sweep.
 * PIBinCost      : per-slot per-pixel radial recombination-cost histogram
 *                  [nslots * PI_NHIST, the last HEALPIX_NPIX hold the innermost cells], MPI-summed via
 *                  pi_return_partials (order-independent).
 * PIBinRmin      : per-slot per-pixel per-bin minimum cell radius [code units]
 *                  (0 = empty bin), min-combined via pi_return_partials; locates the
 *                  straddling cell of the crossing bin. */
static double *PISearchRadius = NULL;
static double *PIFrontRadius = NULL;
static double *PIFrontMark = NULL;
static int    *PISlot = NULL;
static char   *PIDoWalk = NULL;
static double *PIBinCost = NULL;
static double *PIBinRmin = NULL;
static int     PIWalkMode = 0; /* 0 = accumulate cost histogram, 1 = mark ionized cells */

/* Compute S_ly for a single star (used in particle2in and pre-processing) */
static double compute_single_star_S_ly(int i)
{
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
    /* StarBench fixed-Q test: honor the pinned rate. recompute_resolvedism_fuv_
     * luminosities pins P.Lyman_photons_per_sec/Ion_luminosity every step, but this
     * function recomputed from the table -> Q~0 for young stars -> the 2026-07-09
     * fixed-Q PI matrix ionized NOTHING in pisub/treeray. Early-out fixes the walk
     * and defuses the Lyman clobber in the pre-pass below. */
    if(All.TestFixedQion > 0) {return All.TestFixedQion;}
#endif
    double S_ly = 0, Mstar = 0;
    double star_age_yr = resolvedism_star_age_yr(i);
    if(star_age_yr <= 0) return 0;

#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
    Mstar = P[i].Mstar;
#endif
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
    if(!P[i].sampled) return 0;
    Mstar = P[i].MstarSampleIMF[0]; /* single star */
#endif
    if(Mstar < 5.0 || Mstar <= 0) return 0; /* early B-type and above have significant ionizing flux */
    if(star_age_yr >= get_lifetime(Mstar, P[i].BirthMetallicity)) return 0; /* star already dead */

    /* PI feedback delay: stars younger than min(t_KH, t_ff) do not ionize */
#if defined(GALSF_RESOLVEDISM_SAMPLE_IMF) || defined(GALSF_RESOLVEDISM_STOCHASTIC_IMF)
    if(P[i].FormationDensity > 0) {
        double t_KH = 1.5e7 * pow(Mstar, -2.1); /* Kelvin-Helmholtz time [yr] */
        double rho_form_cgs = P[i].FormationDensity * UNIT_DENSITY_IN_CGS; /* already physical at formation */
        double t_ff_yr = sqrt(3.0 * M_PI / (32.0 * GRAVITY_G_CGS * rho_form_cgs)) / SECONDS_PER_YEAR;
        double delay = fmin(t_KH, t_ff_yr);
        if(delay > 1.0e6) delay = 1.0e6; /* cap at 1 Myr */
        if(star_age_yr < delay) return 0;
    }
#endif

#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
    {
        double logM = log10(Mstar);
        double logZ = log10(DMAX(P[i].BirthMetallicity, 1e-10));
        double table_age = star_age_yr - stellar_t_PMS(logM, logZ);
        if(table_age <= 0) return 0; /* PMS: no photoionization */
        double log_age = log10(DMAX(table_age, 100.0));
        S_ly = pow(10., stellar_log_Q_ion(logM, logZ, log_age));
    }
#else
    S_ly = pow(10., get_logS_ly(Mstar));
#endif
    return S_ly;
}


/* =========================================================================== */
/*  HEALPix photo-ionization via code_block_xchange framework                 */
/* =========================================================================== */

#define CORE_FUNCTION_NAME resolvedismPI_evaluate
#define INPUTFUNCTION_NAME particle2in_resolvedismPI
#define OUTPUTFUNCTION_NAME out2particle_resolvedismPI
#define CONDITIONFUNCTION_FOR_EVALUATION if(resolvedismPI_active_check(i))
#include "../system/code_block_xchange_initialize.h"

struct INPUT_STRUCT_NAME
{
    MyDouble Pos[3], SearchRadius, S_ly;
    MyDouble Front[HEALPIX_NPIX]; /* finalized per-pixel MARKING radii (v3: majority-quantized to crossing-bin edges) [code units] — used by the marking sweep (PIWalkMode=1) */
    int SrcTask, SrcSlot; /* owner task and histogram slot, to return the remote partial histogram */
    int NodeList[NODELISTLENGTH];
}
*DATAIN_NAME, *DATAGET_NAME;

void particle2in_resolvedismPI(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration)
{
    int k; for(k=0;k<3;k++) {in->Pos[k]=P[i].Pos[k];}
    in->S_ly = compute_single_star_S_ly(i);
    /* SearchRadius is fully driver-managed (initialized + expanded/refined in
     * resolvedism_photoionize); no state is consumed inside the walk, so the
     * export packing order relative to the local evaluation does not matter. */
    in->SearchRadius = (PISearchRadius != NULL) ? PISearchRadius[i] : 0;
    in->SrcTask = ThisTask; in->SrcSlot = (PISlot != NULL) ? PISlot[i] : -1;
    for(k = 0; k < HEALPIX_NPIX; k++)
        in->Front[k] = (PIFrontMark != NULL) ? PIFrontMark[i * HEALPIX_NPIX + k] : 0; /* v3: marking sweep uses the majority-quantized front, not the fractional one */
}

/* histograms stay out of the exchange record (12 kB each): remote parts go back sparse via pi_return_partials */
struct OUTPUT_STRUCT_NAME
{
    double NMarked; /* cells newly marked ionized (marking sweep diagnostic) */
}
*DATARESULT_NAME, *DATAOUT_NAME;

void out2particle_resolvedismPI(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration) {}

/* the innermost cell of a pixel: its cost and radius (order-independent) */
static inline void pi_innermost(double *cost, double *rmin, double c, double r)
{
    if(r > 0 && (*rmin <= 0 || r < *rmin || (r == *rmin && c > *cost))) {*cost = c; *rmin = r;}
}

/* add one histogram bin to a slot: cost summed, minimum radius min-combined (order-independent) */
static inline void pi_add_bin(int slot, int k, double cost, double rmin)
{
    double *rm = &PIBinRmin[(size_t)slot * PI_NHIST + k], *bc = &PIBinCost[(size_t)slot * PI_NHIST + k];
    if(k >= PI_NHIST - HEALPIX_NPIX) {pi_innermost(bc, rm, cost, rmin); return;}
    *bc += cost;
    if(rmin > 0 && (*rm <= 0 || rmin < *rm)) {*rm = rmin;}
}

/* remote partial histograms of this sweep: one record per import, nonzero bins as (bin, cost, rmin) */
struct pi_partial {int task, slot, seq, nnz; size_t off;};
static std::vector<pi_partial> PIPartials;
static std::vector<double> PIPartialBins;

static void pi_store_partial(int task, int slot, int seq, const double *cost, const double *rmin)
{
    int k, nnz = 0;
    for(k = 0; k < PI_NHIST; k++) {if(cost[k] != 0 || rmin[k] > 0) {nnz++;}}
    if(nnz == 0) return;
#ifdef _OPENMP
#pragma omp critical(pi_partials)
#endif
    {
        pi_partial r = {task, slot, seq, nnz, PIPartialBins.size()};
        PIPartials.push_back(r);
        for(k = 0; k < PI_NHIST; k++) {if(cost[k] != 0 || rmin[k] > 0) {PIPartialBins.push_back(k); PIPartialBins.push_back(cost[k]); PIPartialBins.push_back(rmin[k]);}}
    }
}

/* send the partials to their owners and add them in the order the exchange returned results (task, then export order) */
static void pi_return_partials(void)
{
    int t, n = (int)PIPartials.size();
    std::vector<int> order(n); for(t = 0; t < n; t++) {order[t] = t;}
    std::sort(order.begin(), order.end(), [](int a, int b) {
        const pi_partial &x = PIPartials[a], &y = PIPartials[b];
        if(x.task != y.task) {return x.task < y.task;}
        if(x.slot != y.slot) {return x.slot < y.slot;}
        return x.seq < y.seq;}); /* one star's imports share one chunk, so seq is their export order */
    std::vector<int> scount(NTask, 0), rcount(NTask, 0), sdisp(NTask, 0), rdisp(NTask, 0);
    long long ssum = 0, rsum = 0;
    for(t = 0; t < n; t++) {scount[PIPartials[t].task] += 2 + 3 * PIPartials[t].nnz;}
    MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(t = 0; t < NTask; t++) {sdisp[t] = (int)ssum; rdisp[t] = (int)rsum; ssum += scount[t]; rsum += rcount[t];}
    if(ssum > INT_MAX || rsum > INT_MAX) {endrun(113313);}
    std::vector<double> sbuf(ssum > 0 ? ssum : 1), rbuf(rsum > 0 ? rsum : 1);
    size_t m = 0;
    for(t = 0; t < n; t++) {
        const pi_partial &r = PIPartials[order[t]];
        sbuf[m++] = r.slot; sbuf[m++] = r.nnz;
        memcpy(&sbuf[m], &PIPartialBins[r.off], 3 * (size_t)r.nnz * sizeof(double)); m += 3 * (size_t)r.nnz;
    }
    std::vector<pi_partial>().swap(PIPartials); std::vector<double>().swap(PIPartialBins);
    MPI_Alltoallv(sbuf.data(), scount.data(), sdisp.data(), MPI_DOUBLE, rbuf.data(), rcount.data(), rdisp.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    for(m = 0; m < (size_t)rsum;) {
        int slot = (int)rbuf[m++], nnz = (int)rbuf[m++];
        for(t = 0; t < nnz; t++, m += 3) {pi_add_bin(slot, (int)rbuf[m], rbuf[m+1], rbuf[m+2]);}
    }
}

/* base eligibility: massive single star (the >=8 Msun activity gate) */
static int resolvedismPI_base_check(int i)
{
    if(!STELLA_OWNS_STAR(P[i])) {return 0;}
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
    if(!P[i].sampled) {return 0;}
    if(P[i].MstarSampleIMF[0] < 8.0) {return 0;} /* single star must be massive to ionize */
#endif
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
    if(P[i].Mstar < 8.0) {return 0;}
#endif
    return 1;
}

int resolvedismPI_active_check(int i);
int resolvedismPI_active_check(int i)
{
    if(!resolvedismPI_base_check(i)) {return 0;}
    if(PIDoWalk == NULL || !PIDoWalk[i]) {return 0;} /* driver selects participants per sweep */
    return 1;
}


/*!   -- this subroutine writes to shared memory in the marking sweep [setting CellP.Ionized=2]:
 *       the store is an idempotent constant, so the unprotected write is benign under openmp */
int resolvedismPI_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int startnode, numngb_inbox, listindex = 0, j, k, n;
    struct INPUT_STRUCT_NAME local;
    struct OUTPUT_STRUCT_NAME out;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));
    double BinCost[PI_NHIST], BinRmin[PI_NHIST]; /* this walk's histogram [photons/s], per-bin minimum radius [code units] */
    if(PIWalkMode == 0) {memset(BinCost, 0, sizeof(BinCost)); memset(BinRmin, 0, sizeof(BinRmin));}

    if(mode == 0) {particle2in_resolvedismPI(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];}
    if(local.S_ly <= 0) return 0;
    if(local.SearchRadius <= 0) return 0;

    double h2 = local.SearchRadius * local.SearchRadius;
    double inv_dr = (double)PI_NBIN / local.SearchRadius;

    if(mode == 0) {startnode = All.MaxPart;}
    else {startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode;}

    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
            numngb_inbox = ngb_treefind_variable_threads(local.Pos, local.SearchRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
            if(numngb_inbox < 0) {return -2;}
            for(n = 0; n < numngb_inbox; n++)
            {
                j = ngblist[n];
                if(P[j].Type != 0) continue;
                if(P[j].Mass <= 0) continue;

                double dp[3];
                for(k=0;k<3;k++) {dp[k] = local.Pos[k] - P[j].Pos[k];}
                NEAREST_XYZ(dp[0],dp[1],dp[2],1);
                double r2 = dp[0]*dp[0] + dp[1]*dp[1] + dp[2]*dp[2];
                if(r2 <= 0 || r2 >= h2) continue;

                /* Direction vector star -> cell, assign to HEALPix pixel */
                double vec[3] = {-dp[0], -dp[1], -dp[2]};
                long ipix;
                vec2pix_ring(HEALPIX_NSIDE, vec, &ipix);
                if(ipix < 0 || ipix >= HEALPIX_NPIX) ipix = 0;
                double r = sqrt(r2);

                if(PIWalkMode == 0)
                {
                    /* histogram sweep: accumulate the cell's recombination cost
                     * (alpha_B n_e n_H V, with n_e = n_H = X rho/m_p) at its radius.
                     * Deliberately billed at the cell's CURRENT density — including
                     * compressed swept-shell cells — because an ionized cell really
                     * recombines at alpha_B n^2 of its actual density; see the v3
                     * header note (under-billing would break photon conservation
                     * against the chemistry the Ionized flag drives). */
                    if(CellP[j].Ionized == 2) continue; /* already claimed this step by a previously-finalized star: no cost (multi-star skip semantics preserved) */
                    int b = (int)(r * inv_dr); if(b >= PI_NBIN) {b = PI_NBIN - 1;}
                    double rho_cgs = CellP[j].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS;
                    double M_cgs   = P[j].Mass * UNIT_MASS_IN_CGS;
#ifdef GALSF_RESOLVEDISM_PHOTOION_RECOMB_AT_CELL_TEMPERATURE
                    double recomb  = resolvedism_photoion_recomb_bill(pi_alpha_b_cell(CellP[j].Temp), rho_cgs, M_cgs);
#else
                    double recomb  = resolvedism_photoion_recomb_bill(PI_ALPHA_B, rho_cgs, M_cgs);
#endif
                    BinCost[ipix * PI_NBIN + b] += recomb;
                    if(BinRmin[ipix * PI_NBIN + b] <= 0 || r < BinRmin[ipix * PI_NBIN + b]) {BinRmin[ipix * PI_NBIN + b] = r;} /* v6: innermost cell of each bin */
                    pi_innermost(&BinCost[PI_NHIST - HEALPIX_NPIX + ipix], &BinRmin[PI_NHIST - HEALPIX_NPIX + ipix], recomb, r);
                }
                else
                {
                    /* marking sweep: this star's front is finalized — flag every
                     * cell inside its pixel's MARKING radius as newly ionized.
                     * v3: Front is quantized to the crossing bin's inner/outer
                     * edge by the majority rule, so the binary r-test below is
                     * exactly consistent with the (partial) budget charged:
                     * crossing-bin cells are all-in (frac>=0.5, whole bin
                     * charged) or all-out (frac<0.5, bin uncharged) — heating
                     * stays all-or-nothing per cell. */
                    if(r <= local.Front[ipix] && CellP[j].Ionized != 2) {
                        CellP[j].Ionized = 2;
                        out.NMarked += 1;
                    }
                }
            }
        }
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                startnode = DATAGET_NAME[target].NodeList[listindex];
                if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;}
            }
        }
    }

    if(PIWalkMode == 0) {
        if(mode == 0) {if(PIBinCost != NULL && PISlot != NULL && PISlot[target] >= 0) {for(k = 0; k < PI_NHIST; k++) {pi_add_bin(PISlot[target], k, BinCost[k], BinRmin[k]);}}}
        else if(local.SrcSlot >= 0) {pi_store_partial(local.SrcTask, local.SrcSlot, target, BinCost, BinRmin);}
    }
    if(mode == 0) {out2particle_resolvedismPI(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
}


/* marked cells 2->1, and the ionized-cell count */
static void resolvedismPI_settle_marks(void)
{
    int j, sum_ionized = 0;
    for(j = 0; j < N_gas; j++) {
        if(P[j].Type != 0) continue;
        if(CellP[j].Ionized == 2) {
            CellP[j].Ionized = 1;
        }
        if(CellP[j].Ionized == 1)
            sum_ionized++;
    }
    {
        int total_ionized = 0;
        MPI_Reduce(&sum_ionized, &total_ionized, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0)
            printf("RESOLVEDISM PI: %d ionized\n", total_ionized);
    }
}

void resolvedism_photoionize(void)
{
    int i, j, k;

    /* === Global reset (gizmo2017 pattern) ===
     * Clear all previously-ionized cells. The marking sweep will re-mark cells
     * inside active HII regions as Ionized=2. After the sweeps, we
     * transition 2->1. Cells not re-ionized (dead/inactive stars) revert
     * to Ionized=0 and recombine naturally via SGCHEM. */
    for(j = 0; j < N_gas; j++) {
        if(P[j].Type != 0) continue;
        if(CellP[j].Ionized == 1) CellP[j].Ionized = 0;
    }

    /* Pre-compute Lyman photon rates for ALL stars.
     * BUGFIX 2026-07-31: this and the walk loop below iterated over ACTIVE
     * particles only, while the global reset above unflags EVERY cell EVERY
     * call — so on each fine step where an ionizing star's timebin left it
     * inactive, its whole HII region was silently unflagged and SGCHEM
     * cooled/recombined the dense front cells (t_cool ~ 1 kyr at n=100 <
     * the star's timestep) before the next re-mark. The bubble was cold-
     * started over and over: no photo-evaporation refill, interior 7x
     * under-dense, delivered photon budget collapsing to 16% of Q, front
     * stalled at -40..-55%% vs StarBench (density-dependent exactly as
     * t_cool scales; few-%% at n=10). Smith+21 spec: the full algorithm runs
     * "every fine time-step for ALL sources" — this restores that. */
    for(i = 0; i < NumPart; i++)
    {
        if(!STELLA_OWNS_STAR(P[i])) continue;
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_PHOTOION)
        P[i].Lyman_photons_per_sec = compute_single_star_S_ly(i);
#endif
    }

    int nslots_tot = 0; /* ionizing sources on all tasks (the slot test below) */
    {
        int n_src = 0;
        for(i = 0; i < NumPart; i++) {if(STELLA_OWNS_STAR(P[i]) && resolvedismPI_base_check(i) && compute_single_star_S_ly(i) > 0) {n_src++;}}
        MPI_Allreduce(&n_src, &nslots_tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    }
    if(nslots_tot == 0) {resolvedismPI_settle_marks(); return;} /* no front to solve or mark anywhere */

    /* Allocate per-star driver state */
    PISearchRadius = (double *) mymalloc("PISearchRadius", NumPart * sizeof(double));
    PIFrontRadius = (double *) mymalloc("PIFrontRadius", (size_t)NumPart * HEALPIX_NPIX * sizeof(double));
    PIFrontMark = (double *) mymalloc("PIFrontMark", (size_t)NumPart * HEALPIX_NPIX * sizeof(double));
    PISlot = (int *) mymalloc("PISlot", NumPart * sizeof(int));
    PIDoWalk = (char *) mymalloc("PIDoWalk", NumPart * sizeof(char));
    char *pi_final = (char *) mymalloc("PIFinal", NumPart * sizeof(char));   /* 0=iterating, 1=finalized this iter (to mark), 2=marked */
    memset(PISearchRadius, 0, NumPart * sizeof(double));
    memset(PIFrontRadius, 0, (size_t)NumPart * HEALPIX_NPIX * sizeof(double));
    memset(PIFrontMark, 0, (size_t)NumPart * HEALPIX_NPIX * sizeof(double));
    memset(PISlot, 0xFF, NumPart * sizeof(int)); /* all -1 */
    memset(PIDoWalk, 0, NumPart * sizeof(char));
    memset(pi_final, 0, NumPart * sizeof(char));

    double max_r = All.MaxPISearchRadius / (UNIT_LENGTH_IN_KPC * All.cf_atime); /* physical kpc -> comoving code (cap semantics unchanged) */
#ifdef BOX_PERIODIC /* no cell is farther than this: half the box along a periodic axis (nearest image), the whole box along a reflecting or outflow axis; a larger sphere only widens the radial bins */
    {double lx = 0.5 * boxSize_X, ly = 0.5 * boxSize_Y, lz = 0.5 * boxSize_Z;
#if defined(BOX_REFLECT_X) || defined(BOX_OUTFLOW_X)
     lx = boxSize_X;
#endif
#if defined(BOX_REFLECT_Y) || defined(BOX_OUTFLOW_Y)
     ly = boxSize_Y;
#endif
#if defined(BOX_REFLECT_Z) || defined(BOX_OUTFLOW_Z)
     lz = boxSize_Z;
#endif
     double r_box = sqrt(lx * lx + ly * ly + lz * lz); if(!(max_r > 0) || max_r > r_box) {max_r = r_box;}}
#else
    if(!(max_r > 0)) {max_r = sqrt(3.0) * DomainLen;} /* no cap given: a sphere that holds all gas, and all other particles too: with dark matter around the gas an open direction searches far too wide, so give a cap there */
#endif

    /* Identify ALL ionizing stars (BUGFIX 2026-07-31: was active-only — see the
     * Lyman precompute loop above; the global reset requires every source to
     * re-mark every call or its region flickers off between its timebin steps).
     * The mean-density Stromgren estimate survives ONLY as this guess — it
     * biases nothing, because the front is solved from the per-cell integral. */
    int nslots = 0;
    for(i = 0; i < NumPart; i++) {
        if(!STELLA_OWNS_STAR(P[i])) continue;
        if(!resolvedismPI_base_check(i)) continue;
        double S_ly = compute_single_star_S_ly(i);
        if(S_ly <= 0) continue;
        PISlot[i] = nslots++;
        double h = P[i].KernelRadius;
        double nH_local = 1.0; /* fallback: 1 cm^-3 */
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        if(P[i].DensityAroundParticle > 0)
            nH_local = HYDROGEN_MASSFRAC * P[i].DensityAroundParticle * All.cf_a3inv * UNIT_DENSITY_IN_CGS / PROTONMASS_CGS;
#endif
        double h_stromgren = compute_stromgren_radius_cgs(S_ly, nH_local) / (UNIT_LENGTH_IN_CGS * All.cf_atime);
        if(h_stromgren > h) h = h_stromgren;
        if(h <= 0) h = All.ForceSoftening[P[i].Type];
        if(max_r > 0 && h > max_r) h = max_r;
        PISearchRadius[i] = h;
    }
    PIBinCost = (double *) mymalloc("PIBinCost", (size_t)(nslots > 0 ? nslots : 1) * PI_NHIST * sizeof(double));
    PIBinRmin = (double *) mymalloc("PIBinRmin", (size_t)(nslots > 0 ? nslots : 1) * PI_NHIST * sizeof(double));

    /* per slot and direction: radius of the sphere the kept front was read from (0: none yet), and whether the budget was used up in it */
    std::vector<double> pi_dsph((size_t)nslots * HEALPIX_NPIX, 0.0); std::vector<char> pi_closed((size_t)nslots * HEALPIX_NPIX, 0);
    /* gas a star may claim: its search sphere or, while a smaller one is refined, its farthest kept front */
    auto pi_reach = [](int i) {double r = PISearchRadius[i]; for(int k = 0; k < HEALPIX_NPIX; k++) {r = DMAX(r, PIFrontMark[i * HEALPIX_NPIX + k]);} return r;};

    /* the sweep template iterates the ACTIVE chain only: splice inactive
     * ionizing stars in for the driver (restored below), else their regions
     * are wiped by the global reset on every star-inactive fine step */
    size_t pi_saved_n_active = ActiveParticleList.size();
    for(i = 0; i < NumPart; i++) {
        if(PISlot[i] < 0) continue;
        if(TimeBinActive[P[i].TimeBin]) continue;
        ActiveParticleList.push_back(i);
    }

    /* Iterative driver. Per iteration:
     *   waiting rule: which unfinished stars are swept in this pass;
     *   sweep A (PIWalkMode=0): accumulate their per-pixel radial cost
     *     histograms over ALL candidate cells (all ranks, order-free sum);
     *   analysis: per pixel, find the radius where the cumulative cost crosses the
     *     pixel budget Q/NPIX (linear interpolation inside the crossing bin).
     *     - any pixel with >1% budget unspent inside the sphere -> expand the
     *       sphere (up to the cap) and sweep again;
     *     - no pixel left to expand for, but a crossed one has its front deep inside
     *       the sphere it was read from -> sweep a smaller sphere that holds the
     *       farthest such front; pixels with fronts outside it keep theirs (dense and
     *       open directions side by side, or an inflated mean-density initial guess);
     *     - otherwise finalize the star's per-pixel front radii;
     *   sweep B (PIWalkMode=1): mark cells inside newly-finalized fronts Ionized=2.
     * Stars finalized in earlier iterations shield their claimed cells from later
     * stars' histograms (Ionized==2 skip, at zero cost — same multi-star
     * bookkeeping as v1). */
    PRINT_STATUS(" ..photo-ionizing gas around single stars");
    int iter = 0, nstopped = 0, nstopped_tot = 0; std::vector<short> pi_searches(NumPart, 0);
    int incomplete_total = 0;
    do {
        /* --- v4 serialization gather: (identity, pos, R) of every still-unfinalized
         * ionizing star, for the deterministic finalize-order gate below --- */
        int npi_unfin_local = 0;
        for(i = 0; i < NumPart; i++)  /* ALL sources every call (2026-07-31 fix; bodies gate on PISlot/Type) */
            if(PISlot[i] >= 0 && pi_final[i] == 0 && PISearchRadius[i] > 0) {npi_unfin_local++;}
        int *pi_gcnt = (int *) mymalloc("PIGathCnt", NTask * sizeof(int));
        int *pi_gdsp = (int *) mymalloc("PIGathDsp", NTask * sizeof(int));
        int *pi_gcnt4 = (int *) mymalloc("PIGathCnt4", NTask * sizeof(int));
        int *pi_gdsp4 = (int *) mymalloc("PIGathDsp4", NTask * sizeof(int));
        MPI_Allgather(&npi_unfin_local, 1, MPI_INT, pi_gcnt, 1, MPI_INT, MPI_COMM_WORLD);
        int npi_unfin_glob = 0;
        for(j = 0; j < NTask; j++) {
            pi_gdsp[j] = npi_unfin_glob; pi_gcnt4[j] = 4 * pi_gcnt[j]; pi_gdsp4[j] = 4 * npi_unfin_glob;
            npi_unfin_glob += pi_gcnt[j];
        }
        unsigned long long *pi_gid = (unsigned long long *) mymalloc("PIGathID", (size_t)(npi_unfin_glob > 0 ? npi_unfin_glob : 1) * 3 * sizeof(unsigned long long));
        double *pi_gdat = (double *) mymalloc("PIGathDat", (size_t)(npi_unfin_glob > 0 ? npi_unfin_glob : 1) * 4 * sizeof(double));
        {
            unsigned long long *sid = (unsigned long long *) mymalloc("PIGathSID", (size_t)(npi_unfin_local > 0 ? npi_unfin_local : 1) * 3 * sizeof(unsigned long long));
            double *sdat = (double *) mymalloc("PIGathSDat", (size_t)(npi_unfin_local > 0 ? npi_unfin_local : 1) * 4 * sizeof(double));
            int ns = 0;
            for(i = 0; i < NumPart; i++)  /* ALL sources every call (2026-07-31 fix; bodies gate on PISlot/Type) */ {
                if(!(PISlot[i] >= 0 && pi_final[i] == 0 && PISearchRadius[i] > 0)) continue;
                sid[3*ns+0] = P[i].ID; sid[3*ns+1] = P[i].ID_child_number; sid[3*ns+2] = P[i].ID_generation; /* stars born from one cell share P.ID */
                sdat[4*ns+0] = P[i].Pos[0]; sdat[4*ns+1] = P[i].Pos[1]; sdat[4*ns+2] = P[i].Pos[2];
                sdat[4*ns+3] = pi_reach(i);
                ns++;
            }
            MPI_Datatype key_type; MPI_Type_contiguous(3, MPI_UNSIGNED_LONG_LONG, &key_type); MPI_Type_commit(&key_type);
            MPI_Allgatherv(sid, npi_unfin_local, key_type, pi_gid, pi_gcnt, pi_gdsp, key_type, MPI_COMM_WORLD);
            MPI_Type_free(&key_type);
            MPI_Allgatherv(sdat, 4 * npi_unfin_local, MPI_DOUBLE, pi_gdat, pi_gcnt4, pi_gdsp4, MPI_DOUBLE, MPI_COMM_WORLD);
            myfree(sdat); myfree(sid);
        }

        /* --- sweep A: cost histograms of the unfinished stars that need not wait --- */
        int nwalk_local = 0, incomplete_local = 0, newfinal_local = 0;
        for(i = 0; i < NumPart; i++)  /* ALL sources every call (2026-07-31 fix; bodies gate on PISlot/Type) */ {
            PIDoWalk[i] = 0;
            if(PISlot[i] < 0 || pi_final[i]) continue;
            /* v4 finalize-order gate: defer this star if any still-unfinalized
             * star with a SMALLER identity has an overlapping search sphere — that
             * star finalizes and claims its cells first; this one is swept once
             * its turn comes, with those cells at zero cost (Ionized == 2), and the
             * budget-aware expansion below redeploys the freed budget outward. */
            if(npi_unfin_glob > 1) {
                int m, gated = 0; const double reach_i = pi_reach(i);
                for(m = 0; m < npi_unfin_glob; m++) {
                    const unsigned long long *g = &pi_gid[3*m], me[3] = {(unsigned long long)P[i].ID, (unsigned long long)P[i].ID_child_number, (unsigned long long)P[i].ID_generation};
                    if(!(g[0] != me[0] ? g[0] < me[0] : (g[1] != me[1] ? g[1] < me[1] : g[2] < me[2]))) continue;
                    double gdx = pi_gdat[4*m+0] - P[i].Pos[0];
                    double gdy = pi_gdat[4*m+1] - P[i].Pos[1];
                    double gdz = pi_gdat[4*m+2] - P[i].Pos[2];
                    NEAREST_XYZ(gdx, gdy, gdz, 1);
                    double rsum = reach_i + pi_gdat[4*m+3];
                    if(gdx*gdx + gdy*gdy + gdz*gdz < rsum * rsum) {gated = 1; break;}
                }
                if(gated) { /* waits: no sweep; the other star may claim cells inside the kept fronts, so they are found again */
                    for(k = 0; k < HEALPIX_NPIX; k++) {
                        PIFrontRadius[i * HEALPIX_NPIX + k] = PIFrontMark[i * HEALPIX_NPIX + k] = 0;
                        pi_dsph[PISlot[i] * HEALPIX_NPIX + k] = 0; pi_closed[PISlot[i] * HEALPIX_NPIX + k] = 0;
                    }
                    pi_searches[i] = 0; incomplete_local++; continue;
                }
            }
            PIDoWalk[i] = 1; nwalk_local++;
            memset(&PIBinCost[(size_t)PISlot[i] * PI_NHIST], 0, PI_NHIST * sizeof(double));
            memset(&PIBinRmin[(size_t)PISlot[i] * PI_NHIST], 0, PI_NHIST * sizeof(double));
        }
        /* v4: release the serialization-gather arrays (LIFO) */
        myfree(pi_gdat); myfree(pi_gid);
        myfree(pi_gdsp4); myfree(pi_gcnt4); myfree(pi_gdsp); myfree(pi_gcnt);
        int nwalk_total = 0;
        MPI_Allreduce(&nwalk_local, &nwalk_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        PIWalkMode = 0;
        if(nwalk_total > 0)
        {
            #include "../system/code_block_xchange_perform_ops_malloc.h"
            #include "../system/code_block_xchange_perform_ops.h"
            #include "../system/code_block_xchange_perform_ops_demalloc.h"
            pi_return_partials();
        }

        /* --- analysis: solve the discrete Stromgren condition per pixel --- */
        for(i = 0; i < NumPart; i++)  /* ALL sources every call (2026-07-31 fix; bodies gate on PISlot/Type) */ {
            if(!PIDoWalk[i]) continue;
            double S_ly = compute_single_star_S_ly(i);
            if(S_ly <= 0) {pi_final[i] = 1; newfinal_local++; continue;}
            int allow_iter = (++pi_searches[i] < PI_MAX_SEARCHES);
            double S_pix = S_ly / HEALPIX_NPIX;
            double *bins = &PIBinCost[(size_t)PISlot[i] * PI_NHIST];
            double *rmins = &PIBinRmin[(size_t)PISlot[i] * PI_NHIST];
            double R = PISearchRadius[i], dr = R / PI_NBIN;
            double *front = &PIFrontRadius[i * HEALPIX_NPIX], *fmark = &PIFrontMark[i * HEALPIX_NPIX], *dsph = &pi_dsph[PISlot[i] * HEALPIX_NPIX];
            char *closed = &pi_closed[PISlot[i] * HEALPIX_NPIX];
            double cum_min = MAX_REAL_NUMBER, R_refine = 0;
            int n_open = 0, far = 0; /* pixels with >1% of their budget unspent, sphere below the cap; pixel with the farthest mark */
            auto holds = [&](int m) {return DMAX(1.3 * fmark[m], front[m] + dsph[m] / PI_NBIN);}; /* sphere with the marked cell and the whole crossing bin of pixel m, so it closes again */
            for(k = 0; k < HEALPIX_NPIX; k++) {
                double cum = 0, f = -1, fm = -1; int b;
                for(b = 0; b < PI_NBIN; b++) {
                    double c = bins[k * PI_NBIN + b];
                    if(c <= 0) continue;
                    if(cum + c >= S_pix) {
                        /* marking front rounds UP through the straddling cell (gizmo2017) */
                        double frac = (S_pix - cum) / c;
                        f = ((double)b + frac) * dr;
                        double rmin_b = rmins[k * PI_NBIN + b];
                        if(rmin_b > 0 && rmin_b >= f) {fm = rmin_b * (1.0 + 1.0e-9);}
                        else {fm = f;}
                        break;
                    }
                    cum += c;
                }
                const double r_in = rmins[PI_NHIST - HEALPIX_NPIX + k];
                if(r_in > 0 && bins[PI_NHIST - HEALPIX_NPIX + k] >= S_pix) { /* the innermost cell uses up the budget: the front is known, no finer sphere is needed */
                    front[k] = r_in; fmark[k] = dsph[k] = r_in * (1.0 + 1.0e-9); closed[k] = 1;
                } else if(f >= 0) { /* the smallest sphere has the finest bins: its front is kept */
                    if(!closed[k] || R < dsph[k]) {front[k] = f; fmark[k] = fm; dsph[k] = R; closed[k] = 1;}
                } else if(!closed[k] && R > dsph[k]) { /* budget not exhausted within the search sphere; marking front == fractional front */
                    dsph[k] = R; front[k] = fmark[k] = (cum > 0) ? R : 0; /* empty pixel: nothing marked; still drives expansion toward the cap */
                    closed[k] = (S_pix - cum <= 0.01 * S_pix); /* <1% budget left: converged (relative tolerance) — everything in the pixel is ionized */
                    if(!closed[k] && cum < cum_min) {cum_min = cum;}
                }
                if(!closed[k] && !(max_r > 0 && dsph[k] >= 0.999 * max_r)) {n_open++;}
                if(closed[k] && fmark[k] < 0.25 * dsph[k]) {R_refine = DMAX(R_refine, holds(k));}
                if(fmark[k] > fmark[far]) {far = k;}
            }
            if(closed[far] && fmark[far] < 0.5 * dsph[far]) {R_refine = DMAX(R_refine, holds(far));}
            if(n_open > 0 && allow_iter) {
                /* expand: volumetric extrapolation from the worst pixel, clipped [1.25, 2.5] */
                double grow = 2.0;
                if(cum_min > 0 && cum_min < MAX_REAL_NUMBER) {
                    grow = pow(S_pix / cum_min, 1.0/3.0);
                    if(grow < 1.25) grow = 1.25;
                    if(grow > 2.5) grow = 2.5;
                }
                R *= grow; if(max_r > 0 && R > max_r) R = max_r;
                PISearchRadius[i] = R; incomplete_local++; continue;
            }
            if(R_refine > 0 && allow_iter) {PISearchRadius[i] = R_refine; incomplete_local++; continue;} /* at most 0.65 of the sphere it replaces */
            /* this star's per-pixel fronts are final: fractional (diagnostics) and marking radii (consumed by sweep B) */
            if(n_open > 0) {nstopped++;}
            PISearchRadius[i] = pi_reach(i); /* the marking sweep reaches every kept front */
            pi_final[i] = 1; newfinal_local++;
        }

        /* --- sweep B: mark cells inside newly-finalized fronts --- */
        for(i = 0; i < NumPart; i++)  /* ALL sources every call (2026-07-31 fix; bodies gate on PISlot/Type) */ {
            PIDoWalk[i] = (PISlot[i] >= 0 && pi_final[i] == 1) ? 1 : 0;
        }
        int newfinal_total = 0;
        MPI_Allreduce(&newfinal_local, &newfinal_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        PIWalkMode = 1;
        if(newfinal_total > 0)
        {
            #include "../system/code_block_xchange_perform_ops_malloc.h"
            #include "../system/code_block_xchange_perform_ops.h"
            #include "../system/code_block_xchange_perform_ops_demalloc.h"
        }
        for(i = 0; i < NumPart; i++)  /* ALL sources every call (2026-07-31 fix; bodies gate on PISlot/Type) */ {
            if(pi_final[i] == 1) pi_final[i] = 2;
        }

        MPI_Allreduce(&incomplete_local, &incomplete_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        iter++;
    } while(incomplete_total > 0);
    MPI_Reduce(&nstopped, &nstopped_tot, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    static long long nstopped_sum = 0; nstopped_sum += nstopped_tot; /* since the last status step */
    if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) {
        if(ThisTask == 0 && nstopped_sum > 0) {printf("WARNING: RESOLVEDISM PI: stars stopped after %d searches with photons left: %lld since the last status step\n", PI_MAX_SEARCHES, nstopped_sum);}
        nstopped_sum = 0;
    }

    ActiveParticleList.resize(pi_saved_n_active); /* unsplice */

    if(iter > 1) {
        double local_max_r = 0, local_min_r = MAX_REAL_NUMBER;
        for(i = 0; i < NumPart; i++) {
            if(STELLA_OWNS_STAR(P[i]) && PISearchRadius != NULL && PISearchRadius[i] > 0) {
                if(PISearchRadius[i] > local_max_r) local_max_r = PISearchRadius[i];
                if(PISearchRadius[i] < local_min_r) local_min_r = PISearchRadius[i];
            }
        }
        if(local_min_r >= MAX_REAL_NUMBER) local_min_r = 0;
        double glob_max_r = 0, glob_min_r = 0;
        MPI_Reduce(&local_max_r, &glob_max_r, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_min_r, &glob_min_r, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        if(ThisTask == 0)
            printf("RESOLVEDISM PI: adjusted search radius in %d iterations (R_min=%.1f pc, R_max=%.1f pc, cap=%.1f pc)\n",
                iter, glob_min_r * All.cf_atime * UNIT_LENGTH_IN_KPC * 1e3, glob_max_r * All.cf_atime * UNIT_LENGTH_IN_KPC * 1e3, All.MaxPISearchRadius * 1e3);
    }

    /* HII region size summary: per-star min/max pixel front radius (asymmetry measure) */
    {
        int npi_local = 0;
        double local_rfront_min = MAX_REAL_NUMBER, local_rfront_max = 0;
        double local_asym_max = 0;
        for(i = 0; i < NumPart; i++)  /* ALL sources every call (2026-07-31 fix; bodies gate on PISlot/Type) */ {
            if(!STELLA_OWNS_STAR(P[i])) continue;
            if(PISearchRadius[i] <= 0) continue;
            npi_local++;
            double star_rmin = MAX_REAL_NUMBER, star_rmax = 0;
            int npix_active = 0;
            for(k = 0; k < HEALPIX_NPIX; k++) {
                double rf = PIFrontRadius[i * HEALPIX_NPIX + k];
                if(rf > 0) {
                    npix_active++;
                    if(rf > star_rmax) star_rmax = rf;
                    if(rf < star_rmin && rf > 0) star_rmin = rf;
                }
            }
            if(npix_active > 0) {
                if(star_rmin < local_rfront_min) local_rfront_min = star_rmin;
                if(star_rmax > local_rfront_max) local_rfront_max = star_rmax;
                double asym = (star_rmin > 0) ? star_rmax / star_rmin : 0;
                if(asym > local_asym_max) local_asym_max = asym;
            }
        }
        if(local_rfront_min >= MAX_REAL_NUMBER) local_rfront_min = 0;

        int npi_total = 0;
        double glob_rfront_min = 0, glob_rfront_max = 0, glob_asym_max = 0;
        MPI_Allreduce(&npi_local, &npi_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Reduce(&local_rfront_min, &glob_rfront_min, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_rfront_max, &glob_rfront_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_asym_max, &glob_asym_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if(ThisTask == 0 && npi_total > 0) {
            printf("RESOLVEDISM PI: %d ionizing stars at t=%g (%d iter)\n", npi_total, All.Time, iter);
            printf("RESOLVEDISM PI: HII front R_min=%.1f pc, R_max=%.1f pc, max asymmetry=%.1f:1\n",
                glob_rfront_min * All.cf_atime * UNIT_LENGTH_IN_KPC * 1e3, glob_rfront_max * All.cf_atime * UNIT_LENGTH_IN_KPC * 1e3, glob_asym_max);
        }
    }

    /* Post-evaluate ionization state transitions (gizmo2017 pattern):
     * The global reset already cleared 1->0 at the top.
     * Now transition 2->1. No wakeup: gizmo2017 photoionize.c:718 wakes SphP[j] with a stale j, never the ionized cell.
     * Cells not re-ionized remain at 0 and recombine via SGCHEM. */
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
    {   /* photon ledger: recombination cost of the cells marked this call vs total Q */
        double led[2] = {0, 0}, led_g[2] = {0, 0};
        for(i = 0; i < NumPart; i++) {if(PISlot[i] >= 0) {led[0] += compute_single_star_S_ly(i);}}
        for(j = 0; j < N_gas; j++) {
            if(P[j].Type != 0 || P[j].Mass <= 0 || CellP[j].Ionized != 2) continue;
            double rho_cgs = CellP[j].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS, M_cgs = P[j].Mass * UNIT_MASS_IN_CGS;
#ifdef GALSF_RESOLVEDISM_PHOTOION_RECOMB_AT_CELL_TEMPERATURE
            double alpha = pi_alpha_b_cell(CellP[j].Temp);
#else
            double alpha = PI_ALPHA_B;
#endif
            led[1] += resolvedism_photoion_recomb_bill(alpha, rho_cgs, M_cgs);
        }
        MPI_Allreduce(led, led_g, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(ThisTask == 0 && led_g[0] > 0) {printf("RESOLVEDISM PI LEDGER: t=%g Q=%g recomb=%g ratio=%.4f\n", All.Time, led_g[0], led_g[1], led_g[1] / led_g[0]);}
    }
#endif
    resolvedismPI_settle_marks();

    /* Free in LIFO order */
    myfree(PIBinRmin); PIBinRmin = NULL;
    myfree(PIBinCost); PIBinCost = NULL;
    myfree(pi_final);
    myfree(PIDoWalk); PIDoWalk = NULL;
    myfree(PISlot); PISlot = NULL;
    myfree(PIFrontMark); PIFrontMark = NULL;
    myfree(PIFrontRadius); PIFrontRadius = NULL;
    myfree(PISearchRadius); PISearchRadius = NULL;
}
#include "../system/code_block_xchange_finalize.h"


#endif /* GALSF_RESOLVEDISM_PHOTOION */
