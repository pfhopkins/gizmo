/* Mass/metal/energy ledger (OUTPUT_MASS_METAL_ENERGY_LEDGER): modules add to their rows during their own work, per thread,
   into exact sums (integer limbs: the result does not depend on the order of the additions, so not on threads, schedule or
   rank count). Rows are folded and reduced only when a snapshot is written, one MPI_Reduce, and written to ledger.txt. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <mpi.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <Kokkos_Core.hpp>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "loop_routes.h"
#include "../mesh/ghost_writeback.h"

#ifdef OUTPUT_MASS_METAL_ENERGY_LEDGER

#define LEDGER_NLIMB 72          /* 32-bit limbs from 2^LEDGER_EXP0 up: every finite double fits */
#define LEDGER_EXP0  (-1152)
#define LEDGER_ROW_NAME(id, name, unit, state) name,
#define LEDGER_ROW_STATE(id, name, unit, state) state,
static const char *ledger_row_names[LEDGER_NROWS] = {LEDGER_ROWS(LEDGER_ROW_NAME)};
static const int ledger_row_is_state[LEDGER_NROWS] = {LEDGER_ROWS(LEDGER_ROW_STATE)};

struct ledger_sum {int64_t limb[LEDGER_NLIMB]; int64_t n_add;};
static struct ledger_sum *ledger_thread = NULL;      /* [thread][row]: since the last fold */
static struct ledger_sum ledger_total[LEDGER_NROWS]; /* this rank, cumulative: carried in the restart files */
static int ledger_nthreads = 0;
#ifdef LEDGER_SLOTS
static struct ledger_sum *ledger_slot_thread = NULL;                     /* [thread][row][slot]: since the last fold */
static struct ledger_sum ledger_slot_total[LEDGER_SLOT_ROWS][NUM_METAL_SPECIES]; /* this rank, cumulative: carried in the restart files */
#endif

static void ledger_normalize(struct ledger_sum *s)  /* carries: limbs 0..N-2 in [0, 2^32), the sign in the top limb */
{
    for(int i = 0; i < LEDGER_NLIMB - 1; i++) {int64_t c = s->limb[i] >> 32; s->limb[i] -= c * ((int64_t) 1 << 32); s->limb[i+1] += c;}
    s->n_add = 0;
}

/* x as three signed 32-bit pieces d[0..2] added to limbs k, k+1, k+2 (pieces past the top limb dropped by the callers); 0 when
   nothing is added. |x| = M 2^(e-53) exactly, shifted by sh < 32 into a value below 2^85: its low 64 bits and the bits above */
KOKKOS_INLINE_FUNCTION int ledger_exact_pieces(double x, int *k, int64_t d[3])
{
    if(x == 0 || !isfinite(x)) {return 0;}
    int e; double m = frexp(fabs(x), &e);
    uint64_t M = (uint64_t) ldexp(m, 53);
    int pos = e - 53 - LEDGER_EXP0, sh = pos % 32; int64_t sg = (x < 0) ? -1 : 1;
    uint64_t lo = M << sh, hi = sh ? (M >> (64 - sh)) : 0;
    d[0] = sg * (int64_t) (lo & 0xffffffffu); d[1] = sg * (int64_t) (lo >> 32); d[2] = sg * (int64_t) hi;
    *k = pos / 32; return 1;
}
static void ledger_add_exact(struct ledger_sum *s, double x)
{
    int k; int64_t d[3];
    if(!ledger_exact_pieces(x, &k, d)) {return;}
    for(int j = 0; j < 3 && k + j < LEDGER_NLIMB; j++) {s->limb[k+j] += d[j];}
    if(++s->n_add >= ((int64_t) 1 << 30)) {ledger_normalize(s);} /* each limb gains < 2^32 per addition */
}
/* the same from a Kokkos kernel: atomic integer additions, so the sum does not depend on their order; no addition count, the
   caller bounds the additions per pass (ledger_exact_sums_kernel) and normalizes after it */
KOKKOS_INLINE_FUNCTION void ledger_add_exact_atomic(struct ledger_sum *s, double x)
{
    int k; int64_t d[3];
    if(!ledger_exact_pieces(x, &k, d)) {return;}
    for(int j = 0; j < 3 && k + j < LEDGER_NLIMB; j++) {if(d[j]) {Kokkos::atomic_add(&s->limb[k+j], d[j]);}}
}

static void ledger_merge(struct ledger_sum *into, struct ledger_sum *from)
{
    ledger_normalize(into); ledger_normalize(from);
    for(int i = 0; i < LEDGER_NLIMB; i++) {into->limb[i] += from->limb[i]; from->limb[i] = 0;}
    ledger_normalize(into);
}

static double ledger_value(const struct ledger_sum *s) /* deterministic: a function of the (normalized) limbs only */
{
    struct ledger_sum c = *s; int neg = (c.limb[LEDGER_NLIMB-1] < 0); /* the top limb holds the sign: sum the magnitude, or -1 x 2^1120 overflows */
    if(neg) {for(int i = 0; i < LEDGER_NLIMB; i++) {c.limb[i] = -c.limb[i];} ledger_normalize(&c);}
    double v = 0;
    for(int i = LEDGER_NLIMB - 1; i >= 0; i--) {v += ldexp((double) c.limb[i], 32*i + LEDGER_EXP0);}
    return neg ? -v : v;
}

void ledger_init(void)
{
    if(ledger_thread) {return;}
#ifdef _OPENMP
    ledger_nthreads = omp_get_max_threads();
#else
    ledger_nthreads = 1;
#endif
    ledger_thread = (struct ledger_sum *) calloc((size_t) ledger_nthreads * LEDGER_NROWS, sizeof(struct ledger_sum));
    if(RestartFlag != 1) {memset(ledger_total, 0, sizeof(ledger_total));}
#ifdef LEDGER_SLOTS
    ledger_slot_thread = (struct ledger_sum *) calloc((size_t) ledger_nthreads * LEDGER_SLOT_ROWS * NUM_METAL_SPECIES, sizeof(struct ledger_sum));
    if(RestartFlag != 1) {memset(ledger_slot_total, 0, sizeof(ledger_slot_total));}
#endif
}

#ifdef LEDGER_SLOTS
void ledger_add_slot(int row, int k, double x) /* as ledger_add, for metal slot k */
{
    int t = 0;
#ifdef _OPENMP
    t = omp_get_thread_num();
#endif
    if(!ledger_slot_thread || t >= ledger_nthreads) {endrun(78204);}
    ledger_add_exact(&ledger_slot_thread[((size_t) t * LEDGER_SLOT_ROWS + row) * NUM_METAL_SPECIES + k], x);
}
static void ledger_slot_fold(void)
{
    for(int t = 0; t < ledger_nthreads; t++) {for(int r = 0; r < LEDGER_SLOT_ROWS; r++) {for(int k = 0; k < NUM_METAL_SPECIES; k++) {
        ledger_merge(&ledger_slot_total[r][k], &ledger_slot_thread[((size_t) t * LEDGER_SLOT_ROWS + r) * NUM_METAL_SPECIES + k]);}}}
}
#endif

void ledger_add(int row, double x) /* from inside a module's (threaded) loop; no communication */
{
    int t = 0;
#ifdef _OPENMP
    t = omp_get_thread_num();
#endif
    if(!ledger_thread || t >= ledger_nthreads) {endrun(78201);}
    ledger_add_exact(&ledger_thread[(size_t) t * LEDGER_NROWS + row], x);
#ifdef OUTPUT_ENERGY_STEP_TRACE
    estep_ledger_hook(row, x); /* the rows that are energy-trace bookings */
#endif
}

#ifdef COSMIC_RAY_FLUID
/* the kick of CR bin k of cell i, before the new energy eCR_new is stored: fluxes, streaming, and what the cap and the zero floor change */
void ledger_cr_kick(int i, int k, double dt, double eCR_new)
{
    double loss = 0, d = CellP[i].DtCosmicRayEnergy[k] * dt;
#if !defined(CRFLUID_EVOLVE_SCATTERINGWAVES) && !defined(CRFLUID_EVOLVE_SPECTRUM)
    loss = -CellP[i].DtCosmicRayEnergy_StreamingLoss[k] * dt;
#endif
    ledger_add(LEDGER_E_CR_STREAMING, loss); ledger_add(LEDGER_E_CR_TRANSPORT, d + loss);
    ledger_add(LEDGER_E_CR_CLIP, eCR_new - (CellP[i].CosmicRayEnergy[k] + d));
}
void ledger_cr_exchange(double dCR_div) {ledger_add(LEDGER_E_CR_EXCHANGE, dCR_div);}
void ledger_cr_shock(double dE) {ledger_add(LEDGER_E_CR_SHOCK, dE);}
#endif
#ifdef SGCHEM
void ledger_kick_floor(double dE) {ledger_add(LEDGER_E_KICK_FLOOR, dE);}
#endif

#ifdef LEDGER_OUTFLOW_BOUNDARY
/* a gas cell or star that left through an outflow face, once: where the dead particle is removed, or before the ledger is read */
void ledger_book_outflow(int i)
{
    const double m = P[i].OutflowMass; P[i].OutflowMass = 0;
    if(!(m > 0) || (P[i].Type != 0 && P[i].Type != 4)) {return;}
    ledger_add(LEDGER_M_OUTFLOW, m); ledger_add(LEDGER_MZ_OUTFLOW, m * P[i].Metallicity[0]);
#ifdef LEDGER_SLOTS
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {ledger_add_slot(LEDGER_SLOT_OUTFLOW, k, m * P[i].Metallicity[k]);}
#endif
}
static void ledger_book_outflow_pending(void) /* particles not yet removed; imported ghost copies sit above the local ones */
{
    for(int i = 0, n_local = ghost_get_num_local(); i < n_local; i++) {if(P[i].Mass <= 0) {ledger_book_outflow(i);}}
}
#endif

/* the state rows of this rank's particles i, summed exactly (ledger_add_exact_atomic) into rows[] -- one Kokkos kernel per pass, on
   the device or on the host execution space (gizmo_stage_on_device); integer sums, so both give the bits of the former plain loops.
   A pass adds at most LEDGER_STATE_ADDS terms to a row per particle, each below 2^32 in every limb: passes of 2^30 / LEDGER_STATE_ADDS
   particles keep every limb below 2^63 until the normalization that follows each pass */
#ifdef COSMIC_RAY_FLUID
#define LEDGER_STATE_ADDS (N_CR_PARTICLE_BINS > 1 ? N_CR_PARTICLE_BINS : 1)
#else
#define LEDGER_STATE_ADDS 1
#endif
static void ledger_state_sums(struct ledger_sum *rows)
{
    const int n = NumPart, ng = N_gas, on_device = gizmo_stage_on_device(n);
    struct ledger_sum *acc = on_device ? (struct ledger_sum *) gizmo_gpu_alloc_shared((size_t) LEDGER_NROWS * sizeof(struct ledger_sum), "ledger_state_rows") : NULL;
    const int dev = on_device && acc;  /* no shared memory: the host space takes it */
    if(!dev) {acc = (struct ledger_sum *) calloc(LEDGER_NROWS, sizeof(struct ledger_sum));}
    else {memset(acc, 0, (size_t) LEDGER_NROWS * sizeof(struct ledger_sum));}
    const struct particle_data *kp = P; const struct gas_cell_data *kc = CellP;
    const double a2inv = All.cf_a2inv, atime = All.cf_atime; (void) a2inv; (void) atime; (void) kc; (void) ng;
    const int pass = (1 << 30) / LEDGER_STATE_ADDS;
    for(int first = 0; first < n; first += pass)
    {
        const int m = (n - first < pass) ? n - first : pass;
        gizmo_stage_for("ledger_state_rows", dev, m, KOKKOS_LAMBDA(int a) {
            const int i = first + a;
#ifdef COSMIC_RAY_FLUID
            if(i < ng && kp[i].Type == 0) {for(int k = 0; k < N_CR_PARTICLE_BINS; k++) {ledger_add_exact_atomic(&acc[LEDGER_E_CR], kc[i].CosmicRayEnergy[k]);}}
#endif
#ifdef TEST_MHD_ENERGY_LEDGER_OUTPUT
            if(i < ng && kp[i].Type == 0 && kp[i].Mass > 0 && kc[i].Density > 0) {
                ledger_add_exact_atomic(&acc[LEDGER_E_TH], kp[i].Mass * kc[i].InternalEnergy);
                ledger_add_exact_atomic(&acc[LEDGER_E_KIN], 0.5 * kp[i].Mass * kp[i].Vel.norm_sq() * a2inv);
                double eb = 0.5 * kc[i].B.norm_sq() * kc[i].Density / (kp[i].Mass * atime); /* kicked B, as u and v */
                ledger_add_exact_atomic(&acc[LEDGER_E_B], eb);
                if(kc[i].LedgerEB >= 0) {ledger_add_exact_atomic(&acc[LEDGER_E_B_VOLUME_CHANGE_PENDING], eb - kc[i].LedgerEB);} /* drifted volume since the last B kick */
#ifdef DIVBCLEANING_CONSERVATIVE_PSI_OVER_CH
                ledger_add_exact_atomic(&acc[LEDGER_E_PSI], 0.5 * kc[i].PsiZ * kc[i].PsiZ / atime);
#endif
            }
#endif
#ifdef GALSF_ISMDUSTCHEM_HU_MODEL /* carbonaceous dust: element 2; silicate: all other dust (O, Mg, Si, Fe) */
            if(i < ng && kp[i].Type == 0 && kp[i].Mass > 0) {
                ledger_add_exact_atomic(&acc[LEDGER_M_DUST_C], kp[i].Mass * kc[i].ISMDustChem_Dust_Metal[2]);
                ledger_add_exact_atomic(&acc[LEDGER_M_DUST_SIL], kp[i].Mass * (kc[i].ISMDustChem_Dust_Metal[0] - kc[i].ISMDustChem_Dust_Metal[2]));
            }
#endif
#ifdef GALSF
            if(kp[i].Type == 0) {ledger_add_exact_atomic(&acc[LEDGER_M_GAS], kp[i].Mass); ledger_add_exact_atomic(&acc[LEDGER_MZ_GAS], kp[i].Mass * kp[i].Metallicity[0]);}
            if(kp[i].Type == 4) {ledger_add_exact_atomic(&acc[LEDGER_M_STARS], kp[i].Mass); ledger_add_exact_atomic(&acc[LEDGER_MZ_STARS], kp[i].Mass * kp[i].Metallicity[0]);}
#endif
        });
        for(int r = 0; r < LEDGER_NROWS; r++) {ledger_normalize(&acc[r]);}
    }
    loop_route_count("ledger_state_rows", dev ? LOOP_ROUTE_DEVICE_KERNEL : LOOP_ROUTE_HOST_KERNEL, n);
    for(int r = 0; r < LEDGER_NROWS; r++) {if(ledger_row_is_state[r]) {ledger_merge(&rows[r], &acc[r]);}}
    if(dev) {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(acc);} else {free(acc);}
}

static void ledger_state_rows(void) /* the state rows: sums over this rank's particles now */
{
    for(int r = 0; r < LEDGER_NROWS; r++) {if(ledger_row_is_state[r]) {memset(&ledger_total[r], 0, sizeof(ledger_total[r]));}}
    ledger_state_sums(ledger_total);
}


void ledger_output(void) /* at every snapshot: fold the threads, one MPI_Reduce, rank 0 writes a row */
{
    if(!ledger_thread) {return;}
#ifdef LEDGER_OUTFLOW_BOUNDARY
    ledger_book_outflow_pending();
#endif
    for(int t = 0; t < ledger_nthreads; t++) {for(int r = 0; r < LEDGER_NROWS; r++) {ledger_merge(&ledger_total[r], &ledger_thread[(size_t) t * LEDGER_NROWS + r]);}}
    ledger_state_rows();
    static int64_t glob[LEDGER_NROWS][LEDGER_NLIMB];
    int64_t loc[LEDGER_NROWS][LEDGER_NLIMB];
    for(int r = 0; r < LEDGER_NROWS; r++) {memcpy(loc[r], ledger_total[r].limb, sizeof(loc[r]));}
    MPI_Reduce(loc, glob, LEDGER_NROWS * LEDGER_NLIMB, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask != 0) {return;}
#define LEDGER_ROW_UNIT(id, name, unit, state) (double) (unit),
    const double ledger_row_unit[LEDGER_NROWS] = {LEDGER_ROWS(LEDGER_ROW_UNIT)}; /* booked in code units */
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sledger.txt", All.OutputDir);
    static FILE *fd = NULL;
    if(!fd) {
        if(!(fd = fopen(buf, (RestartFlag == 0) ? "w" : "a"))) {printf("ledger: cannot open '%s'\n", buf); endrun(78202);}
        fseek(fd, 0, SEEK_END);
        if(ftell(fd) == 0) {fprintf(fd, "# time"); for(int r = 0; r < LEDGER_NROWS; r++) {fprintf(fd, " %s", ledger_row_names[r]);} fprintf(fd, "  (cumulative; M_gas M_stars MZ_gas MZ_stars: at output)\n");} /* a new file, also on a start from a snapshot */
    }
    fprintf(fd, "%.17g", All.Time);
    for(int r = 0; r < LEDGER_NROWS; r++) {
        struct ledger_sum s; memcpy(s.limb, glob[r], sizeof(s.limb)); ledger_normalize(&s);
        fprintf(fd, " %.17g", ledger_value(&s) * ledger_row_unit[r]);
    }
    fprintf(fd, "\n"); fflush(fd);
}

void ledger_restart_io(void (*io)(void *, size_t, int), int modus) /* modus 0 write, 1 read; the layout is checked */
{
    int layout[2] = {LEDGER_NROWS, LEDGER_NLIMB}, stored[2] = {LEDGER_NROWS, LEDGER_NLIMB};
    if(modus == 0) {for(int t = 0; t < ledger_nthreads; t++) {for(int r = 0; r < LEDGER_NROWS; r++) {ledger_merge(&ledger_total[r], &ledger_thread[(size_t) t * LEDGER_NROWS + r]);}}}
    io(modus ? (void *) stored : (void *) layout, sizeof(layout), modus);
    if(stored[0] != LEDGER_NROWS || stored[1] != LEDGER_NLIMB) {printf("ledger: the restart file holds %d rows x %d limbs, this build %d x %d\n", stored[0], stored[1], LEDGER_NROWS, LEDGER_NLIMB); endrun(78203);}
    io(ledger_total, sizeof(ledger_total), modus);
#ifdef LEDGER_SLOTS
    int slot_layout[2] = {LEDGER_SLOT_ROWS, NUM_METAL_SPECIES}, slot_stored[2] = {LEDGER_SLOT_ROWS, NUM_METAL_SPECIES};
    if(modus == 0) {ledger_slot_fold();}
    io(modus ? (void *) slot_stored : (void *) slot_layout, sizeof(slot_layout), modus);
    if(slot_stored[0] != LEDGER_SLOT_ROWS || slot_stored[1] != NUM_METAL_SPECIES) {printf("ledger: the restart file holds %d x %d slot rows, this build %d x %d\n", slot_stored[0], slot_stored[1], LEDGER_SLOT_ROWS, NUM_METAL_SPECIES); endrun(78205);}
    io(ledger_slot_total, sizeof(ledger_slot_total), modus);
#endif
}

#ifdef OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS
/* mass_balance_steps.txt: at a checkpoint inside the step, baryon mass (gas + stars) and gas, star and ledger-corrected metal
   mass; a line only when one of M_bary, M_Z_gas, M_Z_ledger changed by more than 1e-14 since the previous checkpoint, so a leak
   is found between the two checkpoints that bracket it. M_Z_ledger = gas + star metals + diffusion exchange not yet applied -
   (metals delivered to gas - metals taken from stars), constant when the books close. The sums are long double (their terms
   cancel to a much smaller total, which a double sum resolves only to the spacing of doubles near the terms). With LEDGER_SLOTS the
   same closure per metal slot, in the same reduction, to mass_balance_elements.txt (stella_dev 8227ec120, 9335b5ced). One
   MPI_Allreduce per call; code units. */
static long long ledger_step_ncalls_all = 0; /* checkpoints so far, the same on all tasks (each is collective) */
long long ledger_step_ncalls(void) {return ledger_step_ncalls_all;}
void ledger_step_checkpoint(const char *tag)
{
    ledger_step_ncalls_all++;
    static long double last[3] = {-1., -1., -1.};
    static long long calls = 0;
    enum {N_SCALAR = 8}; /* M_gas, M_stars, MZ_gas, MZ_stars, net yield (cumulative rows of this rank), diffusion exchange in flight, mass and metals gone through an outflow face */
#ifdef LEDGER_SLOTS
    enum {EL_GAS, EL_STARS, EL_NET, EL_OUT, EL_TO_GAS, EL_N}; /* per slot: gas, stars, booked net yield, gone through an outflow face, booked into the gas */
#ifdef GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS
    enum {OC_ABOVE, OC_NEG, OC_EXCESS, OC_FRESH, OC_RBAD, OC_N}; /* origin labels: cells with labels above Z, with a label < 0, labelled mass above Z; cells with fresh yields above Z, with recycled fractions out of order */
    const int n_oc0 = N_SCALAR + EL_N * NUM_METAL_SPECIES, n_red = n_oc0 + OC_N;
#else
    const int n_red = N_SCALAR + EL_N * NUM_METAL_SPECIES;
#endif
#else
    const int n_red = N_SCALAR;
#endif
    std::vector<long double> loc(n_red, 0.0L), glob(n_red, 0.0L);
    for(int i = 0, n_local = ghost_get_num_local(); i < n_local; i++) { /* imported ghost copies sit above the local cells */
        if(P[i].Mass <= 0) {continue;}
        if(P[i].Type == 0) {loc[0] += P[i].Mass; loc[2] += (long double) P[i].Mass * P[i].Metallicity[0];}
        else if(P[i].Type == 4) {loc[1] += P[i].Mass; loc[3] += (long double) P[i].Mass * P[i].Metallicity[0];}
#ifdef LEDGER_SLOTS
        if(P[i].Type == 0 || P[i].Type == 4) {
            long double *el = &loc[N_SCALAR + ((P[i].Type == 0) ? EL_GAS : EL_STARS) * NUM_METAL_SPECIES];
            for(int k = 0; k < NUM_METAL_SPECIES; k++) {el[k] += (long double) P[i].Mass * P[i].Metallicity[k];}
        }
#ifdef GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS
        if(P[i].Type == 0) { /* the per-cell bounds of the labels */
            const MyFloat *F = &P[i].Metallicity[GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET];
            double fsum = 0, fresh = 0; int neg = 0, rbad = 0;
            for(int c = 0; c < GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS; c++) {if(c < 4) {fsum += F[c];} else if(c < 8) {fresh += F[c];} if(F[c] < 0) {neg = 1;}}
            if(fsum > P[i].Metallicity[0] + 1.0e-12) {loc[n_oc0 + OC_ABOVE] += 1; loc[n_oc0 + OC_EXCESS] += (long double) P[i].Mass * (fsum - P[i].Metallicity[0]);} /* more labelled metal than metal */
            loc[n_oc0 + OC_NEG] += neg;
            if(fresh > P[i].Metallicity[0] + 1.0e-12) {loc[n_oc0 + OC_FRESH] += 1;} /* more fresh yields than metal */
            for(int c = 8; c < GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS; c++) {if(F[c] > ((c == 8) ? 1.0 : (double) F[c-1]) + 1.0e-12 || F[c] < -1.0e-12) {rbad = 1;}}
            loc[n_oc0 + OC_RBAD] += rbad;
        }
#endif
#endif
    }
#ifdef LEDGER_OUTFLOW_BOUNDARY
    if(ledger_thread) {
        ledger_book_outflow_pending();
        for(int t = 0; t < ledger_nthreads; t++) {for(int r = LEDGER_M_OUTFLOW; r <= LEDGER_MZ_OUTFLOW; r++) {ledger_merge(&ledger_total[r], &ledger_thread[(size_t) t * LEDGER_NROWS + r]);}}
        loc[6] = (long double) ledger_value(&ledger_total[LEDGER_M_OUTFLOW]); loc[7] = (long double) ledger_value(&ledger_total[LEDGER_MZ_OUTFLOW]);
    }
#endif
#if defined(GALSF_SINGLE_STARS_EVOLUTION_TABLES) && defined(GALSF_SINGLE_STARS_FROM_IMF) && defined(GALSF_FB_MECHANICAL)
    if(ledger_thread) {
        for(int t = 0; t < ledger_nthreads; t++) {for(int r = 0; r < LEDGER_NROWS; r++) {ledger_merge(&ledger_total[r], &ledger_thread[(size_t) t * LEDGER_NROWS + r]);}}
        loc[4] = (long double) ledger_value(&ledger_total[LEDGER_MZ_FB_TO_GAS]) - (long double) ledger_value(&ledger_total[LEDGER_MZ_STARS_LOST]);
    }
#endif
#ifdef LEDGER_SLOTS
    if(ledger_slot_thread) {
        ledger_slot_fold();
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {loc[N_SCALAR + EL_NET * NUM_METAL_SPECIES + k] = (long double) ledger_value(&ledger_slot_total[LEDGER_SLOT_TO_GAS][k]) - (long double) ledger_value(&ledger_slot_total[LEDGER_SLOT_FROM_STARS][k]);
            loc[N_SCALAR + EL_OUT * NUM_METAL_SPECIES + k] = (long double) ledger_value(&ledger_slot_total[LEDGER_SLOT_OUTFLOW][k]);
            loc[N_SCALAR + EL_TO_GAS * NUM_METAL_SPECIES + k] = (long double) ledger_value(&ledger_slot_total[LEDGER_SLOT_TO_GAS][k]);}
    }
#endif
    MPI_Allreduce(loc.data(), glob.data(), n_red, MPI_LONG_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask != 0) {calls++; return;}
    long double now[3] = {glob[0] + glob[1] + glob[6], glob[2], glob[2] + glob[3] + glob[5] + glob[7] - glob[4]}, d[3] = {0, 0, 0};
    int log_it = (calls == 0);
    for(int k = 0; k < 3; k++) {
        if(last[k] >= 0) {d[k] = now[k] - last[k]; if(last[k] > 0 && fabsl(d[k]) / last[k] > 1.0e-14) {log_it = 1;}}
        last[k] = now[k];
    }
    if(log_it) {
        char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
        snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%smass_balance_steps.txt", All.OutputDir);
        FILE *f = fopen(buf, "a");
        if(f) {
            if(ftell(f) == 0) {fprintf(f, "# call tag time M_bary dM_bary M_Z_gas dM_Z_gas M_Z_stars M_Z_netyield_cumulative M_Z_ledger dM_Z_ledger M_Z_inflight (code units; lines only where a change exceeds 1e-14)\n");}
            fprintf(f, "%lld %s %.10e %.16e %+.16e %.16e %+.16e %.16e %+.16e %.16e %+.16e %+.16e\n", calls, tag, All.Time, (double) now[0], (double) d[0], (double) now[1], (double) d[1], (double) glob[3], (double) glob[4], (double) now[2], (double) d[2], (double) glob[5]);
            fclose(f);
        }
    }
#ifdef LEDGER_SLOTS
    { /* per slot L = gas + stars - net yield, constant when the books close; dL relative to S = |gas| + |stars| of that slot */
        static std::vector<long double> last_L;
        const long double *el = &glob[N_SCALAR];
        std::vector<long double> L(NUM_METAL_SPECIES);
        std::vector<double> rel(NUM_METAL_SPECIES, 0.0);
        int worst = -1;
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {
            long double g = el[EL_GAS * NUM_METAL_SPECIES + k], st = el[EL_STARS * NUM_METAL_SPECIES + k], out = el[EL_OUT * NUM_METAL_SPECIES + k], S = fabsl(g) + fabsl(st) + fabsl(out);
            L[k] = g + st + out - el[EL_NET * NUM_METAL_SPECIES + k];
            if(!last_L.empty()) {
                long double dL = L[k] - last_L[k];
                rel[k] = (S > 0) ? (double) (dL / S) : ((dL != 0) ? HUGE_VAL : 0.);
                if(worst < 0 || fabs(rel[k]) > fabs(rel[worst])) {worst = k;}
            }
        }
        if(last_L.empty() || (worst >= 0 && fabs(rel[worst]) > 1.0e-14)) {
            char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
            snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%smass_balance_elements.txt", All.OutputDir);
            FILE *f = fopen(buf, "a");
            if(f) {
                if(ftell(f) == 0) {
                    fprintf(f, "# per metal slot L = gas + stars + gone through an outflow face - (deposited into gas by feedback - taken from stars), constant when the books close; a line at the first call and\n");
                    fprintf(f, "# where some slot's |dL|/S > 1e-14 since the previous checkpoint (S = |gas| + |stars| + |outflow| of the slot). Slot 0: all metals; 1..10 He C N O Ne Mg Si S Ca Fe in the FIRE layout.\n");
                    fprintf(f, "# call tag time worst_slot its_dL/S dL/S per slot:"); for(int k = 0; k < NUM_METAL_SPECIES; k++) {fprintf(f, " s%d", k);} fprintf(f, "\n");
                }
                fprintf(f, "%lld %s %.10e %d %+.6e", calls, tag, All.Time, worst, (worst >= 0) ? rel[worst] : 0.);
                for(int k = 0; k < NUM_METAL_SPECIES; k++) {fprintf(f, " %+.3e", rel[k]);}
                fprintf(f, "\n"); fclose(f);
            }
        }
        last_L = L;
    }
#ifdef GALSF_SINGLE_STARS_METAL_ORIGIN_TRACERS
    { /* metal-origin ledger per label slot (mass_balance_origin.txt, the format of stella_dev): L = labelled mass in the gas - booked
         into the gas + taken out of it, constant to round-off. Here the stars carry the labels of their birth gas, so taken out =
         what the stars hold + what they returned (booked as taken from stars) + what left through an outflow face; L is then the
         slot's closure of mass_balance_elements.txt */
        const int NL = GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS, o0 = GALSF_SINGLE_STARS_METAL_ORIGIN_OFFSET;
        const long double *el = &glob[N_SCALAR];
        static long double last_OL[GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS]; static int have_OL = 0; static double last_cnt[OC_N] = {0};
        static const char *ch_name[12] = {"SN", "AGB", "Wind", "Ia", "fSN", "fAGB", "fWnd", "fIa", "rec1", "rec2", "rec3", "rec+"};
        long double gas[GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS], OL[GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS];
        double rel[GALSF_SINGLE_STARS_METAL_ORIGIN_NSLOTS], cnt[OC_N], worst_rel = 0; int worst = -1;
        for(int c = 0; c < NL; c++) {
            const int k = o0 + c;
            long double booked_in = el[EL_TO_GAS * NUM_METAL_SPECIES + k], from_stars = booked_in - el[EL_NET * NUM_METAL_SPECIES + k];
            long double taken_out = el[EL_STARS * NUM_METAL_SPECIES + k] + from_stars + el[EL_OUT * NUM_METAL_SPECIES + k];
            gas[c] = el[EL_GAS * NUM_METAL_SPECIES + k]; OL[c] = gas[c] - booked_in + taken_out;
            long double S = fabsl(gas[c]) + fabsl(taken_out), d = have_OL ? OL[c] - last_OL[c] : 0.0L;
            rel[c] = (S > 0) ? (double)(d / S) : ((d != 0) ? HUGE_VAL : 0);
            if(worst < 0 || fabs(rel[c]) > fabs(worst_rel)) {worst_rel = rel[c]; worst = c;}
            last_OL[c] = OL[c];
        }
        int cnt_new = 0;
        for(int q = 0; q < OC_N; q++) {cnt[q] = (double) glob[n_oc0 + q]; if(q != OC_EXCESS && cnt[q] != last_cnt[q]) {cnt_new = 1;} last_cnt[q] = cnt[q];} /* the counts are logged when they change */
        if(!have_OL || fabs(worst_rel) > 1.0e-14 || cnt_new) {
            char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
            snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%smass_balance_origin.txt", All.OutputDir);
            FILE *f = fopen(buf, "a");
            if(f) {
                if(ftell(f) == 0) {
                    fprintf(f, "### Metal-origin ledger per channel: L = labelled metal mass in the gas - booked into the gas + taken out of it (stars, outflow), constant to round-off.\n");
                    fprintf(f, "### Logs the first call and every checkpoint where some |dL|/S > 1e-14 (S = gas + taken out) or the number of cells with more labelled metal than metal, or with a label below zero, changes.\n");
                    fprintf(f, "### Labels are metal mass by channel per unit cell mass (Metallicity slots %d..). Booked: feedback deposits, the Ia conversion, the SN ejecta cell; taken out: the labels the stars hold and\n", o0);
                    fprintf(f, "### returned, outflow. The labels diffuse only with METALS_EXACT_PAIRWISE_EXCHANGE. After a start from a single-precision snapshot cells that are almost fully labelled can\n");
                    fprintf(f, "### count as above Z (labels and Z are rounded separately). The first checkpoint after a restart is logged: its L (17-20) shows the ledger came through.\n");
                    fprintf(f, "###  (1) call_num  (2) tag  (3) t  (4) worst channel  (5) its dL/S  (6-9) dL/S SN AGB Wind Ia  (10-13) gas mass by channel  (14) cells with sum of labels > Z + 1e-12  (15) cells with a label < 0  (16) labelled mass above Z  (17-20) L by channel (0 through a run that began without labels, restarts included)\n");
#ifdef GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS
                    fprintf(f, "### GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS: each block above has %d columns, not 4: SN AGB Wind Ia, then fresh yields fSN fAGB fWnd fIa, then mass that has been in a star >= 1..%d times; (6+%d..) gas, then counts, then L, then cells with fresh yields > Z + 1e-12, cells with recycled fractions not 1 >= rec1 >= rec2 .. >= 0 (1e-12)\n", NL, GALSF_SINGLE_STARS_RECYCLING_GENERATIONS, NL);
#endif
                }
                fprintf(f, "%8lld  %-22s  %.10e  %-4s  %+.6e", calls, tag, All.Time, ch_name[worst < 12 ? worst : 11], worst_rel);
                for(int c = 0; c < NL; c++) {fprintf(f, "  %+.3e", rel[c]);}
                for(int c = 0; c < NL; c++) {fprintf(f, "  %.10e", (double) gas[c]);}
                fprintf(f, "  %.0f  %.0f  %.6e", cnt[OC_ABOVE], cnt[OC_NEG], cnt[OC_EXCESS]);
                for(int c = 0; c < NL; c++) {fprintf(f, "  %+.6e", (double) OL[c]);}
#ifdef GALSF_SINGLE_STARS_ORIGIN_LABELS_THROUGH_STARS
                fprintf(f, "  %.0f  %.0f", cnt[OC_FRESH], cnt[OC_RBAD]);
#endif
                fprintf(f, "\n"); fclose(f);
            }
        }
        have_OL = 1;
    }
#endif
#endif
    calls++;
}

#ifdef OUTPUT_MASS_BALANCE_BREAKDOWN
/* diff_unpack_breakdown.txt, per hydro step: sum over the cells of the diffusive exchange applied (0 for a conservative solver), of
   what the floor at zero added on top (0 unless the floor fired) and of the absolute exchange. One MPI_Allreduce per call; code units. */
void ledger_diffusion_breakdown(double dMZ_pair, double dMZ_clamp, double dMZ_gross)
{
    double loc[3] = {dMZ_pair, dMZ_clamp, dMZ_gross}, glob[3];
    MPI_Allreduce(loc, glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(ThisTask != 0) {return;}
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sdiff_unpack_breakdown.txt", All.OutputDir);
    FILE *f = fopen(buf, "a");
    if(f) {
        if(ftell(f) == 0) {fprintf(f, "# time dM_Z_pair_flux dM_Z_clamp dM_Z_gross (code units)\n");}
        fprintf(f, "%.10e %+.16e %+.16e %.16e\n", All.Time, glob[0], glob[1], glob[2]);
        fclose(f);
    }
}

/* MCBAL lines on stdout at each checkpoint: masses in Msun, gas mass in every metal slot, range and count of cells whose
   sum(Met[1..]) leaves one by more than 1e-6 (only the full table layout closes to one). Four reductions per call. */
void ledger_element_balance(const char *tag)
{
    double loc[2 + NUM_METAL_SPECIES] = {0}, glob[2 + NUM_METAL_SPECIES], smin = 1e30, smax = -1e30, gmin, gmax; long nviol = 0, gviol;
    for(int i = 0, n_local = ghost_get_num_local(); i < n_local; i++) { /* imported ghost copies sit above the local cells */
        if(P[i].Mass <= 0) {continue;}
        if(P[i].Type == 4) {loc[1] += P[i].Mass;}
        if(P[i].Type != 0) {continue;}
        loc[0] += P[i].Mass; double sum = 0;
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {loc[2 + k] += P[i].Mass * P[i].Metallicity[k]; if(k > 0) {sum += P[i].Metallicity[k];}}
        smin = DMIN(smin, sum); smax = DMAX(smax, sum); if(fabs(sum - 1.) > 1.e-6) {nviol++;}
    }
    MPI_Reduce(loc, glob, 2 + NUM_METAL_SPECIES, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&smin, &gmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD); MPI_Reduce(&smax, &gmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&nviol, &gviol, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if(ThisTask != 0) {return;}
    printf("MCBAL %s t=%.6e M_tot=%.10e M_gas=%.10e M_star=%.10e sumMet: min=%.9e max=%.9e #viol=%ld\n", tag, All.Time, (glob[0] + glob[1]) * UNIT_MASS_IN_SOLAR, glob[0] * UNIT_MASS_IN_SOLAR, glob[1] * UNIT_MASS_IN_SOLAR, gmin, gmax, gviol);
    printf("MCBAL %s per-element:", tag); for(int k = 0; k < NUM_METAL_SPECIES; k++) {printf(" %.6e", glob[2 + k] * UNIT_MASS_IN_SOLAR);} printf("\n"); fflush(stdout);
}
#endif
#endif /* OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS */

#endif /* OUTPUT_MASS_METAL_ENERGY_LEDGER */
