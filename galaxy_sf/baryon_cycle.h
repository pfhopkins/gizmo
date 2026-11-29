#ifndef BARYON_CYCLE_H
#define BARYON_CYCLE_H
/* Baryon-cycle tracking of the Stella model (work plan item 23), all off by default:
   STELLA_WRITE_STAR_BIRTH_RECORDS      one record per star at formation -> birth_records_NNN.hdf5 at each output (galaxy_sf/stella_birth_records.cc)
   STELLA_ORIGIN_LABELS_THROUGH_STARS   stars inherit the origin labels of their birth gas and return them with their ejecta; the gas
                                        also carries fresh yields by producing channel and the mass fraction that has been inside a star
   Flow tables between catalogued objects: scripts/baryon_flow_tables.py on the snapshots, catalogues and birth records (no flag)
   The labels are CellP.MetalMassFrom[N_METAL_ORIGIN_SLOTS], per unit cell mass, and share the origin ledger of the mass trace:
     0-3  metal mass by the channel that ejected it last (SN, AGB, wind, Ia): all metals of the ejecta (as before)
     4-7  fresh yields by the channel that made them: ejecta metals above the star's birth metals; birth metals that carried
          such a label keep it when the star returns them
     8..  mass that has been inside a star at least 1, 2, ... STELLA_RECYCLING_GENERATIONS times; in pair diffusion its own passive-scalar
          flux on grad of the fraction, bounded so that 1 >= F_1 >= F_2 ... >= 0 (turb/turbulent_diffusion.h); 4-7 move with total Z */

#ifdef STELLA_WRITE_STAR_BIRTH_RECORDS
void stella_birth_record_add(int i, int iparent, double m_drawn_solar); /* star i just got its mass; iparent = the cell that spawned it (same rank) */
size_t stella_birth_records_record_size(void);                          /* restart file: bytes per record (checked on reading) */
size_t stella_birth_records_restart_bytes(void);                        /* restart file: size of this rank's pending records */
void *stella_birth_records_restart_buffer(size_t nbytes);               /* restart file: the pending records, resized to nbytes */
void stella_birth_records_write(int num);                               /* collective: all pending records -> birth_records_NNN.hdf5 */
void stella_ejecta_cell_record_add(int j, int i);                       /* SN ejecta cell j spawned from star i -> group SNEjectaCells */
#endif

#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
/* slots 4.. of a star's ejecta per unit ejecta mass; star = its BirthMetalMassFrom, z_ej = metal mass fraction of the ejecta, ch = channel */
static inline void stella_origin_ejecta_slots(const MyFloat *star, double z_birth, double z_ej, int ch, double *e)
{
    double ret = DMIN(z_ej, z_birth), fresh = z_ej - ret, s = (z_birth > 0) ? ret / z_birth : 0; /* birth metals returned unprocessed, yields made in the star */
    if(fresh < 0) {fresh = 0;}
    for(int c = 0; c < 4; c++) {e[4 + c] = s * star[4 + c] + ((c == ch) ? fresh : 0);}
    e[8] = 1; /* all ejecta have been inside this star */
    for(int g = 1; g < STELLA_RECYCLING_GENERATIONS; g++) {e[8 + g] = star[8 + g - 1];}
}

/* kernel deposit of slots 4..: cell j of mass Mass_j gains dM = wk * Mej; c_ia = cell gas converted to the ejecta composition (Ia only) */
static inline void stella_origin_deposit_slots(int j, double Mass_j, double dM, double c_ia, double Mej, double yield_metals, int ch, const MyFloat *star, double z_birth)
{
    if(Mej <= 0) {return;}
    double e[N_METAL_ORIGIN_SLOTS], Mnew_j = Mass_j + dM;
    stella_origin_ejecta_slots(star, z_birth, yield_metals / Mej, ch, e);
    for(int k = 4; k < N_METAL_ORIGIN_SLOTS; k++) {
        double c = (k < 8) ? c_ia : 0; /* Ia-converted gas: its metals become Ia yields, its mass keeps its recycling share */
        double F_old;
        #pragma omp atomic read
        F_old = CellP[j].MetalMassFrom[k];
        double dq = (dM + c) * e[k];
        double dF = (dq - F_old * (dM + c)) / Mnew_j;
        #pragma omp atomic
        CellP[j].MetalMassFrom[k] += dF;
        #pragma omp atomic
        CumulOriginToGas[k] += dq - F_old * c; /* origin ledger, as slots 0-3 */
    }
    if(c_ia > 0) { /* a slot the conversion's round-off left below zero: to zero, booked (as slots 0-3) */
        for(int k = 4; k < N_METAL_ORIGIN_SLOTS; k++) {
            double F_neg;
            #pragma omp atomic read
            F_neg = CellP[j].MetalMassFrom[k];
            if(F_neg >= 0) {continue;}
            #pragma omp atomic
            CellP[j].MetalMassFrom[k] -= F_neg;
            #pragma omp atomic
            CumulOriginToGas[k] -= F_neg * Mnew_j;
        }
    }
}

/* SN ejecta cell j spawned from star i: slots 4.. are those of the ejecta */
static inline void stella_origin_spawn_cell_slots(int j, int i)
{
    double e[N_METAL_ORIGIN_SLOTS];
    stella_origin_ejecta_slots(P[i].BirthMetalMassFrom, P[i].BirthMetallicity, P[j].Metallicity[0], 0, e);
    for(int k = 4; k < N_METAL_ORIGIN_SLOTS; k++) {CellP[j].MetalMassFrom[k] = e[k]; CumulOriginToGas[k] += P[j].Mass * e[k];}
}
#endif

#endif
