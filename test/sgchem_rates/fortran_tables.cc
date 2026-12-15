/* Runs the table set-up of the SGChem Fortran at the pinned version (coolinmo.F, cheminmo.F, const_rates.F, compiled as they are) and
   writes its tables. usage: fortran_tables OUT [TEMPERATURES]
   OUT: doubles temptab[10000], chtab[10000][173], cltab[10000][76], crtab[13], crphot[12], cst[91], He per H nucleus.
   TEMPERATURES: 10000 ascending doubles used instead of the Fortran's own; only read by a copy of coolinmo.F in which
   test_sgchem_rates.py has replaced the line that sets them by a call of test_temperature. */
#include <cstdio>
#include <cstdlib>

enum {NMD = 10000, NCHTAB = 173, NCLTAB = 76};

/* the COMMON blocks of cool.h, as far as they are needed here */
extern "C" {
extern struct {
    double temptab[NMD], cltab[NMD][NCLTAB], chtab[NMD][NCHTAB], dtcltab[NMD][NCLTAB], dtchtab[NMD][NCHTAB];
    double crtab[13], crphot[12], phtab[54], cst[91], dtlog, tmax, tmin, deff, f_rsc, phi_pah;
} coolr_;
extern struct {int iphoto, iflag_mn, iflag_ad, iflag_atom, iflag_3bh2a, iflag_3bh2b, iflag_h3pra;} cooli_;
extern struct {double tdust, abundc, abundo, abundsi, abundD, abundM, abundN, G0, G0_LW, G0_dust, dust_to_gas_ratio, cosmic_ray_ion_rate;} coolrc_;
extern struct {double abhe, X_H_chem;} chem_comp_;
void coolinmo_(void);
void cheminmo_(void);

/* called by the Fortran, but not part of the rate tables */
void photoinit_(void) {}
void read_wss_collis_table_(void) {}
void sgchem_fatal_(int *code) {fprintf(stderr, "the Fortran stopped with code %d\n", *code); exit(3);}

static double temperature[NMD];
void test_temperature_(int *itemp, double *t) {*t = temperature[*itemp - 1];}
}

int main(int argc, char **argv)
{
    if(argc < 2) {return 2;}
    if(argc > 2)
    {
        FILE *f = fopen(argv[2], "rb");
        if(!f || fread(temperature, sizeof(double), NMD, f) != NMD) {return 2;}
        fclose(f);
    }
    cooli_.iflag_mn = 4;      /* H- + H+ mutual neutralization */
    cooli_.iflag_ad = 6;      /* H- + H associative detachment */
    cooli_.iflag_atom = 2;    /* atomic cooling */
    cooli_.iflag_3bh2a = 5;   /* H2 + H: collisional dissociation and three-body formation */
    cooli_.iflag_3bh2b = 4;   /* H2 + H2: one eighth of the H2 + H rates */
    cooli_.iflag_h3pra = 1;   /* H3+ dissociative recombination */
    coolr_.deff = 1; coolr_.phi_pah = 0.5; coolrc_.dust_to_gas_ratio = 1; coolrc_.cosmic_ray_ion_rate = 1;
    coolinmo_(); cheminmo_();
    FILE *f = fopen(argv[1], "wb"); if(!f) {return 2;}
    fwrite(coolr_.temptab, sizeof coolr_.temptab, 1, f);
    fwrite(coolr_.chtab, sizeof coolr_.chtab, 1, f); fwrite(coolr_.cltab, sizeof coolr_.cltab, 1, f);
    fwrite(coolr_.crtab, sizeof coolr_.crtab, 1, f); fwrite(coolr_.crphot, sizeof coolr_.crphot, 1, f);
    fwrite(coolr_.cst, sizeof coolr_.cst, 1, f); fwrite(&chem_comp_.abhe, sizeof(double), 1, f);
    return fclose(f) ? 2 : 0;
}
