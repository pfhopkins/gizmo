/* Runs temperature, photochemical rates, cooling and dust temperature of the SGChem Fortran at the pinned version for a list of states.
   usage: fortran_cooling STATES OUT, input and output as cooling_eval.cc. The dust temperature is the root of the Fortran's own balance,
   bisected here to the last bit, not the value at which the Fortran stops. */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

enum {NIN = 38, NOUT = 126, NMD = 10000, NCH = 173, NCL = 76, NETAL = 352, NCHEM = (CHEMISTRYNETWORK == 17) ? 22 : 6};

extern "C" {
extern struct {
    double temptab[NMD], cltab[NMD][NCL], chtab[NMD][NCH], dtcltab[NMD][NCL], dtchtab[NMD][NCH], crtab[13], crphot[12], phtab[54], cst[91];
    double dtlog, tmax, tmin, deff, f_rsc, phi_pah, AV_conversion_factor, AV_ext, h2_form_ex, h2_form_kin;
    double metals[9*NETAL], HeI[51], HeII[51], dm_density;
} coolr_;
extern struct {
    double tdust, abundc, abundo, abundsi, abundD, abundM, abundN, G0, G0_LW, G0_dust, dust_to_gas_ratio, cosmic_ray_ion_rate, redshift, pdv_term;
    double lambda[28], lambda_chem[NCHEM], Zmass[12], rt[6], cr_energy_density;
} coolrc_;
extern struct {int iphoto, iflag_mn, iflag_ad, iflag_atom, iflag_3bh2a, iflag_3bh2b, iflag_h3pra, iflag_h2opc, idma_mass_option, isrf_option;} cooli_;
void coolinmo_(void); void cheminmo_(void); void load_h2_table_(void); void init_temperature_lookup_(void);
void lookup_temp_gamma_(double *abh2, double *ekn, double *temp, double *gamma);
void compute_h2_heating_fraction_(double *T, double *n, double *xh2, double *frac);
void calc_photo_(double *temp, double *rpar, double *abh2, double *abhd, double *abco, double *phrates, double *G_dust, double *chi);
void co_shielding_visser_(double *NCO, double *NH2, double *f);
void cool_func_(double *temp, double *yn, double *dl, double *divv, double *G_dust, double *abundances, double *ylam, double *rates, int *iflag_cmb, double *energy);
void dust_balance_(double *td, double *F, double *temp, double *yn, double *abHI, double *isrf_heat, double *cl14, double *ch7, double *Rdust, double *RH2);
void sgchem_fatal_(int *code) {fprintf(stderr, "the Fortran stopped with code %d\n", *code); exit(3);}
}

int main(int argc, char **argv)
{
    if(argc != 3) {return 2;}
    cooli_.iflag_mn = 4; cooli_.iflag_ad = 6; cooli_.iflag_atom = 2; cooli_.iflag_3bh2a = 5; cooli_.iflag_3bh2b = 4; cooli_.iflag_h3pra = 1; cooli_.isrf_option = 1;
    coolr_.deff = 1; coolr_.phi_pah = 0.5; coolrc_.dust_to_gas_ratio = 1; coolrc_.cosmic_ray_ion_rate = 1;
    coolinmo_(); cheminmo_(); load_h2_table_(); init_temperature_lookup_();
    coolr_.h2_form_ex = 0.84; coolr_.h2_form_kin = 0.12; coolr_.AV_conversion_factor = 5.348e-22;
    if(coolr_.f_rsc != 1) {return 4;}
    for(int k = 0; k < 54; k++) {coolr_.phtab[k] = (k + 1) * 1e-12;}

    FILE *f = fopen(argv[1], "rb"), *g = fopen(argv[2], "wb"); if(!f || !g) {return 2;}
    double s[NIN];
    while(fread(s, sizeof(double), NIN, f) == NIN) {
        double out[NOUT] = {0}, temp = s[0], yn = s[1], dl = s[2], divv = s[3]; int k;
        coolrc_.redshift = s[4]; coolrc_.abundc = s[5]; coolrc_.abundo = s[6]; coolrc_.abundsi = s[7]; coolrc_.abundD = s[8];
        coolrc_.G0 = s[9]; coolrc_.G0_LW = s[10]; coolrc_.G0_dust = s[11]; coolr_.AV_ext = s[12]; coolrc_.dust_to_gas_ratio = s[13]; coolrc_.cosmic_ray_ion_rate = s[14];
        double h2 = s[16], co = s[18], h = s[23], hd = s[24], ab[16] = {0};
        ab[0] = h2; ab[1] = s[17]; ab[4] = co; ab[6] = s[19]; ab[8] = s[20]; ab[9] = s[21]; ab[10] = s[22]; ab[11] = h; ab[12] = hd; ab[13] = s[25]; ab[14] = s[26]; ab[15] = s[27];
        const int element[9] = {2, 8, 4, 9, 3, 6, 10, 11, 5}; /* places of C N O Ne Mg Si S Ca Fe in Zmass, from 1 */
        for(k = 0; k < 12; k++) {coolrc_.Zmass[k] = 0;}
        for(k = 0; k < 9; k++) {coolrc_.Zmass[element[k]-1] = s[28+k];}

        lookup_temp_gamma_(&h2, &s[37], &out[0], &out[1]);
        compute_h2_heating_fraction_(&temp, &yn, &h2, &out[2]);
        double rpar[7] = {yn, dl, divv, 0, 0, 0, 0}, G_dust = 0, chi = -1;
        calc_photo_(&temp, rpar, &h2, &hd, &co, &out[3], &G_dust, &chi);
        out[57] = G_dust; out[58] = chi; out[59] = 1;
        double N_co = co * (dl * yn), N_h2 = h2 * (dl * yn);
        if(coolrc_.G0 != 0) {co_shielding_visser_(&N_co, &N_h2, &out[59]);}

        int at_cmb = 0; double energy = 0, CMB = 2.726 * (1.0 + coolrc_.redshift);
        coolrc_.tdust = s[15];
        cool_func_(&temp, &yn, &dl, &divv, &G_dust, ab, &out[88], &out[60], &at_cmb, &energy);
        out[89] = coolrc_.tdust; at_cmb = 1;
        cool_func_(&CMB, &yn, &dl, &divv, &G_dust, ab, &out[118], &out[90], &at_cmb, &energy);

        /* heating as in calc_dust_temp */
        double dgr = coolrc_.dust_to_gas_ratio, td = std::min(temp, 1.5e3), Rdust = 0, RH2 = 0;
        if(dgr > 1e-8 && temp < 1e5 && chi >= 0) {
            const int i = (temp <= coolr_.tmin) ? 0 : (int)(std::log10(temp) / coolr_.dtlog); const double dt = (temp <= coolr_.tmin) ? 0 : temp - coolr_.temptab[i];
            double ch7 = (coolr_.chtab[i][6] + dt * coolr_.dtchtab[i][6]) * dgr, cl14 = coolr_.cltab[i][13] + dt * coolr_.dtcltab[i][13], F, lo = 1, hi = 1.5e3;
            double light = (std::max(5.8e-24 * chi - 4.68e-31 * std::pow(2.726, 6), 0.0) * yn * (coolrc_.G0_dust / (double)1.7f) + 4.68e-31 * std::pow(CMB, 6) * yn) * dgr;
            dust_balance_(&lo, &F, &temp, &yn, &h, &light, &cl14, &ch7, &Rdust, &RH2); if(F <= 0) {hi = lo;}
            dust_balance_(&hi, &F, &temp, &yn, &h, &light, &cl14, &ch7, &Rdust, &RH2); if(F >= 0) {lo = hi;}
            for(;;) {
                td = 0.5 * (lo + hi); if(td <= lo || td >= hi) {break;}
                dust_balance_(&td, &F, &temp, &yn, &h, &light, &cl14, &ch7, &Rdust, &RH2);
                if(F > 0) {lo = td;} else {hi = td;}}
            dust_balance_(&td, &F, &temp, &yn, &h, &light, &cl14, &ch7, &Rdust, &RH2);}
        out[119] = out[122] = out[123] = out[124] = td; out[120] = Rdust; out[121] = RH2;
        fwrite(out, sizeof(double), NOUT, g);
    }
    return fclose(g) ? 2 : 0;
}
