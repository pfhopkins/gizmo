/* Runs the table set-up of the SGChem Fortran at the pinned version and writes its tables. usage: fortran_tables OUT
   The Fortran opens its data files in gizmo/cooling/sgchem/ below the working directory. Prints one line per table: name, number of doubles. */
#include <cstdio>
#include <cstdlib>

enum {NMD = 10000, NCH = 173, NCL = 76, NTCO = 1996, NCO = 46, NTVIB = 3901, NVIB = 61, NOP = 101, NMETAL = 352, NENERGY = 1050000};

extern "C" {
extern struct {
    double temptab[NMD], cltab[NMD*NCL], chtab[NMD*NCH], dtcltab[NMD*NCL], dtchtab[NMD*NCH], crtab[13], crphot[12], phtab[54], cst[91];
    double dtlog, tmax, tmin, deff, f_rsc, phi_pah, AV_conversion_factor, AV_ext, h2_form_ex, h2_form_kin;
    double metals[9*NMETAL], HeI[51], HeII[51], dm_density;
} coolr_;
extern struct {
    double temp[NTCO], column[NCO], L0[NTCO], dL0[NTCO], lte[NTCO*NCO], n05[NTCO*NCO], alp[NTCO*NCO], dlte[NTCO*NCO], dn05[NTCO*NCO], dalp[NTCO*NCO];
    double vib_temp[NTVIB], vib_column[NVIB], vib_lte[NTVIB*NVIB], dvib_lte[NTVIB*NVIB];
} co_data_;
extern struct {double temp[NOP], column[NOP], opac[NOP*NOP];} h2_opac_data_;
extern struct {double temp[NENERGY], gamma[NENERGY], eh2[50000];} gamma_data_;
extern struct {int iphoto, iflag_mn, iflag_ad, iflag_atom, iflag_3bh2a, iflag_3bh2b, iflag_h3pra;} cooli_;
extern struct {double tdust, abundc, abundo, abundsi, abundD, abundM, abundN, G0, G0_LW, G0_dust, dust_to_gas_ratio, cosmic_ray_ion_rate;} coolrc_;
extern struct {double abhe, X_H_chem;} chem_comp_;
void coolinmo_(void); void cheminmo_(void); void load_h2_table_(void); void init_temperature_lookup_(void);
void header_tables_(double *chi, double *heat, double *co, double *h2, double *factor); /* written by test_sgchem_tables.py */
void sgchem_fatal_(int *code) {fprintf(stderr, "the Fortran stopped with code %d\n", *code); exit(3);}
}

static FILE *out;
template<int N> static void put(const char *name, const double (&table)[N]) {printf("%s %d\n", name, N); fwrite(table, sizeof(double), N, out);}

int main(int argc, char **argv)
{
    if(argc != 2 || !(out = fopen(argv[1], "wb"))) {return 2;}
    /* options as in test/sgchem_rates */
    cooli_.iflag_mn = 4; cooli_.iflag_ad = 6; cooli_.iflag_atom = 2; cooli_.iflag_3bh2a = 5; cooli_.iflag_3bh2b = 4; cooli_.iflag_h3pra = 1;
    coolr_.deff = 1; coolr_.phi_pah = 0.5; coolrc_.dust_to_gas_ratio = 1; coolrc_.cosmic_ray_ion_rate = 1;
    coolinmo_(); cheminmo_(); load_h2_table_(); init_temperature_lookup_();
    static double chi[200], heat[1914], co[47], h2[42], factor[1974];
    header_tables_(chi, heat, co, h2, factor);
    put("temptab", coolr_.temptab); put("chtab", coolr_.chtab); put("dtchtab", coolr_.dtchtab); put("cltab", coolr_.cltab); put("dtcltab", coolr_.dtcltab);
    put("crtab", coolr_.crtab); put("phtab", coolr_.phtab); put("cst", coolr_.cst); put("metal_cool", coolr_.metals); put("he0", coolr_.HeI); put("he1", coolr_.HeII);
    put("co_temp", co_data_.temp); put("co_column", co_data_.column); put("co_L0", co_data_.L0); put("dco_L0", co_data_.dL0);
    put("co_lte", co_data_.lte); put("co_n05", co_data_.n05); put("co_alpha", co_data_.alp); put("dco_lte", co_data_.dlte); put("dco_n05", co_data_.dn05);
    put("dco_alpha", co_data_.dalp);
    put("co_vib_temp", co_data_.vib_temp); put("co_vib_column", co_data_.vib_column); put("co_vib_lte", co_data_.vib_lte); put("dco_vib_lte", co_data_.dvib_lte);
    put("h2_opac_temp", h2_opac_data_.temp); put("h2_opac_column", h2_opac_data_.column); put("h2_opac", h2_opac_data_.opac);
    put("energy_temp", gamma_data_.temp); put("energy_gamma", gamma_data_.gamma);
    put("chi", chi); put("h2_heat", heat); put("vis_co", co); put("vis_h2", h2); put("vis_factor", factor);
    printf("helium 1\n"); fwrite(&chem_comp_.abhe, sizeof(double), 1, out);
    return fclose(out) ? 2 : 0;
}
