/* Evaluates temperature, photochemical rates, cooling and dust temperature of SGCHEM for a list of states.
   usage: cooling_eval DIRECTORY STATES OUT HELIUM. DIRECTORY: the data files of the tables; STATES, OUT: doubles, NIN and NOUT per state
   in the order of test_sgchem_cooling.py. Prints the number of refused states and of dust temperatures that needed the bisection. */
#include "../../src/cooling/sgchem/chem_tables.h"
#include "../../src/cooling/sgchem/chem_thermal.h"
#include "../../src/cooling/sgchem/chem_photo.h"
#include "../../src/cooling/sgchem/chem_cooling.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

enum {NIN = 38, NOUT = 126};

/* columns that the tables leave empty become NaN: a coefficient outside the generated list cannot be read unnoticed */
template<int N> static void poison(const double (*table)[N])
{
    double (*t)[N] = (double (*)[N])table;
    for(int k = 0; k < N; k++) {
        bool empty = true;
        for(int i = 0; i < CHEM_NMD && empty; i++) {empty = t[i][k] == 0;}
        for(int i = 0; i < CHEM_NMD && empty; i++) {t[i][k] = NAN;}}
}

int main(int argc, char **argv)
{
    if(argc != 5) {return 2;}
    std::vector<double> block(chem_tables_size()); ChemTables T; std::string error;
    const ChemTableInput in = {argv[1], 1, 0.5, atof(argv[4])};
    if(chem_tables_build(T, in, block.data(), error)) {printf("refused: %s\n", error.c_str()); return 3;}
    poison(T.cltab); poison(T.chtab);
    for(int k = 0; k < CHEM_NPHTAB; k++) {((double *)T.phtab)[k] = (k + 1) * 1e-12;} /* most of the real ones are 0 */

    FILE *f = fopen(argv[2], "rb"), *g = fopen(argv[3], "wb"); if(!f || !g) {return 2;}
    double s[NIN]; long refused = 0, bisections = 0;
    while(fread(s, sizeof(double), NIN, f) == NIN) {
        double out[NOUT] = {0}; ChemCell c = {}; int k;
        c.tab = &T; c.abhe = in.abhe; c.deff = 1; c.phi_pah = 0.5; c.h2_form_ex = 0.84; c.h2_form_kin = 0.12; c.f_rsc = 1; c.AV_conversion_factor = 5.348e-22;
        const double temp = s[0];
        c.yn = s[1]; c.dl = s[2]; c.divv = s[3]; c.redshift = s[4]; c.abundc = s[5]; c.abundo = s[6]; c.abundsi = s[7]; c.abundD = s[8];
        c.G0 = s[9]; c.G0_LW = s[10]; c.G0_dust = s[11]; c.AV_ext = s[12]; c.dust_to_gas_ratio = s[13]; c.cosmic_ray_ion_rate = s[14]; c.tdust = s[15];
        const ChemCoolants x = {s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26], s[27]};
        for(k = 0; k < CHEM_NMETAL; k++) {c.metals[k] = s[28+k];}

        chem_temperature(T, x.h2, c.abhe, s[37], &out[0], &out[1]);
        out[2] = chem_h2_heat_share(T, temp, c.yn, x.h2);
        chem_photo_rates(c, x.h2, x.co);
        for(k = 0; k < CHEM_NPHTAB; k++) {out[3+k] = c.phrates[k];}
        out[57] = c.G_dust; out[58] = c.chi_isrf; out[59] = c.fshield_CO;
        const int bad = chem_cooling(c, x, temp, c.dl, 0, &out[60], &out[88]);
        out[89] = c.tdust;
        if(!bad) {chem_cooling(c, x, 2.726 * (1.0 + c.redshift), c.dl, 1, &out[90], &out[118]);}
        out[125] = bad; refused += bad != 0;
        const double start[3] = {s[15], 1500, 0}; double Rdust, RH2;
        for(k = 2; k >= 0; k--) {
            c.tdust = start[k]; c.dust_iter_failed = 0;
            chem_dust_temperature(c, temp, x.h, &Rdust, &RH2);
            bisections += c.dust_iter_failed; out[122+k] = c.tdust;}
        out[119] = c.tdust; out[120] = Rdust; out[121] = RH2;
        fwrite(out, sizeof(double), NOUT, g);
    }
    printf("refused %ld bisections %ld\n", refused, bisections);
    return fclose(g) ? 2 : 0;
}
