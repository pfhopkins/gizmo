/* Evolves single cells with the chemistry of SGCHEM network 5 (src/cooling/sgchem/chem_solve.h), without the rest of GIZMO.
   usage: one_zone DIRECTORY_OF_DATA_FILES < cells. One line per cell:
     n_H[cm^-3] T[K] metallicity dust-to-gas G0 cosmic_ray_rate[s^-1] x(H2) x(H+) x(CO) count t1 .. t_count[s]   (metallicity, dust and G0: solar neighbourhood = 1 and 1.7)
   prints for every time: cell time T energy[erg cm^-3] x(H2) x(H+) x(CO) net_cooling[erg cm^-3 s^-1] x(C) x(O) x(e) photodissociation_rate_of_CO[s^-1] code substeps */
#include <cstdio>
#include <vector>
#include "../../src/cooling/sgchem/chem_tables.h"
#include "../../src/cooling/sgchem/chem_solve.h"

int main(int argc, char **argv)
{
    if(argc != 2) {return 2;}
    ChemTables T; std::vector<double> memory(chem_tables_size()); std::string error;
    ChemTableInput input = {argv[1], 1, 0.5, ABHE};
    if(chem_tables_build(T, input, memory.data(), error)) {std::fprintf(stderr, "%s\n", error.c_str()); return 1;}

    double n, temp, Z, dust, G0, cr, ab[TRAC_NUM]; int count;
    for(int cell = 0; std::scanf("%lf %lf %lf %lf %lf %lf %lf %lf %lf %d", &n, &temp, &Z, &dust, &G0, &cr, &ab[IH2], &ab[IHP], &ab[ICO], &count) == 10; cell++) {
        ChemCell c = {};
        c.tab = &T; c.yn = n; c.dl = 3.0857e18; c.divv = 1e-15; c.abhe = ABHE;
        c.abundc = 1.4e-4 * Z; c.abundo = 3.2e-4 * Z; c.abundsi = 1.5e-5 * Z;
        c.G0 = c.G0_LW = c.G0_dust = G0; c.dust_to_gas_ratio = dust; c.cosmic_ray_ion_rate = cr; c.tdust = 10;
        c.deff = 1; c.phi_pah = 0.5; c.h2_form_ex = 0.84; c.h2_form_kin = 0.12; c.f_rsc = 1; c.AV_conversion_factor = 5.348e-22;
        double energy = 1.5 * CHEM_KBOLTZ * temp * n * (1 + c.abhe - ab[IH2] + sgchem_electrons(ab, c)), t = 0, next;
        for(int i = 0; i < count; i++) {
            if(std::scanf("%lf", &next) != 1) {return 2;}
            c.st = ChemStats();
            const int code = chem_solve(c, next - t, ab, &energy);
            t = next;
            double now = NAN, gamma, cooling = -c.heat_unlisted; int k;
            chem_temperature(T, ab[IH2], c.abhe, energy / ((1 + c.abhe - ab[IH2] + sgchem_electrons(ab, c)) * n * CHEM_KBOLTZ), &now, &gamma);
            for(k = 0; k < CHEM_NRATES; k++) {cooling += c.lambda[k];}
            for(k = 0; k < CHEM_NRATES_CHEM; k++) {cooling += c.lambda_chem[k];}
            std::printf("%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %d %ld\n", cell, t, now, energy, ab[IH2], ab[IHP], ab[ICO], cooling,
                        c.abundc, c.abundo, sgchem_electrons(ab, c), c.phrates[9], code, c.st.substeps);}}
    return 0;
}
