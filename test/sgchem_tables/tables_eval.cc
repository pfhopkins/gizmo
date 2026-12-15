/* Builds the SGCHEM tables and writes them. usage: tables_eval DIRECTORY OUT HELIUM
   DIRECTORY: the three data files; OUT: doubles, the tables in the order printed; HELIUM: He per H nucleus.
   Prints "size N" and one line per table: name, place in the block, number of doubles. Exits with 3 and the reason if a file is refused,
   with 4 if a word next to the block was written. */
#include "../../src/cooling/sgchem/chem_tables.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv)
{
    if(argc != 4) {return 2;}
    const size_t n = chem_tables_size(), guard = 1000; const double mark = -7.25e77;
    std::vector<double> block(n + 2*guard, mark);
    ChemTables T; std::string error;
    const ChemTableInput in = {argv[1], 1, 0.5, atof(argv[3])}; /* deff, phi_pah as in fortran_tables.cc */
    if(chem_tables_build(T, in, block.data() + guard, error)) {printf("refused: %s\n", error.c_str()); return 3;}
    for(size_t i = 0; i < guard; i++) {if(block[i] != mark || block[n + guard + i] != mark) {printf("a word outside the block was written\n"); return 4;}}

    FILE *f = fopen(argv[2], "wb"); if(!f) {return 2;}
    printf("size %zu\n", n);
    const auto put = [&](const char *name, const double *table, size_t count) {
        printf("%s %td %zu\n", name, table - (block.data() + guard), count);
        fwrite(table, sizeof(double), count, f);};
    const size_t ch = (size_t)CHEM_NMD * CHEM_NCHTAB, cl = (size_t)CHEM_NMD * CHEM_NCLTAB, co = (size_t)CHEM_NTCO * CHEM_NCDCO,
                 vib = (size_t)CHEM_NTCO_VIB * CHEM_NCDCO_VIB, energy = (size_t)CHEM_NENERGY * CHEM_NENERGY_X;
    put("temptab", T.temptab, CHEM_NMD); put("chtab", T.chtab[0], ch); put("dtchtab", T.dtchtab[0], ch); put("cltab", T.cltab[0], cl); put("dtcltab", T.dtcltab[0], cl);
    put("crtab", T.crtab, CHEM_NCRTAB); put("crphot", T.crphot, CHEM_NCRPHOT); put("phtab", T.phtab, CHEM_NPHTAB); put("cst", T.cst, CHEM_NCONST);
    put("co_temp", T.co_temp, CHEM_NTCO); put("co_column", T.co_column, CHEM_NCDCO); put("co_L0", T.co_L0, CHEM_NTCO); put("dco_L0", T.dco_L0, CHEM_NTCO);
    put("co_lte", T.co_lte, co); put("co_n05", T.co_n05, co); put("co_alpha", T.co_alpha, co);
    put("dco_lte", T.dco_lte, co); put("dco_n05", T.dco_n05, co); put("dco_alpha", T.dco_alpha, co);
    put("co_vib_temp", T.co_vib_temp, CHEM_NTCO_VIB); put("co_vib_column", T.co_vib_column, CHEM_NCDCO_VIB); put("co_vib_lte", T.co_vib_lte, vib); put("dco_vib_lte", T.dco_vib_lte, vib);
    put("h2_opac_temp", T.h2_opac_temp, CHEM_NH2OP); put("h2_opac_column", T.h2_opac_column, CHEM_NH2OP); put("h2_opac", T.h2_opac, CHEM_NH2OP * CHEM_NH2OP);
    put("metal_cool", T.metal_cool, CHEM_NTMETAL * CHEM_NMETAL); put("he0", T.he0, CHEM_NTHE); put("he1", T.he1, CHEM_NTHE);
    put("chi", T.chi, CHEM_NCHI); put("energy_temp", T.energy_temp, energy); put("energy_gamma", T.energy_gamma, energy); put("h2_heat", T.h2_heat, CHEM_NH2HEAT);
    put("vis_co", T.vis_co, CHEM_NVIS_CO); put("vis_h2", T.vis_h2, CHEM_NVIS_H2); put("vis_factor", T.vis_factor, CHEM_NVIS_CO * CHEM_NVIS_H2);
    return fclose(f) ? 2 : 0;
}
