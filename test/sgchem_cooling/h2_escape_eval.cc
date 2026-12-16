/* Prints the escaping share of the H2 line cooling at pairs of temperature [K] and column density per velocity.
   usage: h2_escape_eval DIRECTORY TEMP N [TEMP N ...]. The temperature grid is read from a copy that ends with NaN: a read past its end shows. */
#include "../../src/cooling/sgchem/chem_tables.h"
#include "../../src/cooling/sgchem/chem_cooling.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv)
{
    if(argc < 4 || argc % 2) {return 2;}
    std::vector<double> block(chem_tables_size()); ChemTables T; std::string error;
    const ChemTableInput in = {argv[1], 1, 0.5, 0.1};
    if(chem_tables_build(T, in, block.data(), error)) {printf("refused: %s\n", error.c_str()); return 3;}
    std::vector<double> grid(T.h2_opac_temp, T.h2_opac_temp + CHEM_NH2OP);
    grid.push_back(NAN);
    T.h2_opac_temp = grid.data();
    for(int k = 2; k + 1 < argc; k += 2) {printf("%.17g\n", chem_h2_escape(T, atof(argv[k]), atof(argv[k+1])));}
    return 0;
}
