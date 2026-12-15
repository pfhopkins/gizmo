/* Evaluates every generated SGCHEM rate coefficient. usage: rates_eval TEMPERATURES OUT HELIUM
   TEMPERATURES: doubles [K]; OUT: doubles, one row per temperature, the coefficients in registry order; HELIUM: He per H nucleus.
   Prints one line per coefficient: name, table, number in the table, 1 if defined at the table temperatures only. */
#include "../../src/cooling/sgchem/rates_gen.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

struct RateEntry {const char *name, *table; int number; double (*rate)(double, const ChemGlobals &); int grid_only;};
static const RateEntry registry[] = {
#include "../../src/cooling/sgchem/rates_registry.inc"
};

int main(int argc, char **argv)
{
    if(argc != 4) {return 2;}
    std::vector<double> T; double t;
    FILE *f = fopen(argv[1], "rb"); if(!f) {return 2;}
    while(fread(&t, sizeof t, 1, f) == 1) {T.push_back(t);}
    fclose(f);
    ChemGlobals g = ChemGlobals();
    g.deff = 1; g.phi_pah = 0.5; g.abhe = atof(argv[3]); /* as in fortran_tables.cc */
    g.tmin = 1; g.dtlog = 8.0 / 9999;
    f = fopen(argv[2], "wb"); if(!f) {return 2;}
    for(double temp : T) {for(const RateEntry &r : registry) {const double v = r.rate(temp, g); fwrite(&v, sizeof v, 1, f);}}
    fclose(f);
    for(const RateEntry &r : registry) {printf("%s %s %d %d\n", r.name, r.table, r.number, r.grid_only);}
    return 0;
}
