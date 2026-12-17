/* Driver for test_sgchem_depletion_follows_dust.py: begrun() on a small Stella box, then one gas cell is given solar element ratios at
   several metallicities. For each, one line of mass fractions:
   "DEP Z/Zsun C O Si locked_C locked_O locked_Si dust" (locked = cell metal minus the gas phase the chemistry gets; dust = the cell's
   dust-to-gas mass ratio). */
#include <mpi.h>
#include <cstdio>
#include <cstring>
#include "declarations/allvars.h"
#include "core/proto.h"
#include "galaxy_sf/resolvedism_stellar_tables.h"
#include "declarations/resolvedism_dgr.h"
#include "cooling/sgchem/chem_interface.h"
#include "cooling/sgchem/sgchem_consts.h"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    strcpy(ParameterFile, argv[1]);
    RestartFlag = 0; RestartSnapNum = -1;
    for(int i = 0; i < CPU_PARTS; i++) {All.CPU_Sum[i] = CPU_Step[i] = 0;}
    CPUThisRun = 0; WallclockTime = my_second();
    begrun();
    const double fC = 0.18, fO = 0.44, fSi = 0.05, X_H = 1.0 / (1.0 + 4.0 * ABHE); /* shares of the metals; X_H of the chemistry */
    const int i = 0; /* gas comes first */
    for(double z : {0., 1e-3, 1e-2, 0.1, 0.2, 0.25, 0.3, 1., 3.}) {
        const double Z = z * All.SolarAbundances[0];
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {P[i].Metallicity[k] = 0;}
        P[i].Metallicity[0] = Z;
        P[i].Metallicity[MET_OF(ELEM_C)] = fC * Z; P[i].Metallicity[MET_OF(ELEM_O)] = fO * Z; P[i].Metallicity[MET_OF(ELEM_Si)] = fSi * Z;
        P[i].Metallicity[MET_OF(ELEM_He)] = 0.27; P[i].Metallicity[MET_OF(ELEM_H)] = 1 - 0.27 - Z;
        CellP[i].Temp = 100; /* below the sputtering gate of the dust-to-gas ratio */
        struct ChemInputs in; memset(&in, 0, sizeof(in));
        chem_fill_gas_abundances(i, &in);
        printf("DEP %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", z, fC * Z, fO * Z, fSi * Z, fC * Z - in.abundc * 12.0 * X_H,
               fO * Z - in.abundo * 16.0 * X_H, fSi * Z - in.abundsi * 28.0 * X_H, resolvedism_cell_DGR_solar(i) * RESOLVEDISM_DGR_MW_ABS);
    }
    fflush(stdout);
    MPI_Finalize();
    return 0;
}
