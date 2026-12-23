/* SGChem chemistry: compiles the headers of this directory inside the code and checks that they agree with the code's own sizes; with network 5
   (SGCHEM_ACTS_ON_GAS) the start-up: tables and the state of every cell. Origin and terms: NOTICE in this directory. */
#include "../../GIZMO_config.h"
#include "../../declarations/precompiler_logic.h"
#ifdef SGCHEM_ACTS_ON_GAS
#include <string>
#include <vector>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"
#endif
#include "sgchem_network.h"
#include "chem_thermal.h"
#include "chem_photo.h"
#include "chem_cooling.h"
#include "chem_bdf.h"
#if (CHEMISTRYNETWORK == 5)
#include "chem_solve.h"
#endif

#ifdef SGCHEM
#ifndef SGCHEM_ACTS_ON_GAS
#warning "SGCHEM: network 17 is a library only so far; nothing calls it and gas still cools with the default network"
#endif
static_assert(SGCHEM_NUM_TRACKED_SPECIES == TRAC_NUM, "SGCHEM_NUM_TRACKED_SPECIES (precompiler_logic.h) must equal TRAC_NUM (sgchem_consts.h)");
static_assert(NUM_LIVE_SPECIES_FOR_COOLTABLES == 10, "SGCHEM takes its carbon, oxygen and silicon from the 10 element slots");
#endif

#ifdef SGCHEM_ACTS_ON_GAS
#include "chem_tables.h"
#include "sgchem_gas.h"

static std::vector<double> sgchem_table_memory; /* every rank builds its own copy, about 60 MB */
static ChemTables sgchem_table_set;
const ChemTables *sgchem_tables(void) {return &sgchem_table_set;}

/* the tables, once per run (begrun, every start flag) */
void sgchem_init(void)
{
    if(All.ComovingIntegrationOn) {
        if(ThisTask == 0) {printf("SGCHEM: the UV background does not reach the chemistry yet, so comoving runs are refused\n");}
        endrun(78001); return;}
    std::string error; ChemTableInput in = {All.SGChemTablesPath, 1, 0.5, ABHE}; /* deff and phi_pah as in sgchem_fill_cell */
    sgchem_table_memory.assign(chem_tables_size(), 0);
    if(chem_tables_build(sgchem_table_set, in, sgchem_table_memory.data(), error)) {
        printf("SGCHEM: task %d cannot build the tables from SGChemTablesPath '%s': %s\n", ThisTask, All.SGChemTablesPath, error.c_str());
        endrun(78002); return;}
    if(ThisTask == 0) {printf("SGCHEM: network 5 acts on the gas; tables from %s, G0 %g, cosmic-ray rate %g s^-1, dust-to-gas ratio %g of the Milky Way at Z = %g\n",
                              All.SGChemTablesPath, All.SGChemG0, All.SGChemCosmicRayIonRate, All.SGChemDustToGasRatio, All.SolarAbundances[0]);}
}

/* cell i at start-up, before any solve (begrun, start flags other than 1): a fresh start begins atomic with x(H+) = 1e-4, no H2 and CO and
   dust at 10 K; a snapshot brings its species. Fills the cache from them and the cell's energy */
void sgchem_start_cell(int i)
{
    int k;
    if(RestartFlag == 0) {for(k = 0; k < TRAC_NUM; k++) {CellP[i].TracAbund[k] = 0;} CellP[i].TracAbund[IHP] = 1e-4; CellP[i].Dust_Temperature = 10;}
    if(!(CellP[i].Dust_Temperature > 0)) {CellP[i].Dust_Temperature = 10;}
    const SGChemRun run = sgchem_run_now(); ChemCell c; sgchem_fill_cell(c, run, P, CellP, i);
    double ab[TRAC_NUM]; for(k = 0; k < TRAC_NUM; k++) {ab[k] = CellP[i].TracAbund[k];}
    sgchem_clamp_pools(ab, c);
    const double u = DMAX(CellP[i].InternalEnergy, All.MinEgySpec);
    sgchem_store(CellP, i, c, ab, u * CellP[i].Density * run.density_cgs * run.specegy_cgs, u, run.u_to_temp);
}
#endif
