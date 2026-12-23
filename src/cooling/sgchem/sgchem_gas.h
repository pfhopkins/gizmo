/* SGChem chemistry in the gas: one cell of the code over one cooling step with network 5 (SGCHEM_ACTS_ON_GAS). Origin and terms: NOTICE
   in this directory. The cell is optically thin: a uniform far-UV field and cosmic-ray rate from the parameter file, no columns (shielding
   comes with the columns of the tree). Include after allvars.h. sgchem_cell_step reads the cell and what it is handed (SGChemRun) and writes
   only cell i; the build still calls it from the host loop (COOLING_SOLVE_IN_HOST_LIBRARY in cooling.cc): the tables are in host memory. */
#ifndef SGCHEM_GAS_H
#define SGCHEM_GAS_H
#ifdef SGCHEM_ACTS_ON_GAS
#include "chem_solve.h"

const ChemTables *sgchem_tables(void); /* sgchem.cc: built at start-up */

/* shares of C, O and Si locked in grains at the Milky Way dust-to-gas ratio, and the largest share */
#define SGCHEM_DEPL_C   0.50
#define SGCHEM_DEPL_O   0.217
#define SGCHEM_DEPL_SI  0.82
#define SGCHEM_DEPL_MAX 0.9

/* dust-to-gas ratio over the linear law in Z, both 1 at solar metallicity: Remy-Ruyer et al. 2014 (Table 1, X_CO,Z broken power law),
   log(G/D) = 2.21 + (8.69 - x) above x = 12 + log(O/H) = 8.10, 0.96 + 3.10 (8.69 - x) below, with x = 8.69 + log10(Z/Zsun) */
KOKKOS_INLINE_FUNCTION double sgchem_dust_below_linear(double z)
{
    if(!(z > 0)) {return 1;}
    const double dx = -log10(z);
    if(8.69 - dx > 8.10) {return 1;}
    return pow(10.0, (2.21 + dx) - (0.96 + 3.10 * dx));
}

/* what every cell's solve reads of the run, taken on the host (sgchem_run_now) */
struct SGChemRun {
    const ChemTables *tab;
    double z_sun, dust_to_gas, G0, zeta;    /* solar metallicity; parameters SGChemDustToGasRatio, SGChemG0, SGChemCosmicRayIonRate */
    double density_cgs, divv_cgs, time_cgs; /* code density, velocity divergence and time to physical cgs */
    double specegy_cgs, u_to_temp;          /* code specific energy to cgs; and to temperature, over mu (gamma - 1) */
};

/* the chemistry's view of cell i: hydrogen nuclei, gas-phase elements, dust, radiation, cosmic rays and the options of SGChem */
KOKKOS_INLINE_FUNCTION void sgchem_fill_cell(ChemCell &c, const SGChemRun &run, const struct particle_data *pp, const struct gas_cell_data *cell, int i)
{
    const MyFloat *Z = pp[i].Metallicity;
    const double x_h = 1 / (1 + 4 * ABHE), z = DMAX(Z[0], 0) / run.z_sun, dust = sgchem_dust_below_linear(z);
    c = ChemCell(); c.tab = run.tab;
    c.yn = cell[i].Density * run.density_cgs * x_h / PROTONMASS_CGS;
    c.divv = pp[i].Particle_DivVel * run.divv_cgs;
    c.abhe = ABHE;
    /* the metals in grains are the dust: below the linear law their share falls with the dust-to-gas ratio */
    const double locked = DMAX(run.dust_to_gas, 0) * dust;
    c.abundc  = (1 - DMIN(SGCHEM_DEPL_C  * locked, SGCHEM_DEPL_MAX)) * DMAX(Z[2], 0) / 12 / x_h;
    c.abundo  = (1 - DMIN(SGCHEM_DEPL_O  * locked, SGCHEM_DEPL_MAX)) * DMAX(Z[4], 0) / 16 / x_h;
    c.abundsi = (1 - DMIN(SGCHEM_DEPL_SI * locked, SGCHEM_DEPL_MAX)) * DMAX(Z[7], 0) / 28 / x_h;
    for(int k = 0; k < CHEM_NMETAL; k++) {c.metals[k] = DMAX(Z[2 + k], 0);} /* C N O Ne Mg Si S Ca Fe: slots 2 to 10 */
    c.dust_to_gas_ratio = DMIN(DMAX(run.dust_to_gas, 0) * z * dust, 10);
    c.G0 = c.G0_LW = c.G0_dust = run.G0;
    c.cosmic_ray_ion_rate = run.zeta;
    c.deff = 1; c.phi_pah = 0.5; c.h2_form_ex = 0.84; c.h2_form_kin = 0.12; c.f_rsc = 1; c.AV_conversion_factor = 5.348e-22;
    c.tdust = (cell[i].Dust_Temperature > 0) ? cell[i].Dust_Temperature : 10;
}

/* hands the state to the cell's cache: the temperature of the chemistry's equation of state as mean molecular weight at the cell's gamma,
   electrons, atomic H, H+ and the share of the hydrogen mass in H2. energy: [erg cm^-3] of the specific energy u [code units] */
KOKKOS_INLINE_FUNCTION void sgchem_store(struct gas_cell_data *cell, int i, const ChemCell &c, const double *ab, double energy, double u, double u_to_temp)
{
    const double e = sgchem_electrons(ab, c); double temp, gamma_chem;
    chem_temperature(*c.tab, ab[IH2], c.abhe, energy / ((1 + c.abhe - ab[IH2] + e) * c.yn * CHEM_KBOLTZ), &temp, &gamma_chem);
    const double gamma = cell[i].gamma_eos_value(), mu = (u > 0) ? temp / ((gamma - 1) * u_to_temp * u) : cell[i].MeanMolecularWeight;
    cell[i].store_solved_chemistry(u, mu, gamma, e, DMAX(0, 1 - 2 * ab[IH2] - ab[IHP]), ab[IHP], DMIN(1, 2 * ab[IH2]));
}

/* evolves cell i from specific energy u over dt [code units, physical]: species, dust temperature and cache of the cell. Returns the new u,
   or u after a failed solve, with the cell unchanged (*code: CHEM_OK or the solver's code) */
KOKKOS_INLINE_FUNCTION double sgchem_cell_step(const SGChemRun &run, struct particle_data *pp, struct gas_cell_data *cell, int i, double u, double dt, int *code)
{
    ChemCell c; sgchem_fill_cell(c, run, pp, cell, i);
    const double to_cgs = cell[i].Density * run.density_cgs * run.specegy_cgs; /* specific energy [code] to energy density [erg cm^-3] */
    double ab[TRAC_NUM], energy = u * to_cgs; int k;
    for(k = 0; k < TRAC_NUM; k++) {ab[k] = cell[i].TracAbund[k];}
    sgchem_clamp_pools(ab, c); /* enrichment and mixing since the last solve */
    /* photoionised cells: a branch here holds them ionised at the ionised temperature, without a solve (with the photoionisation of the cells) */
    *code = chem_solve(c, dt * run.time_cgs, ab, &energy);
    if(*code != CHEM_OK) {return u;}
    for(k = 0; k < TRAC_NUM; k++) {cell[i].TracAbund[k] = ab[k];}
    cell[i].Dust_Temperature = c.tdust;
    sgchem_store(cell, i, c, ab, energy, energy / to_cgs, run.u_to_temp);
    return energy / to_cgs;
}

/* host */
inline SGChemRun sgchem_run_now(void)
{
    SGChemRun r; r.tab = sgchem_tables(); r.z_sun = All.SolarAbundances[0];
    r.dust_to_gas = All.SGChemDustToGasRatio; r.G0 = All.SGChemG0; r.zeta = All.SGChemCosmicRayIonRate;
    r.density_cgs = All.cf_a3inv * UNIT_DENSITY_IN_CGS; r.divv_cgs = All.cf_a2inv * UNIT_VEL_IN_CGS / UNIT_LENGTH_IN_CGS; r.time_cgs = UNIT_TIME_IN_CGS;
    r.specegy_cgs = UNIT_SPECEGY_IN_CGS; r.u_to_temp = U_TO_TEMP_UNITS;
    return r;
}

/* DoCooling with SGCHEM: unsplit, half the hydro heating before the solve and a corrected half after, as for grackle. Host: a failed solve
   stops the run. Returns the new u; *ne_eval: electrons per hydrogen nucleus */
inline double sgchem_docooling(struct particle_data *pp, struct gas_cell_data *cell, int i, double u_old, double dt, double *ne_eval)
{
    double u, du = 0; int code = CHEM_OK;
#ifndef COOLING_OPERATOR_SPLIT
    if(cell[i].CoolingIsOperatorSplitThisTimestep == 0) {du = dt * cell[i].DtInternalEnergy / ((UNIT_SPECEGY_IN_CGS / UNIT_TIME_IN_CGS) * (PROTONMASS_CGS / HYDROGEN_MASSFRAC)); u_old += 0.5 * du;}
#endif
    u = sgchem_cell_step(sgchem_run_now(), pp, cell, i, u_old, dt, &code);
    if(code != CHEM_OK) {printf("SGCHEM: the chemistry of cell ID=%llu failed with code %d; the run stops\n", (unsigned long long) pp[i].ID, code); endrun(78100 + code);}
    if(du != 0) {double r = u / u_old; if(r > 1) {r = 1 / r;} if(fabs(r - 1) > 1.e-4) {r = (r - 1) / log(r);} r = DMAX(0, DMIN(r, 1)); du *= 0.5 * r; if(du < -0.5 * u) {du = -0.5 * u;} u += du;}
    if(ne_eval) {*ne_eval = cell[i].Ne;}
    return DMAX(u, All.MinEgySpec);
}

#endif
#endif
