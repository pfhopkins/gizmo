/* Driver for test_cooling_thick_limit.py: evaluates GIZMO's net cooling rate for one dense, optically thick cell with a given
   column density, in a build without radiative transfer (where the optically-thick limiter of CoolingRate is compiled).
   Linked against the objects of a full GIZMO build (everything except core/main.o).

   usage: driver params.txt < cases          one case per stdin line: nH[cm^-3] T[K] Sigma[g/cm^2]
   output per case: RESULT nH T Sigma tau m_eff
     tau   = the limiter's optical depth, kappa(T) Sigma, with kappa as CoolingRate evaluates it (T <= 1500 K only)
     m_eff = |Q| nH Sigma (1+tau) / (sigma_SB T^4) / m_p: the mass per hydrogen nucleus that the returned rate implies when
             it is the black-body cap of a slab of that column (Q is per nH^2, so Q nH is the rate per H nucleus)
   GIZMO's own stdout chatter is diverted to a temp file. */
#include <mpi.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "declarations/allvars.h"
#include "core/proto.h"

double CoolingRate(double logT, double rho, double n_elec_guess, double *n_elec_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
double convert_temp_to_u(double temp, double rho, int target, double *cv, double *ne, double *nH0, double *nHp, double *nHe0, double *nHep, double *nHepp, double *mu, struct particle_data *pp, struct gas_cell_data *cell);

static struct particle_data pp[1];
static struct gas_cell_data cell[1];

/* a solar-metallicity, fully molecular cell at (nH, T) whose column to infinity (local + tree part) is Sigma */
static void setup_cell(double nH, double T, double Sigma)
{
    const double mass = 1.e-3;
    memset(pp, 0, sizeof(pp)); memset(cell, 0, sizeof(cell));
    pp[0].Type = 0; pp[0].Mass = cell[0].Mass = mass;
    cell[0].Density = nH * PROTONMASS_CGS / HYDROGEN_MASSFRAC / UNIT_DENSITY_IN_CGS;
    for(int j = 0; j < NUM_METAL_SPECIES; j++) {pp[0].Metallicity[j] = All.SolarAbundances[j];}
    pp[0].NumNgb = 32; pp[0].KernelRadius = 2.*cbrt(mass/cell[0].Density);
    pp[0].SigmaEff = Sigma / UNIT_SURFDEN_IN_CGS - cell[0].Density * pp[0].KernelRadius / pp[0].NumNgb;
    pp[0].dt_step = 1; pp[0].TimeBin = 0;
    cell[0].Temperature = T; cell[0].Ne = 1.e-8;
    cell[0].MolecularMassFraction = cell[0].MolecularMassFraction_perNeutralH = 1.;
    const double rho_cgs = cell[0].Density * UNIT_DENSITY_IN_CGS;
    cell[0].InternalEnergy = cell[0].InternalEnergyPred = 1.5 * BOLTZMANN_CGS * T / (2.3 * PROTONMASS_CGS) / UNIT_SPECEGY_IN_CGS; /* placeholder for the first T(u) guess */
    double cv, ne = cell[0].Ne, nH0 = 0, nHp = 0, nHe0, nHep, nHepp, mu, u = 0;
    for(int it = 0; it < 10; it++) {u = convert_temp_to_u(T, rho_cgs, 0, &cv, &ne, &nH0, &nHp, &nHe0, &nHep, &nHepp, &mu, pp, cell); cell[0].Ne = ne;}
    cell[0].InternalEnergy = cell[0].InternalEnergyPred = u / UNIT_SPECEGY_IN_CGS;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    if(argc < 2) {fprintf(stderr, "usage: %s params.txt < cases\n", argv[0]); return 1;}

    /* the subset of begrun() the cooling routines depend on */
    memset(&All, 0, sizeof(All));
    RestartFlag = 0;
    strncpy(ParameterFile, argv[1], sizeof(ParameterFile)-1);
    read_parameter_file(ParameterFile);
    mymalloc_init();
    set_units();
    set_cosmo_factors_for_current_time();
    All.Time = All.TimeBegin;
    All.MinEgySpec = All.MinGasTemp / ((1. / (HYDROGEN_MASSFRAC*0.5 + (1-HYDROGEN_MASSFRAC)/4. + 1./(16.+12.))) * (GAMMA_DEFAULT-1) * U_TO_TEMP_UNITS); /* as begrun.cc under COOL_LOW_TEMPERATURES */
    InitCool();
    All.Timebase_interval = (All.TimeMax - All.TimeBegin) / TIMEBASE;
    {const double sa[11] = {0.0142, 0.27030, 2.53e-3, 7.41e-4, 6.13e-3, 1.34e-3, 7.57e-4, 7.12e-4, 3.31e-4, 6.87e-5, 1.38e-3}; /* solar pattern as init.cc sets it */
     for(int j = 0; j < NUM_METAL_SPECIES; j++) {All.SolarAbundances[j] = (j < 11) ? sa[j] : 0;}}
    All.Time = 0.5 * All.TimeMax;

    fflush(stdout);
    FILE *out = fdopen(dup(fileno(stdout)), "w");
    {FILE *w = tmpfile(); if(!w || dup2(fileno(w), fileno(stdout)) < 0) {fprintf(stderr, "could not divert stdout\n"); return 1;}}

    char line[1024];
    while(fgets(line, sizeof(line), stdin))
    {
        if(line[0] == '#' || line[0] == '\n') {continue;}
        double nH, T, Sigma;
        if(sscanf(line, "%lf %lf %lf", &nH, &T, &Sigma) < 3) {fprintf(stderr, "bad line: %s", line); return 1;}
        setup_cell(nH, T, Sigma);
        const double rho_cgs = cell[0].Density * UNIT_DENSITY_IN_CGS, nHcgs = HYDROGEN_MASSFRAC * rho_cgs / PROTONMASS_CGS;
        double ne = cell[0].Ne, Q = 0;
        for(int it = 0; it < 3; it++) {Q = CoolingRate(log10(T), rho_cgs, ne, &ne, 0, pp, cell);}
        const double S = evaluate_NH_from_GradRho(cell[0].Gradients.Density, pp[0].KernelRadius, cell[0].Density, pp[0].NumNgb, 1, 0, pp) * UNIT_SURFDEN_IN_CGS;
        double kappa = rt_kappa_adaptive_IR_band(0, T, T, 0, 1, pp, cell) / UNIT_SURFDEN_IN_CGS; if(kappa < 0.1) {kappa = 0.1;}
        const double tau = kappa * S, m_eff = fabs(Q) * nHcgs * S * (1. + tau) / (5.67e-5 * T*T*T*T) / PROTONMASS_CGS;
        fprintf(out, "RESULT %.6g %.6g %.6g %.6g %.10g\n", nH, T, S, tau, m_eff);
    }
    MPI_Finalize();
    return 0;
}
