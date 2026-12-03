/* Driver for test_cooling_self_absorption.py: CoolingRate's net rate for one cell state at several cell sizes.

   Linked against the objects of a full GIZMO build (everything except core/main.o). The cell holds gas, dust and the IR
   band at one temperature T, so the gas-dust coupling and the IR exchange through the gas opacity vanish, the gas's line
   emission nearly does (its background is the band plus the CMB), and the net rate is the heating by cosmic rays and
   (with a photoelectric band) photoelectric absorption.

   Input, one case per line on stdin ('#' comments ignored):
     id nH T Zsol G0 fH2 dx
       nH [cm^-3], T [K], Zsol metallicity [solar], G0 photoelectric band [Habing], fH2 molecular mass fraction,
       dx cell size [pc] (the cell mass is rho dx^3)
   Output, one line per case on stdout:
     id nH T G0 dx tau_self Q
   tau_self = (gas IR opacity at T) x rho dx/2, the self-absorption depth the cooling function computes; Q is the net
   heating rate CoolingRate returns [erg s^-1 cm^3]. GIZMO's own stdout chatter is diverted to a temp file. */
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

static double u_of_T(double T, double rho_cgs) /* u [code] at T, iterating the ionization state; leaves cell.Ne set */
{
    double cv, ne = cell[0].Ne, nH0, nHp, nHe0, nHep, nHepp, mu, u = 0;
    for(int it = 0; it < 30; it++) {u = convert_temp_to_u(T, rho_cgs, 0, &cv, &ne, &nH0, &nHp, &nHe0, &nHep, &nHepp, &mu, pp, cell); cell[0].Ne = ne;}
#ifdef RT_CHEM_PHOTOION
    cell[0].HI = nH0; cell[0].HII = nHp;
#endif
    return u / UNIT_SPECEGY_IN_CGS;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    if(argc < 2) {fprintf(stderr, "usage: %s params.txt < cases\n", argv[0]); return 1;}
    memset(&All, 0, sizeof(All));
    RestartFlag = 0;
    strncpy(ParameterFile, argv[1], sizeof(ParameterFile)-1);
    read_parameter_file(ParameterFile);
    mymalloc_init();
    set_units();
    set_cosmo_factors_for_current_time();
    All.Time = All.TimeBegin;
    InitCool();
#ifdef RT_CHEM_PHOTOION
    rt_get_sigma();
#endif
    All.Timebase_interval = (All.TimeMax - All.TimeBegin) / TIMEBASE;
    {const double sa[11] = {0.0142, 0.27030, 2.53e-3, 7.41e-4, 6.13e-3, 1.34e-3, 7.57e-4, 7.12e-4, 3.31e-4, 6.87e-5, 1.38e-3};
     for(int j = 0; j < NUM_METAL_SPECIES; j++) {All.SolarAbundances[j] = (j < 11) ? sa[j] : 0;}}
    All.Time = 0.5 * All.TimeMax; /* mid-run: rt_ir_lambdadust special-cases All.Time==0 */
    fflush(stdout);
    FILE *out = fdopen(dup(fileno(stdout)), "w");
    {FILE *w = tmpfile(); if(!w || dup2(fileno(w), fileno(stdout)) < 0) {fprintf(stderr, "could not divert stdout\n"); return 1;}}
    char line[4096];
    while(fgets(line, sizeof(line), stdin))
    {
        if(line[0] == '#' || line[0] == '\n') {continue;}
        int id; double nH, T, Zsol, G0, fH2, dx;
        if(sscanf(line, "%d %lf %lf %lf %lf %lf %lf", &id, &nH, &T, &Zsol, &G0, &fH2, &dx) < 7) {fprintf(stderr, "bad line: %s", line); return 1;}
        memset(pp, 0, sizeof(pp)); memset(cell, 0, sizeof(cell));
        double rho_cgs = nH * PROTONMASS_CGS / HYDROGEN_MASSFRAC, rho = rho_cgs / UNIT_DENSITY_IN_CGS, mass = rho * dx * dx * dx;
        pp[0].Type = 0; pp[0].Mass = cell[0].Mass = mass; cell[0].Density = rho;
        pp[0].NumNgb = cbrt(32.); pp[0].KernelRadius = dx * pp[0].NumNgb / 1.61199; /* Get_Particle_Size() = dx */
        for(int j = 0; j < NUM_METAL_SPECIES; j++) {pp[0].Metallicity[j] = (j < 11) ? Zsol * All.SolarAbundances[j] : 0;}
        if(NUM_METAL_SPECIES > 1) {pp[0].Metallicity[1] = (1. - HYDROGEN_MASSFRAC) + (All.SolarAbundances[1] - (1. - HYDROGEN_MASSFRAC)) * Zsol;}
        integertime ti = (integertime)(1.e-6 * All.TimeMax / All.Timebase_interval); if(ti < 1) {ti = 1;}
        pp[0].dt_step = ti; {int b = 0; while(((integertime)1 << (b+1)) <= ti && b < TIMEBINS-1) {b++;} pp[0].TimeBin = b;}
        cell[0].Temperature = T; cell[0].Ne = 1.e-8;
#ifdef RT_CHEM_PHOTOION
        cell[0].HII = 0; cell[0].HI = 1;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
        cell[0].MolecularMassFraction = cell[0].MolecularMassFraction_perNeutralH = fH2;
#endif
        const double vol = mass / rho;
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {cell[0].Rad_E_gamma[k] = MIN_REAL_NUMBER; cell[0].Lambda_RadiativeCooling_toRHDBins[k] = 0; cell[0].Rad_Je[k] = 0; cell[0].Dt_Rad_E_gamma[k] = 0;}
        cell[0].Rad_E_gamma[RT_FREQ_BIN_INFRARED] = (4.*5.67e-5/C_LIGHT_CGS) * pow(T, 4) / UNIT_PRESSURE_IN_CGS * vol; /* blackbody at T, with the code's constant */
        cell[0].Radiation_Temperature = cell[0].Dust_Temperature = T;
#ifdef RT_PHOTOELECTRIC
        cell[0].Rad_E_gamma[RT_FREQ_BIN_PHOTOELECTRIC] += G0 * 5.29e-14 / UNIT_PRESSURE_IN_CGS * vol;
#endif
        for(int k = 0; k < N_RT_FREQ_BINS; k++) {cell[0].Rad_E_gamma_Pred[k] = cell[0].Rad_E_gamma[k];}
        cell[0].InternalEnergy = cell[0].InternalEnergyPred = 1.5 * BOLTZMANN_CGS * T / (2. * PROTONMASS_CGS) / UNIT_SPECEGY_IN_CGS; /* finite first guess */
        cell[0].InternalEnergy = cell[0].InternalEnergyPred = u_of_T(T, rho_cgs);
        double ne = cell[0].Ne;
        for(int it = 0; it < 3; it++) {
            CoolingRate(log10(T), rho_cgs, ne, &ne, 0, pp, cell); cell[0].Ne = ne;
            cell[0].Radiation_Temperature = cell[0].Dust_Temperature = T;
            cell[0].InternalEnergy = cell[0].InternalEnergyPred = u_of_T(T, rho_cgs);
        }
        double tau = rt_kappa_adaptive_IR_band(0, T, T, -1, -1, pp, cell) * 0.5 * rho * pp[0].Get_Particle_Size();
        double Q = CoolingRate(log10(T), rho_cgs, ne, &ne, 0, pp, cell);
        fprintf(out, "%d %g %g %g %g %.6e %.10e\n", id, nH, T, G0, dx, tau, Q);
    }
    fflush(out);
    MPI_Finalize();
    return 0;
}
