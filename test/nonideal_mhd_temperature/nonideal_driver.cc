/* Driver for test_nonideal_mhd_temperature.py: the non-ideal MHD coefficients of one cell state.

   Linked against the objects of a full GIZMO build (everything except core/main.o). The cell is put at temperature T
   (its internal energy from the EOS for the given molecular fraction), the EOS is called to cache T, and then
   calculate_and_assign_nonideal_mhd_coefficients() is called.

   Input, one case per line on stdin ('#' comments ignored):
     id nH T Zsol fH2 Ne B
       nH [cm^-3], T [K], Zsol metallicity [solar], fH2 molecular mass fraction, Ne free electrons per H, B [muG]
   Output, one line per case on stdout:
     id nH T fH2 T_eos eta_ohm eta_hall eta_ad
   T_eos is the temperature the EOS cached; the coefficients are in code units. GIZMO's own stdout chatter is diverted to
   a temp file. */
#include <mpi.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "declarations/allvars.h"
#include "core/proto.h"

double convert_temp_to_u(double temp, double rho, int target, double *cv, double *ne, double *nH0, double *nHp, double *nHe0, double *nHep, double *nHepp, double *mu, struct particle_data *pp, struct gas_cell_data *cell);

static struct particle_data pp[1];
static struct gas_cell_data cell[1];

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
    All.Timebase_interval = (All.TimeMax - All.TimeBegin) / TIMEBASE;
#ifdef METALS
    {const double sa[11] = {0.0142, 0.27030, 2.53e-3, 7.41e-4, 6.13e-3, 1.34e-3, 7.57e-4, 7.12e-4, 3.31e-4, 6.87e-5, 1.38e-3};
     for(int j = 0; j < NUM_METAL_SPECIES; j++) {All.SolarAbundances[j] = (j < 11) ? sa[j] : 0;}}
#endif
    All.Time = 0.5 * All.TimeMax; /* past the first step, where the coefficients are set to zero */
    fflush(stdout);
    FILE *out = fdopen(dup(fileno(stdout)), "w");
    {FILE *w = tmpfile(); if(!w || dup2(fileno(w), fileno(stdout)) < 0) {fprintf(stderr, "could not divert stdout\n"); return 1;}}
    char line[4096];
    while(fgets(line, sizeof(line), stdin))
    {
        if(line[0] == '#' || line[0] == '\n') {continue;}
        int id; double nH, T, Zsol, fH2, Ne, B_muG;
        if(sscanf(line, "%d %lf %lf %lf %lf %lf %lf", &id, &nH, &T, &Zsol, &fH2, &Ne, &B_muG) < 7) {fprintf(stderr, "bad line: %s", line); return 1;}
        memset(pp, 0, sizeof(pp)); memset(cell, 0, sizeof(cell));
        double rho_cgs = nH * PROTONMASS_CGS / HYDROGEN_MASSFRAC, rho = rho_cgs / UNIT_DENSITY_IN_CGS, mass = 1.e-3;
        pp[0].Type = 0; pp[0].Mass = cell[0].Mass = mass; cell[0].Density = rho;
        pp[0].NumNgb = cbrt(32.); pp[0].KernelRadius = cbrt(mass / rho) * pp[0].NumNgb / 1.61199;
#ifdef METALS
        for(int j = 0; j < NUM_METAL_SPECIES; j++) {pp[0].Metallicity[j] = (j < 11) ? Zsol * All.SolarAbundances[j] : 0;}
        if(NUM_METAL_SPECIES > 1) {pp[0].Metallicity[1] = (1. - HYDROGEN_MASSFRAC) + (All.SolarAbundances[1] - (1. - HYDROGEN_MASSFRAC)) * Zsol;}
#endif
#ifdef COOL_MOLECFRAC_NONEQM
        cell[0].MolecularMassFraction = cell[0].MolecularMassFraction_perNeutralH = fH2;
#endif
        cell[0].Temperature = T; cell[0].Ne = Ne;
        double cv, ne = Ne, nH0, nHp, nHe0, nHep, nHepp, mu;
        double u = convert_temp_to_u(T, rho_cgs, 0, &cv, &ne, &nH0, &nHp, &nHe0, &nHep, &nHepp, &mu, pp, cell) / UNIT_SPECEGY_IN_CGS;
        cell[0].Ne = Ne; /* hold the requested ionization */
        cell[0].InternalEnergy = cell[0].InternalEnergyPred = u;
        double B = B_muG * 1.e-6 / UNIT_B_IN_GAUSS;
#ifdef MAGNETIC
        cell[0].BPred = {0., 0., B * mass / rho}; cell[0].B = cell[0].BPred;
#endif
        set_eos_pressure(0, pp, cell);
        calculate_and_assign_nonideal_mhd_coefficients(0, pp, cell);
        fprintf(out, "%d %g %g %g %.8g %.10e %.10e %.10e\n", id, nH, T, fH2, (double)cell[0].Temperature,
                (double)cell[0].Eta_MHD_OhmicResistivity_Coeff, (double)cell[0].Eta_MHD_HallEffect_Coeff, (double)cell[0].Eta_MHD_AmbiPolarDiffusion_Coeff);
    }
    fflush(out);
    MPI_Finalize();
    return 0;
}
