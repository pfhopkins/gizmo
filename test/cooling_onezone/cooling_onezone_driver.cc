/* Driver for test_cooling_onezone.py: calls GIZMO's cooling rate, implicit cooling step and equation of state on single
   cells. Linked against the objects of a full GIZMO build (everything except core/main.o), so the code under test is the
   production code.

   usage: driver params.txt mode [MinGasTemp] < cases       one case per stdin line: nH[cm^-3] T[K] dt[code]
   modes and output columns:
     lambda : nH T L        L = net cooling rate (cooling - heating) per nH^2 at fixed temperature [erg cm^3/s]
     docool : nH T dt r1 rref   r1 = u_new/u_floor after one DoCooling step from T; rref = the same for the first root of the
                                implicit equation below the starting energy, found by a fine scan and bisection (-1 if none
                                above 1e-3 of the floor)
     eos    : nH T ne ratio     ratio = P/(rho u) for the cell in ionization equilibrium at T
     h2form : nH T t f Tdust fdg   f = molecular mass fraction per neutral H after a time t [s] (given in the dt column, taken in
                                300 steps) from atomic gas with no dissociating radiation; T, Tdust and fdg are the gas and dust
                                temperatures and the dust abundance relative to solar that the grain-surface formation rate takes
     h2eq   : nH T NH f Tdust fdg G0 zeta   f = equilibrium molecular mass fraction per neutral H in a dissociating field of G0
                                Habing behind a column NH of hydrogen nuclei [cm^-2] (given in the dt column); T is the final
                                gas temperature, NH the column the cell reports, zeta the cosmic-ray ionization rate [1/s].
                                The field is a band field of 10 Habing in a radiative-transfer build; without, it is the
                                interstellar background, and G0 is that background as photoelectric heating takes it.
     h2est  : nH T NH f Tdust fdg G0   f = molecular fraction from the equilibrium estimator (COOL_MOLECFRAC=5) for neutral gas in a
                                field of G0 Habing, in a cell whose own hydrogen column is NH [cm^-2] (given in the dt column);
                                Tdust and fdg are the dust temperature and abundance its grain-surface formation rate takes
     bath   : nH Trad W u Tb Tcmb   Tb = radiation bath temperature the line cooling is referenced to, for an IR band of colour
                                temperature Trad (given in the T column) and energy density u = W a Trad^4 [eV cm^-3] (W given in
                                the dt column); Tcmb = the bath without a tracked field
   GIZMO's own stdout chatter is diverted to a temp file. */
#include <mpi.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "declarations/allvars.h"
#include "core/proto.h"

double DoCooling(double u_old, double rho, double dt, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
double CoolingRateFromU(double u, double rho, double ne_guess, double *ne_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
double CoolingRate(double logT, double rho, double n_elec_guess, double *n_elec_eval, int target, struct particle_data *pp, struct gas_cell_data *cell);
double convert_temp_to_u(double temp, double rho, int target, double *cv, double *ne, double *nH0, double *nHp, double *nHe0, double *nHep, double *nHepp, double *mu, struct particle_data *pp, struct gas_cell_data *cell);

static struct particle_data pp[1];
static struct gas_cell_data cell[1];

/* a solar-metallicity cell at (nH, T) in ionization equilibrium, molecular below 1000 K, in a weak interstellar radiation field */
/* internal energy of the cell at temperature T for its current molecular fraction */
static void set_internal_energy(double T)
{
    cell[0].InternalEnergy = cell[0].InternalEnergyPred = 1.5 * BOLTZMANN_CGS * T / (0.6 * PROTONMASS_CGS) / UNIT_SPECEGY_IN_CGS; /* placeholder for the first T(u) guess */
#ifdef EOS_SUBSTELLAR_ISM /* otherwise the placeholder stands: the modes that need the energy need this equation of state */
    const double rho_cgs = cell[0].Density * UNIT_DENSITY_IN_CGS;
    double cv, ne = cell[0].Ne, nH0 = 0, nHp = 0, nHe0, nHep, nHepp, mu, u = 0;
    for(int it = 0; it < 30; it++) {u = convert_temp_to_u(T, rho_cgs, 0, &cv, &ne, &nH0, &nHp, &nHe0, &nHep, &nHepp, &mu, pp, cell); cell[0].Ne = ne;}
#ifdef RADTRANSFER
    cell[0].HI = nH0; cell[0].HII = nHp;
#endif
    cell[0].InternalEnergy = cell[0].InternalEnergyPred = u / UNIT_SPECEGY_IN_CGS;
#endif
}

static void setup_cell(double nH, double T, double dt)
{
    const double mass = 1.e-3;
    memset(pp, 0, sizeof(pp)); memset(cell, 0, sizeof(cell));
    pp[0].Type = 0; pp[0].Mass = cell[0].Mass = mass;
    cell[0].Density = nH * PROTONMASS_CGS / HYDROGEN_MASSFRAC / UNIT_DENSITY_IN_CGS;
    for(int j = 0; j < NUM_METAL_SPECIES; j++) {pp[0].Metallicity[j] = All.SolarAbundances[j];}
    pp[0].NumNgb = 32; pp[0].KernelRadius = 2.*cbrt(mass/cell[0].Density);
    integertime ti = (integertime)(dt / All.Timebase_interval); if(ti < 1) {ti = 1;}
    pp[0].dt_step = ti; {int b = 0; while(((integertime)1 << (b+1)) <= ti && b < TIMEBINS-1) {b++;} pp[0].TimeBin = b;}
    cell[0].Temperature = T; cell[0].Ne = (T > 2.e4) ? 1.2 : 1.e-4;
#if defined(OUTPUT_MOLECULAR_FRACTION) || defined(COOL_MOLECFRAC_NONEQM)
    cell[0].MolecularMassFraction = (T < 1000.) ? 1. : 0.;
#endif
#ifdef COOL_MOLECFRAC_NONEQM
    cell[0].MolecularMassFraction_perNeutralH = cell[0].MolecularMassFraction;
#endif
#ifdef RADTRANSFER
    const double eV_to_code = ELECTRONVOLT_IN_ERGS / UNIT_PRESSURE_IN_CGS, vol = mass / cell[0].Density;
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {cell[0].Rad_E_gamma[k] = MIN_REAL_NUMBER;}
    cell[0].Rad_E_gamma[RT_FREQ_BIN_INFRARED] += 0.31 * eV_to_code * vol; cell[0].Radiation_Temperature = cell[0].Dust_Temperature = 20.;
    cell[0].Rad_E_gamma[RT_FREQ_BIN_PHOTOELECTRIC] += 0.033 * eV_to_code * vol;
    cell[0].HII = (T > 2.e4) ? 1. : 0.; cell[0].HI = 1. - cell[0].HII;
    for(int k = 0; k < N_RT_FREQ_BINS; k++) {cell[0].Rad_E_gamma_Pred[k] = cell[0].Rad_E_gamma[k];}
#endif
    set_internal_energy(T);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    if(argc < 3) {fprintf(stderr, "usage: %s params.txt mode [MinGasTemp] < cases\n", argv[0]); return 1;}
    const char *mode = argv[2];

    /* the subset of begrun() the cooling routines depend on */
    memset(&All, 0, sizeof(All));
    RestartFlag = 0;
    strncpy(ParameterFile, argv[1], sizeof(ParameterFile)-1);
    read_parameter_file(ParameterFile);
    if(argc > 3) {All.MinGasTemp = atof(argv[3]);}
    mymalloc_init();
    set_units();
    set_cosmo_factors_for_current_time();
    All.Time = All.TimeBegin;
    All.MinEgySpec = All.MinGasTemp / ((1. / (HYDROGEN_MASSFRAC*0.5 + (1-HYDROGEN_MASSFRAC)/4. + 1./(16.+12.))) * (GAMMA_DEFAULT-1) * U_TO_TEMP_UNITS); /* as begrun.cc under COOL_LOW_TEMPERATURES */
    InitCool();
#ifdef RT_CHEM_PHOTOION
    rt_get_sigma();
#endif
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
        double nH, T, dt;
        if(sscanf(line, "%lf %lf %lf", &nH, &T, &dt) < 3) {fprintf(stderr, "bad line: %s", line); return 1;}
        setup_cell(nH, T, (strcmp(mode, "h2form") && strcmp(mode, "h2eq") && strcmp(mode, "h2est") && strcmp(mode, "bath")) ? dt : 1.e-5);
        const double rho_code = cell[0].Density, rho_cgs = rho_code * UNIT_DENSITY_IN_CGS;
        if(!strcmp(mode, "lambda"))
        {
            double ne = cell[0].Ne, Q = 0;
            for(int it = 0; it < 3; it++) {Q = CoolingRate(log10(T), rho_cgs, ne, &ne, 0, pp, cell);} /* repeated: the dust temperature and n_e start from the previous call's */
            fprintf(out, "RESULT %.6g %.6g %.10e\n", nH, T, -Q);
        }
        else if(!strcmp(mode, "docool"))
        {
            dt = pp[0].dt_step * All.Timebase_interval;
            const struct particle_data pp0 = pp[0]; const struct gas_cell_data cell0 = cell[0];
            const double u_old = cell[0].InternalEnergy, ne0 = cell[0].Ne; double ne = ne0;
            const double u1 = DoCooling(u_old, rho_code, dt, ne0, &ne, 0, pp, cell);
            /* reference: step down from u_old in 1% steps to the first sign change of the residual, then bisect */
            pp[0] = pp0; cell[0] = cell0;
            const double nHcgs = HYDROGEN_MASSFRAC * rho_cgs / PROTONMASS_CGS, ratefact = nHcgs * nHcgs / rho_cgs, dt_cgs = dt * UNIT_TIME_IN_CGS, uo = u_old * UNIT_SPECEGY_IN_CGS;
            auto resid = [&](double u) {double n2 = ne0; return (u - uo) - ratefact * CoolingRateFromU(u, rho_cgs, ne0, &n2, 0, pp, cell) * dt_cgs;};
            double a = uo, fa = resid(a), uref = -1;
            if(fa > 0) {
                const double u_stop = 1.e-3 * All.MinEgySpec * UNIT_SPECEGY_IN_CGS;
                while(a > u_stop) {
                    double b = a / 1.01, fb = resid(b);
                    if(fb <= 0) {for(int it = 0; it < 60; it++) {double m = sqrt(a*b), fm = resid(m); if(fm > 0) {a = m;} else {b = m;}} uref = sqrt(a*b) / UNIT_SPECEGY_IN_CGS; break;}
                    a = b;
                }
            }
            fprintf(out, "RESULT %.6g %.6g %.6e %.10e %.10e\n", nH, T, dt, u1 / All.MinEgySpec, (uref > 0) ? uref / All.MinEgySpec : -1.);
        }
        else if(!strcmp(mode, "eos"))
        {
            set_eos_pressure(0, pp, cell);
            fprintf(out, "RESULT %.6g %.6g %.6g %.10f\n", nH, T, (double)cell[0].Ne, cell[0].Pressure / (cell[0].Density * cell[0].InternalEnergyPred));
        }
        else if(!strcmp(mode, "h2form"))
        {
#if defined(COOL_MOLECFRAC_NONEQM) && defined(RADTRANSFER)
            cell[0].MolecularMassFraction = cell[0].MolecularMassFraction_perNeutralH = 0; set_internal_energy(T);
            double mu, ne, x[5]; const double T0 = ThermalProperties(cell[0].InternalEnergy, rho_code, 0, &mu, &ne, &x[0], &x[1], &x[2], &x[3], &x[4], pp, cell);
            cell[0].Rad_E_gamma[RT_FREQ_BIN_PHOTOELECTRIC] = cell[0].Rad_E_gamma_Pred[RT_FREQ_BIN_PHOTOELECTRIC] = MIN_REAL_NUMBER; /* no photodissociation */
            for(int it = 0; it < 300; it++) {update_explicit_molecular_fraction(0, dt / 300., pp, cell);}
            double Tdust = get_equilibrium_dust_temperature_estimate(0, 1., T, pp, cell);
            double fdg = (pp[0].Metallicity[0] / All.SolarAbundances[0]) * return_dust_to_metals_ratio_vs_solar(0, 0, pp, cell);
            fprintf(out, "RESULT %.6g %.6g %.6e %.10e %.6g %.6g\n", nH, T0, dt, (double)cell[0].MolecularMassFraction_perNeutralH, Tdust, fdg);
#else
            fprintf(stderr, "h2form needs the non-equilibrium H2 network and a radiative-transfer build\n"); return 1;
#endif
        }
        else if(!strcmp(mode, "h2eq"))
        {
#if defined(COOL_MOLECFRAC_NONEQM)
            const double sigma = dt * PROTONMASS_CGS / HYDROGEN_MASSFRAC / UNIT_SURFDEN_IN_CGS; /* gas mass column for the requested hydrogen column */
            cell[0].MolecularMassFraction = cell[0].MolecularMassFraction_perNeutralH = 0; set_internal_energy(T);
#ifdef RADTRANSFER
            const double G0 = 10.;
            cell[0].Rad_E_gamma[RT_FREQ_BIN_PHOTOELECTRIC] = cell[0].Rad_E_gamma_Pred[RT_FREQ_BIN_PHOTOELECTRIC] = G0 * (pp[0].Mass / rho_code) / UNIT_EGY_DENSITY_IN_HABING;
#endif
            pp[0].KernelRadius = 0; pp[0].GradRho[0] = rho_code * rho_code / sigma;
#ifdef RT_USE_TREECOL_FOR_NH
            pp[0].SigmaEff = sigma;
#endif
#ifndef RADTRANSFER
            const double G0 = get_FUV_G0(0, 0, 0, pp, cell); /* the interstellar background behind the column, as photoelectric heating takes it */
#endif
            const double NH = evaluate_NH_from_GradRho(pp[0].GradRho, pp[0].KernelRadius, rho_code, pp[0].NumNgb, 1, 0, pp) * UNIT_SURFDEN_IN_CGS * HYDROGEN_MASSFRAC / PROTONMASS_CGS;
            for(int it = 0; it < 200; it++) {update_explicit_molecular_fraction(0, 30. / (3.e-17 * nH), pp, cell);}
            double mu, ne, x[5]; const double T1 = ThermalProperties(cell[0].InternalEnergy, rho_code, 0, &mu, &ne, &x[0], &x[1], &x[2], &x[3], &x[4], pp, cell);
            double Tdust = get_equilibrium_dust_temperature_estimate(0, 1., T1, pp, cell);
            double fdg = (pp[0].Metallicity[0] / All.SolarAbundances[0]) * return_dust_to_metals_ratio_vs_solar(0, 0, pp, cell);
            fprintf(out, "RESULT %.6g %.6g %.6e %.10e %.6g %.6g %.6g %.6e\n", nH, T1, NH, (double)cell[0].MolecularMassFraction_perNeutralH, Tdust, fdg, G0, Get_CosmicRayIonizationRate_cgs(0, pp, cell));
#else
            fprintf(stderr, "h2eq needs the non-equilibrium H2 network\n"); return 1;
#endif
        }
        else if(!strcmp(mode, "h2est"))
        {
#if (COOL_MOLECFRAC == 5) && !defined(COOL_MOLECFRAC_NONEQM) && !defined(RADTRANSFER) && !defined(GALSF_FB_FIRE_RT_LONGRANGE) && !defined(SINGLE_STAR_SINK_DYNAMICS)
            const double G0 = 10.; /* without a tracked field the estimator takes 1 Habing plus the background passed to it */
            pp[0].NumNgb = 1; pp[0].KernelRadius = 1; pp[0].KernelRadius = (dt / nH) / UNIT_LENGTH_IN_CGS / pp[0].Get_Particle_Size(); /* cell size for the requested column */
            const double NH = HYDROGEN_MASSFRAC * rho_cgs / PROTONMASS_CGS * pp[0].Get_Particle_Size() * UNIT_LENGTH_IN_CGS;
            const double f = Get_Gas_Molecular_Mass_Fraction(0, T, 1., 0., G0 - 1., pp, cell);
            const double fdg = 0.5 * (pp[0].Metallicity[0] / All.SolarAbundances[0]) * return_dust_to_metals_ratio_vs_solar(0, 0, pp, cell);
            fprintf(out, "RESULT %.6g %.6g %.6e %.10e %.6g %.6g %.6g\n", nH, T, NH, f, 30., fdg, G0); /* 30 K is the dust temperature the estimator assumes in such a build */
#else
            fprintf(stderr, "h2est needs COOL_MOLECFRAC=5 in a build without radiative transfer or the non-equilibrium H2 network\n"); return 1;
#endif
        }
        else if(!strcmp(mode, "bath"))
        {
#if defined(RT_INFRARED)
            const double Trad = T, W = dt, a_rad_eV = 4.*5.67e-5/C_LIGHT_CGS / ELECTRONVOLT_IN_ERGS; /* radiation constant as the IR band's emission uses it [eV cm^-3 K^-4] */
            const double u_IR = W * a_rad_eV * pow(Trad, 4), vol = pp[0].Mass / rho_code;
            cell[0].Rad_E_gamma[RT_FREQ_BIN_INFRARED] = cell[0].Rad_E_gamma_Pred[RT_FREQ_BIN_INFRARED] = u_IR * ELECTRONVOLT_IN_ERGS / UNIT_PRESSURE_IN_CGS * vol;
            cell[0].Radiation_Temperature = Trad;
            fprintf(out, "RESULT %.6g %.6g %.6g %.10e %.10e %.10e\n", nH, Trad, W, u_IR,
                    get_background_radiation_temperature_for_emission_corrections(0, cell), get_background_radiation_temperature_for_emission_corrections(-1, cell));
#else
            fprintf(stderr, "bath needs RT_INFRARED\n"); return 1;
#endif
        }
        else {fprintf(stderr, "unknown mode %s\n", mode); return 1;}
        fflush(out);
    }
    MPI_Finalize();
    return 0;
}
