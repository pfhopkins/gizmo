/* Driver for test_cosmo_age.py: compares evaluate_time_since_t_initial_in_Gyr() (gravity/cosmology.cc) in comoving mode
   with an adaptive Gauss-Kronrod integral of dt = da / (a H(a)) that uses the code's own hubble_function(), so only the
   integration rule is tested. Flat (Omega_m + Omega_Lambda = 1, no radiation), open and closed cosmologies, observing
   scale factors 0.05-1, formation scale factors from just below the present one down to 0.01.
   Prints one PASS|FAIL line per cosmology with the worst relative error, then DONE. */
#include <mpi.h>
#include <cstdio>
#include <cmath>
#include <gsl/gsl_integration.h>
#include "declarations/allvars.h"
#include "core/proto.h"

static double integrand(double a, void *) {return 1. / (a * hubble_function(a));}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask); MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    ThisTask = 1; /* keep set_units() quiet */
    All.UnitLength_in_cm = 3.085678e21; All.UnitVelocity_in_cm_per_s = 1e5; All.UnitMass_in_g = 1.989e43;
    All.ComovingIntegrationOn = 1; All.HubbleParam = 0.7;
    const double tol = 1e-6;
    /* Omega_m, Omega_Lambda, Omega_radiation */
    const double cosmo[][3] = {{0.31, 0.69, 0}, {0.05, 0.95, 0}, {0.9, 0.1, 0}, {0.9999, 1e-4, 0}, {1, 0, 0},
                               {0.3, 0, 0}, {0.05, 0, 0}, {0.3, 0.6, 0}, {0.3, 0.8, 0}, {0.5, 0.3, 0}, {2, 0, 0}, {0.3, 0.6, 9e-5}};
    const double a_now[] = {1, 0.5, 0.25, 0.1, 0.05};
    const int n_cosmo = sizeof(cosmo) / sizeof(cosmo[0]), n_now = sizeof(a_now) / sizeof(a_now[0]), n_form = 25;
    gsl_integration_workspace *w = gsl_integration_workspace_alloc(10000);
    int n_fail = 0;
    for(int c = 0; c < n_cosmo; c++)
    {
        All.OmegaMatter = cosmo[c][0]; All.OmegaLambda = cosmo[c][1]; All.OmegaRadiation = cosmo[c][2]; All.G = 0;
        set_units();
        double worst = 0, worst_a0 = 0, worst_a2 = 0, worst_t = 0, worst_ref = 0;
        for(int i = 0; i < n_now; i++)
            for(int k = 0; k < n_form; k++)
            {
                double f = pow(10., -6. + 6. * k / (n_form - 1)); /* 1 - a_form / a_now, from 1e-6 to 1 */
                double a0 = DMAX(0.01, a_now[i] * (1 - f)), a2 = a_now[i];
                if(a0 >= a2) {continue;}
                All.Time = a2;
                double t = evaluate_time_since_t_initial_in_Gyr(a0);
                gsl_function F; F.function = &integrand; F.params = NULL;
                double res, err; gsl_integration_qag(&F, a0, a2, 0, 1e-12, 10000, GSL_INTEG_GAUSS61, w, &res, &err);
                double t_ref = res * UNIT_TIME_IN_GYR, e = fabs(t / t_ref - 1);
                if(!(e <= worst)) {worst = e; worst_a0 = a0; worst_a2 = a2; worst_t = t; worst_ref = t_ref;}
            }
        int ok = (worst <= tol);
        if(!ok) {n_fail++;}
        printf("%s Omega_m=%g Omega_Lambda=%g Omega_r=%g worst_rel_err=%.3e (a_form=%.6g a_now=%g: %.8g Gyr vs %.8g)\n",
               ok ? "PASS" : "FAIL", cosmo[c][0], cosmo[c][1], cosmo[c][2], worst, worst_a0, worst_a2, worst_t, worst_ref);
    }
    gsl_integration_workspace_free(w);
    printf("DONE failures=%d tolerance=%g\n", n_fail, tol);
    MPI_Finalize();
    return 0;
}
