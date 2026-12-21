/* SGChem chemistry: one cell over a time interval at constant density. Origin and terms: NOTICE in this directory.
   As in the SGChem Fortran (evolve_abundances) the interval is cut into substeps over which, by the rates at their start, no abundance changes by more
   than 10 % and the energy not by more than 30 %; chem_bdf.h integrates each with error control and continues from one to the next. A substep that
   fails or ends outside the bounds is repeated with half its length. Differences from the Fortran: CVODE's integrator in place of DVODE; after a failure
   the rest of the interval is tried once more with a tenth of the tolerances; the reported cooling terms are those of the final state; codes are returned,
   the run is not stopped. */
#ifndef CHEM_SOLVE_H
#define CHEM_SOLVE_H

#include <cfloat>
#include "chem_bdf.h"
#include "chem_network5.h"

#ifndef CHEM_RTOL
#define CHEM_RTOL 1e-4        /* relative tolerance of every variable; test/sgchem_one_zone is built with 1e-6 */
#endif
#define CHEM_HOT  5e5         /* above this temperature [K] molecules are destroyed and hydrogen is ionized at once: only the energy is integrated */
#define CHEM_SHORTEST 1e-8    /* substeps are not cut below this [s] */

/* return values of chem_solve */
#define CHEM_OK 0
#define CHEM_TOO_MANY_STEPS 1
#define CHEM_STEP_TOO_SMALL 100
#define CHEM_BAD_INPUT 101    /* density, time or state not finite, density not positive or time negative */

KOKKOS_INLINE_FUNCTION int chem_rhs(ChemCell &c, const double *y, double *ydot) {c.st.rhs_evals++; return chem_network5(c, y, ydot);}

/* absolute tolerances of H2, H+, CO and the energy */
KOKKOS_INLINE_FUNCTION double chem_atol(int i) {return (i == IH2) ? 1e-7 : (i == IHP) ? 1e-12 : (i == ICO) ? 1e-14 : 0;}

/* puts rounding and integration errors back into the bounds. Returns 1 if the state is farther outside than the tolerances allow */
KOKKOS_INLINE_FUNCTION int chem_accept(const ChemCell &c, double *y)
{
    const double most[TRAC_NUM] = {0.5, 1, (c.abundc < c.abundo) ? c.abundc : c.abundo}; int i;
    for(i = 0; i < NSPEC; i++) {
        if(y[i] != y[i] || y[i] < -chem_atol(i)) {return 1;}
        if(y[i] < 0) {y[i] = 0;}
        if(i < TRAC_NUM && y[i] > most[i]) {if(y[i] - most[i] >= CHEM_RTOL * y[i]) {return 1;} y[i] = most[i];}}
    sgchem_clamp_pools(y, c);
    return 0;
}

KOKKOS_INLINE_FUNCTION double chem_state_temperature(const ChemCell &c, const double *y)
{
    double temp, gamma;
    chem_temperature(*c.tab, y[IH2], c.abhe, y[ITMP] / (CHEM_KBOLTZ * (1 + c.abhe + y[IHP] - y[IH2]) * c.yn), &temp, &gamma);
    return temp;
}

/* hot gas: explicit steps of a tenth of the cooling time until `time` or until the gas is no longer hot */
KOKKOS_INLINE_FUNCTION int chem_solve_hot(ChemCell &c, double time, double *t, double *y)
{
    double ydot[NSPEC];
    y[IH2] = y[ICO] = 0; y[IHP] = 1;
    for(long n = 0; n < 100000; n++) {
        if(chem_rhs(c, y, ydot)) {return CHEM_STEP_TOO_SMALL;}
        double dt = time - *t;
        if(ydot[ITMP] != 0 && 0.1 * std::fabs(y[ITMP] / ydot[ITMP]) < dt) {dt = 0.1 * std::fabs(y[ITMP] / ydot[ITMP]);}
        y[ITMP] += dt * ydot[ITMP]; *t += dt; c.st.substeps++;
        if(*t >= time - 1e-10 * time || chem_state_temperature(c, y) <= CHEM_HOT) {return CHEM_OK;}}
    return CHEM_TOO_MANY_STEPS;
}

/* substeps with the implicit integrator from *t to `time`. tight: factor on the tolerances and on the change per substep.
   After a failure y, *t and c.tdust are those of the last good substep */
KOKKOS_INLINE_FUNCTION int chem_solve_implicit(ChemCell &c, double time, double *t, double *y, double tight, long most_substeps)
{
    const double pool = (c.abundc < c.abundo) ? c.abundc : c.abundo;
    double y_old[NSPEC], ydot[NSPEC] = {}, y_new[NSPEC] = {}, atol[NSPEC], dt = 0, tdust = c.tdust; int i, fresh = 1, restart = 1;
    for(i = 0; i < NSPEC; i++) {atol[i] = tight * chem_atol(i); y_old[i] = y[i];}
    auto rhs = [&](double, const double *state, double *rate) {return chem_rhs(c, state, rate);};
    ChemBdf<NSPEC> bdf = {};
    bdf.create();
    for(long n = 0; n < most_substeps; n++) {
        int bad = 0;
        if(fresh) {
            for(i = 0; i < NSPEC; i++) {y_old[i] = y[i];}
            tdust = c.tdust; dt = time - *t;
            bad = chem_rhs(c, y, ydot);
            for(i = 0; i < NSPEC; i++) {
                double least = chem_atol(i); /* traces do not set the substep; CO not below 1e-6 of the carbon that can form it */
                if(i == ICO && 1e-6 * pool > least) {least = 1e-6 * pool;}
                if(ydot[i] == 0 || !(y[i] > least)) {continue;}
                const double longest = tight * ((i == ITMP) ? 0.3 : 0.1) * std::fabs(y[i] / ydot[i]);
                if(longest < dt) {dt = longest;}}}
        if(!bad) {
            if(restart) {bdf.reinit(*t, y, tight * CHEM_RTOL, atol, 200000);}
            const double shortest = 10 * DBL_EPSILON * (*t + dt); /* below this the time no longer advances */
            const long before = bdf.nst; double reached = *t;
            bdf.set_min_step(shortest);
            const int flag = bdf.solve(rhs, *t + dt, y_new, &reached);
            c.st.substeps++; c.st.solver_steps += bdf.nst - before; restart = 0;
            if(flag < 0 && std::fabs(bdf.current_step()) <= shortest * (1 + 1e-6)) {c.st.floor_hits++;}
            bad = (flag < 0) || chem_accept(c, y_new);}
        if(bad) {
            for(i = 0; i < NSPEC; i++) {y[i] = y_old[i];}
            c.tdust = tdust; c.st.retries++; fresh = 0; restart = 1; dt *= 0.5;
            if(dt < CHEM_SHORTEST) {return CHEM_STEP_TOO_SMALL;}
        } else {
            for(i = 0; i < NSPEC; i++) {y[i] = y_new[i];}
            *t += dt; fresh = 1;
            if(*t >= time - 1e-10 * time) {return CHEM_OK;}}}
    return CHEM_TOO_MANY_STEPS;
}

/* evolves the species ab[TRAC_NUM] and the internal energy density [erg cm^-3] over `time` [s]. The cell holds density, elements, radiation and dust; c.tdust
   is the first guess of the dust temperature, and c.st is added to. Returns CHEM_OK, or a failure code and leaves ab, *energy and c.tdust as they were */
KOKKOS_INLINE_FUNCTION int chem_solve(ChemCell &c, double time, double *ab, double *energy)
{
    double y[NSPEC], ydot[NSPEC], t = 0; const double tdust = c.tdust; int i, code = CHEM_OK;
    for(i = 0; i < TRAC_NUM; i++) {y[i] = ab[i];}
    y[ITMP] = *energy;
    if(!(c.yn > 0 && c.yn < HUGE_VAL && time >= 0 && time < HUGE_VAL)) {return CHEM_BAD_INPUT;}
    for(i = 0; i < NSPEC; i++) {if(!(std::fabs(y[i]) < HUGE_VAL)) {return CHEM_BAD_INPUT;}}
    if(time == 0) {return CHEM_OK;}

    chem_photo_rates(c, y[IH2], y[ICO]);
    if(chem_state_temperature(c, y) > CHEM_HOT) {code = chem_solve_hot(c, time, &t, y);}
    if(code == CHEM_OK && t < time - 1e-10 * time) {
        code = chem_solve_implicit(c, time, &t, y, 1, 9000000);
        if(code != CHEM_OK) {c.st.failure_retries++; code = chem_solve_implicit(c, time, &t, y, 0.1, 1000000);}}
    if(code != CHEM_OK) {c.tdust = tdust; return code;}
    chem_rhs(c, y, ydot); /* heating and cooling terms of the final state */
    for(i = 0; i < TRAC_NUM; i++) {ab[i] = y[i];}
    *energy = y[ITMP];
    return CHEM_OK;
}

#endif
