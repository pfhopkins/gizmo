/* SGChem chemistry: network 5, the rates of change of H2, H+, CO and the energy. Origin and terms: NOTICE in this directory.
   Hydrogen as in Glover & Mac Low 2007, CO as in Nelson & Langer 1997. H, C+, O and the electrons follow from conservation: hydrogen not in
   H2 or H+ is H, carbon not in CO is C+, silicon is Si+, oxygen is ionized like hydrogen. Coefficient numbers are those of the SGChem Fortran. */
#ifndef CHEM_NETWORK5_H
#define CHEM_NETWORK5_H

#include "sgchem_network.h"
#include "chem_thermal.h"
#include "chem_photo.h"
#include "chem_cooling.h"

/* share by which an abundance may exceed what the gas holds before the state is refused */
#define CHEM_EXCESS 1e-4

/* bounded copy of the solver's state. Returns 1 for a state that is not a number or far outside the bounds; the solver then shortens its step */
KOKKOS_INLINE_FUNCTION int chem_bounded_state(ChemCell &c, const double *from, double *y)
{
    for(int i = 0; i < NSPEC; i++) {
        y[i] = from[i];
        if(y[i] != y[i]) {c.st.nan_states++; return 1;}
        if(y[i] < 0) {y[i] = 0;}
        const double most = (i == IH2) ? 0.5 : 1;
        if(i != ITMP && y[i] > most) {
            if(y[i] > most + CHEM_EXCESS) {c.st.excess_species[i]++; return 1;}
            y[i] = most;}}
    return 0;
}

/* recombination of H+ on grains [cm^3 s^-1 per hydrogen nucleus] (Weingartner & Draine 2001); the fit holds for a charge parameter above 100 */
KOKKOS_INLINE_FUNCTION double chem_grain_recombination(const ChemCell &c, double temp, double x_e, double c34, double c35)
{
    double psi = (x_e == 0) ? 1e20 : c.G_dust * std::sqrt(temp) / (c.yn * x_e);
    if(psi < 1e2) {psi = 1e2;}
    return 1.225e-13 * c.dust_to_gas_ratio / (1 + 8.074e-6 * std::pow(psi, 1.378) * (1 + c34 * std::pow(psi, c35))) * std::exp(-temp / 3e4);
}

/* dissociation of H2 by H between its limits at high (hi) and low (lo) density, given as log10 of two factors: one fit of Martin, Schwarz & Mandy 1996 */
KOKKOS_INLINE_FUNCTION double chem_h2_by_h(double n_h, double hi1, double hi2, double lo1, double lo2, double n_crit, double power, double shift)
{
    return std::pow(10.0, (hi1 - (hi1 - lo1) / (1 + std::pow(n_h / n_crit, power))) + (hi2 - (hi2 - lo2) / (1 + std::pow(n_h / (std::pow(10.0, shift) * n_crit), power))));
}

/* ydot[NSPEC] for the state y_in[NSPEC]: abundances per second and [erg cm^-3 s^-1]. Needs chem_photo_rates() before. Leaves the heating and
   cooling terms in c.lambda, c.lambda_chem and c.heat_unlisted, and the dust temperature in c.tdust. Returns 0, or 1 for a refused state (ydot is 0) */
KOKKOS_INLINE_FUNCTION int chem_network5(ChemCell &c, const double *y_in, double *ydot)
{
    const ChemTables &T = *c.tab; const double yn = c.yn, yn2 = yn * yn; double y[NSPEC]; int i;
    for(i = 0; i < NSPEC; i++) {ydot[i] = 0;}
    if(chem_bounded_state(c, y_in, y)) {return 1;}
    const double h2 = y[IH2], hp = y[IHP], co = y[ICO], e = sgchem_electrons(y, c), energy = y[ITMP];
    const double cp = (c.abundc > co) ? c.abundc - co : 0, o = (c.abundo > co) ? c.abundo - co : 0;
    const double left = 1 - 2 * h2 - ((y_in[IHP] > hp) ? y_in[IHP] : hp), h = (1 - 2 * h2 - hp > 0) ? 1 - 2 * h2 - hp : 0;
    const double h_ion = (left < 0) ? left : h; /* negative if the hydrogen is overfilled: ionization then removes the excess */

    double temp, gamma;
    chem_temperature(T, h2, c.abhe, energy / ((1 + c.abhe - h2 + e) * yn * CHEM_KBOLTZ), &temp, &gamma);
    const ChemTIdx ti = chem_temp_index(temp, T);
    if(ti.flag_bad) {return 1;}
    const auto CH = [&](int number) {return chem_CH(T, number, ti);};

    /* collisional dissociation of H2 by H (directly and by tunnelling), H2, He and electrons; per pair [cm^3 s^-1] */
    const double by_h = chem_h2_by_h(yn * h, CH(161), CH(162), CH(163), CH(164), CH(165), CH(166), (double)-1.164408f)
                      + chem_h2_by_h(yn * h, CH(167), CH(168), CH(169), CH(170), CH(171), CH(172), (double)-1.174242f);
    const double low = 1 / (1 + yn * (CH(5) + c.abhe * CH(139))), c138 = CH(138); /* 1 at low density, 0 in thermal equilibrium */
    const double by_h2 = CH(2) * std::pow(CH(4), low), by_he = (c138 < 1e-100) ? 1e-100 : c138 * std::pow(CH(137) / c138, low);
    const double broken = (by_h * h * h2 + by_h2 * h2 * h2 + by_he * c.abhe * h2 + CH(25) * e * h2) * yn; /* per hydrogen nucleus and second */

    const double *ph = c.phrates, *cr = T.crtab, zeta = c.cosmic_ray_ion_rate;
    const double by_light = ph[1-1] * h2; /* without self-shielding: that needs column densities */
    const double ionize = CH(11), recombine = CH(13), on_grains = chem_grain_recombination(c, temp, e, CH(34), CH(35));
    double Rdust, RH2;
    chem_dust_temperature(c, temp, h, &Rdust, &RH2);

    ydot[IHP] = (ionize * e * h_ion - recombine * hp * e - on_grains * hp) * yn + cr[1-1] * zeta * h_ion + cr[10-1] * zeta * h2 + ph[38-1] * h_ion;
    /* the 0.5 is from the Fortran: with it the network, which has no H2+ and H3+, gives the right production of H */
    ydot[IH2] = Rdust * h * yn - broken - by_light - (0.5 * cr[2-1] + cr[10-1] + cr[11-1]) * zeta * h2 - ph[41-1] * h2;
    /* C+ + H2 -> CHx (5e-16) is the slow step; CHx reacts with O to CO (5e-10) or is destroyed by light */
    const double destroyed = 2.94e-10 * c.G_dust, to_co = (o == 0) ? 0 : (destroyed < 1e-30) ? 1 : 5e-10 * o / (5e-10 * o + destroyed / yn);
    ydot[ICO] = 5e-16 * cp * h2 * to_co * yn - ph[10-1] * co;

    /* heating (negative) and cooling by reactions [erg cm^-3 s^-1] */
    double *q = c.lambda_chem;
    q[0] = 4.48 * CHEM_EV * broken * yn;                  /* dissociation of H2 by collisions */
    q[1] = -0.4 * CHEM_EV * by_light * yn;                /* and by light */
    const double down = ((double)1.4f * std::exp(-1.81e4 / (temp + 1200)) * h2 + std::exp(-1e3 / temp) * h) * 1e-12 * std::sqrt(temp) * yn;
    q[2] = -2.0 * CHEM_EV * by_light * yn * 6.94 * (down / (down + 2e-7)); /* H2 excited by light: 2 eV, 6.94 times per dissociation, if collisions are fast enough */
    q[3] = -4.48 * CHEM_EV * (c.h2_form_kin + ((RH2 > 0) ? chem_h2_heat_share(T, temp, yn, h2) * c.h2_form_ex : 0)) * RH2; /* formation of H2 on grains */
    q[4] = 13.6 * CHEM_EV * ionize * e * h * yn2;         /* collisional ionization of H */
    q[5] = (temp < 100) ? 0 : CHEM_KBOLTZ * temp * hp * (recombine * e + on_grains) * yn2; /* recombination: kT each */

    ChemCoolants x = {};
    x.h2 = h2; x.o = o * (1 - hp); x.co = co; x.cp = cp; x.sip = c.abundsi; x.e = e; x.hp = hp; x.h = h;
    const double rho = (1 + 4 * c.abhe) * CHEM_PROTONMASS * yn, cs2 = gamma * (gamma - 1) * energy / rho, jeans = std::sqrt(CHEM_PI * cs2 / (CHEM_GRAVITY * rho));
    double total, at_cmb, rates[CHEM_NRATES];
    if(chem_cooling(c, x, ti.temp, jeans, 0, c.lambda, &total) || chem_cooling(c, x, 2.726 * (1 + c.redshift), jeans, 1, rates, &at_cmb)) {return 1;}
    /* subtracting the cooling at the CMB temperature keeps the gas from cooling below it */
    c.heat_unlisted = at_cmb + (ph[42-1] * h + ph[45-1] * h2) * yn;
    for(i = 0; i < CHEM_NRATES_CHEM; i++) {total += q[i];}
    ydot[ITMP] = c.heat_unlisted - total;

    for(i = 0; i < NSPEC; i++) {if(ydot[i] != ydot[i]) {c.st.nan_states++; for(i = 0; i < NSPEC; i++) {ydot[i] = 0;} return 1;}}
    return 0;
}

#endif
