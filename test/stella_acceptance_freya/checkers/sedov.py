#!/usr/bin/env python3
"""The Sedov-Taylor blast wave: the analytic reference the feedback suites do not have.

Uli's standard, 2026-12-05: "we are usually after per cent level errors against analytic
solutions". The audit of that day found that neither branch checks a single closed-form property
of a supernova -- not the shock radius, not the energy partition, not the delivered momentum. Both
suites verify that the books balance, which is a different claim.

This module holds only the closed form and its unit conversions. It does no I/O and imports
nothing outside the standard library, so it can be used from a test case on either branch, from a
gate, or by hand. Every constant carries its source.

The self-similar solution for a point release of energy E into a uniform cold medium of density
rho, in three dimensions, with an ideal gas of index gamma:

    R(t) = xi (E t^2 / rho)^(1/5)

xi depends only on gamma (Taylor 1950, Sedov 1959; von Neumann independently). For gamma = 5/3,
the value used throughout GIZMO's adiabatic tests, xi = 1.15167. The energy divides between
thermal and kinetic in a fixed ratio behind the front, also a function of gamma alone:

    gamma = 5/3:   E_th / E = 0.717,   E_kin / E = 0.283

and the strong-shock density jump is (gamma+1)/(gamma-1) = 4.

Validity, which matters more than the formula: the solution holds once the swept mass greatly
exceeds the ejecta mass (so the blast has forgotten its initial mass) and before radiative losses
set in (so E is conserved). Both bounds are checkable from a run -- see self_similar_window().
"""

MSUN_G = 1.98892e33            # GIZMO's UnitMass_in_g 1.989e43 / 1e10, as the params carry it
PC_CM = 3.085678e18            # UnitLength_in_cm 3.085678e21 is a kpc
KPC_CM = 3.085678e21
KM_S = 1.0e5                   # UnitVelocity_in_cm_per_s
M_PROTON_G = 1.67262192e-24
YR_S = 3.1557e7                # Julian year
E_SN_ERG = 1.0e51              # the hardcoded supernova energy on both branches, by design

# Time unit of the code's kpc / (km/s) system: 3.085678e21 / 1e5 s = 0.9778 Gyr
UNIT_TIME_S = KPC_CM / KM_S

# xi(gamma) for a three-dimensional point explosion. Tabulated values; 5/3 is the one the
# adiabatic feedback tests run at (RESOLVEDISM_ADIABATIC_NOCOOL, GAMMA_DEFAULT 5/3).
XI = {
    5.0 / 3.0: 1.15167,
    1.4: 1.03300,
}

# The partition behind the self-similar front, gamma = 5/3.
F_THERMAL = 0.717
F_KINETIC = 0.283


def xi_of(gamma=5.0 / 3.0):
    """The dimensionless constant for this gamma; KeyError if it is not tabulated."""
    for g, v in XI.items():
        if abs(g - gamma) < 1.0e-9:
            return v
    raise KeyError('no tabulated xi for gamma = %r; add it with its source' % gamma)


def density_from_nH(n_H, X_H=0.7236):
    """Mass density in g/cm^3 from a hydrogen number density in cm^-3.

    X_H is the hydrogen mass fraction. The Stella ICs set it from the metallicity: at 0.1 Zsun,
    1 - Y - Z = 1 - 0.275 - 0.1*0.014 = 0.7236, which is the default here. Pass the run's own
    value rather than trusting this default when it matters at the per-cent level: at solar Z the
    fraction is 0.711, a 1.8% difference in rho and so 0.36% in R.
    """
    return n_H * M_PROTON_G / X_H


def shock_radius_cm(E_erg, rho_g_cm3, t_s, gamma=5.0 / 3.0):
    """R(t) = xi (E t^2 / rho)^(1/5), in cm. t is measured FROM THE EXPLOSION, not from t=0."""
    if t_s <= 0.0:
        return 0.0
    return xi_of(gamma) * (E_erg * t_s * t_s / rho_g_cm3) ** 0.2


def shock_radius_pc(E_erg, rho_g_cm3, t_s, gamma=5.0 / 3.0):
    return shock_radius_cm(E_erg, rho_g_cm3, t_s, gamma) / PC_CM


def shock_speed_cm_s(E_erg, rho_g_cm3, t_s, gamma=5.0 / 3.0):
    """dR/dt = (2/5) R/t."""
    return 0.4 * shock_radius_cm(E_erg, rho_g_cm3, t_s, gamma) / t_s


def swept_mass_msun(rho_g_cm3, r_cm):
    """The mass inside the shock: (4/3) pi r^3 rho."""
    return (4.0 / 3.0) * 3.141592653589793 * r_cm ** 3 * rho_g_cm3 / MSUN_G


def code_time_to_s(t_code):
    return t_code * UNIT_TIME_S


def self_similar_window(rho_g_cm3, m_ej_msun, box_half_pc, E_erg=E_SN_ERG,
                        sweep_factor=100.0, box_fraction=0.3, gamma=5.0 / 3.0):
    """(t_min, t_max) in seconds where a Sedov comparison is defensible, or (None, None).

    t_min: the swept mass reaches sweep_factor x the ejecta mass, so the blast has forgotten its
           initial mass distribution. 100 is strict; the measured stella_dev case reaches 338.
    t_max: the shock reaches box_fraction of the half-box, before the periodic images matter.
           0.3 is conservative; at 0.5 the shell is interacting with its own image.

    Radiative losses are NOT bounded here: these runs switch cooling off
    (RESOLVEDISM_ADIABATIC_NOCOOL), which is what makes the comparison clean. With cooling on,
    t_max must also stay below the shell-formation time and the whole exercise becomes the
    terminal-momentum question instead.
    """
    xi = xi_of(gamma)
    m_target_g = sweep_factor * m_ej_msun * MSUN_G
    r_min = ((3.0 * m_target_g) / (4.0 * 3.141592653589793 * rho_g_cm3)) ** (1.0 / 3.0)
    r_max = box_fraction * box_half_pc * PC_CM
    if r_max <= r_min:
        return None, None
    # invert R = xi (E t^2 / rho)^(1/5)  ->  t = sqrt(rho (R/xi)^5 / E)
    t_of = lambda r: (rho_g_cm3 * (r / xi) ** 5 / E_erg) ** 0.5
    return t_of(r_min), t_of(r_max)


def kinetic_fraction(dE_thermal, E_kinetic):
    """E_kin / (dE_th + E_kin) from a run's two energy books; compare with F_KINETIC.

    dE_thermal must be the CHANGE in internal energy since before the explosion: the gas starts
    with internal energy of its own (1.900010e-04 in the stella_dev case, against 3.79e-03
    deposited), and counting it makes the thermal share look larger than it is.
    """
    total = dE_thermal + E_kinetic
    return None if total <= 0.0 else E_kinetic / total
