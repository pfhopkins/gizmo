// Unit test: stellar-evolution table lookups (src/galaxy_sf/stellar_evolution_tables.h) and single-star band
// luminosities (src/galaxy_sf/single_star_luminosity_functions.h).
//   1. Off-grid (M, Z) wind release at death: phase-matched stbl_wind_cumulative reaches bilinear(elem_ej_wind_total)
//      to 1e-12 at t = lifetime_star (including late post-grid wind), whereas corner-clamped unscaled age leaves a shortfall.
//   2. stbl_v_wind and stbl_surface_abundance near death: phase-matched and held at the last alive grid entry ia when
//      log_age[ia + 1] > log10(lt_c), so neither blends with post-death 0.0 and sum_k surface_abundance == 1.0.
//   3. 2D stbl_type_ia_yield(T, logZ, k): linear interpolation in logZ with clamping outside the grid.
//   4. stbl_death_ejecta closure: WINDS on and off, FSN/DBH Mej == 0, PISN M_rem == 0, M_rem + sum_k m_k == M_death.
//   5. single_star_band_luminosities_core and single_star_rt_band_luminosities_core: L_68 >= 0 under float32 rounding
//      (when log_L_FUV_M1 > log_L_FUV_total by a few ulps), and TreeCol vs M1 6-13.6 eV (G0) conservation.
// Both arms of GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP: tests 1, 2 and 4 (winds off) above run with the flag on (the Stella
// default in all Config_stella_*.sh); with it off (the bare non-Stella default) wind speed, surface abundances and cumulative wind
// must equal stella_dev's lookups without
// the flag bit for bit (resolvedism_wind_lookup.h, resolvedism_stellar_tables.cc at c550ee584, copied below as the reference),
// the late-wind release to elem_ej_wind_total is there without the flag too, and the death closure holds with WINDS on and off.
#include "test_harness.h"
#include <cmath>
#include <cstring>
#include <math.h>
#include <string> /* the tables header includes it: inside the namespaces below it would land in them */
#include <vector>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif
#define DMIN(a, b) ((a) < (b) ? (a) : (b))
#define DMAX(a, b) ((a) > (b) ? (a) : (b))
#define GRAVITY_G_CGS 6.67430e-8
#define SECONDS_PER_YEAR 3.15576e7
#define ELECTRONVOLT_IN_ERGS 1.602176634e-12
#define UNIT_DENSITY_IN_CGS 1.0
#define UNIT_LUM_IN_CGS 1.0e33
#define C_LIGHT_CODE 1.0
#define C_LIGHT_CODE_REDUCED 0.1

enum {
    SINGLE_STAR_BAND_PE, SINGLE_STAR_BAND_LW, SINGLE_STAR_BAND_68, SINGLE_STAR_BAND_NUV, SINGLE_STAR_BAND_OPT,
    SINGLE_STAR_BAND_ION_H0, SINGLE_STAR_BAND_ION_HE0, SINGLE_STAR_BAND_ION_HE1, SINGLE_STAR_BAND_ION_HE2,
    SINGLE_STAR_BAND_Q, SINGLE_STAR_NBANDS
};
enum {
    RT_FREQ_BIN_PHOTOELECTRIC = 0,
    RT_FREQ_BIN_LYMAN_WERNER = 1,
    RT_FREQ_BIN_NUV = 2,
    RT_FREQ_BIN_OPTICAL_NIR = 3,
    RT_FREQ_BIN_GENERIC_USER_FREQ = 4,
    N_RT_FREQ_BINS = 5
};

struct stub_all_data {
    double IMFSampleStellarMassCut;
    double Time;
    double rt_nu_eff_eV[N_RT_FREQ_BINS];
};
static stub_all_data All = {0.5, 0.0, {10.0, 12.4, 7.0, 2.0, 7.0}};

struct particle_data {
    int StarIdx;
    double StellarAge;
};
static inline double evaluate_time_since_t_initial_in_Gyr(double t_init) { return All.Time - t_init; }

namespace winds_on_ns {
#define GALSF_RESOLVEDISM
#define GALSF_RESOLVEDISM_STELLAR_TABLES
#define GALSF_RESOLVEDISM_WINDS
#define GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
#define GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES
#include "src/galaxy_sf/stellar_evolution_tables.h"
#include "src/galaxy_sf/single_star_luminosity_functions.h"
} // namespace winds_on_ns
using namespace winds_on_ns;

namespace winds_off_ns {
#undef STELLAR_EVOLUTION_TABLES_H
#undef GALSF_RESOLVEDISM_LUMINOSITY_FUNCTIONS_H
#undef GALSF_RESOLVEDISM_WINDS
#undef GALSF_RESOLVEDISM_TREECOL_PIXELS_STELLAR_BAND_FLUXES
#define GALSF_RESOLVEDISM_RT_TABLE_BANDS
#define RT_OPTICAL_NIR
#include "src/galaxy_sf/stellar_evolution_tables.h"
#include "src/galaxy_sf/single_star_luminosity_functions.h"
} // namespace winds_off_ns

namespace pm_off_ns { /* GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP off (the default), winds on */
#undef STELLAR_EVOLUTION_TABLES_H
#undef GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP
#define GALSF_RESOLVEDISM_WINDS
#include "src/galaxy_sf/stellar_evolution_tables.h"
} // namespace pm_off_ns

namespace pm_off_nowinds_ns { /* GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP off, winds off */
#undef STELLAR_EVOLUTION_TABLES_H
#undef GALSF_RESOLVEDISM_WINDS
#include "src/galaxy_sf/stellar_evolution_tables.h"
} // namespace pm_off_nowinds_ns

struct SyntheticTables {
    std::vector<double> log_Z, log_M, log_age;
    std::vector<double> lifetime_yr, remnant_mass, t_PMS;
    std::vector<int> remnant_type;
    std::vector<double> elem_ej_SN_mass, elem_ej_AGB_mass, elem_ej_wind_total, type_ia_yields;
    std::vector<float> v_wind, surface_abundances, elem_ej_wind_cumulative;
    std::vector<float> log_L_LW, log_L_FUV_total, log_L_FUV_M1, log_L_NUV, log_L_OPT_NIR, log_L_bol;
    std::vector<float> log_Q_ion, log_L_ion_tot, log_L_ion_H0, log_L_ion_He0, log_L_ion_He1, log_L_ion_He2;

    SyntheticTables()
        : log_Z(STBL_NZ), log_M(STBL_NM), log_age(STBL_NAGE),
          lifetime_yr(STBL_NZ * STBL_NM), remnant_mass(STBL_NZ * STBL_NM), t_PMS(STBL_NZ * STBL_NM, 1.0e5),
          remnant_type(STBL_NZ * STBL_NM, REM_CCSN),
          elem_ej_SN_mass(STBL_NZ * STBL_NM * STBL_NELEM, 0.0),
          elem_ej_AGB_mass(STBL_NZ * STBL_NM * STBL_NELEM, 0.0),
          elem_ej_wind_total(STBL_NZ * STBL_NM * STBL_NELEM, 0.0),
          type_ia_yields(STBL_NZ * STBL_NELEM, 0.0),
          v_wind((size_t)STBL_NZ * STBL_NM * STBL_NAGE, 0.0f),
          surface_abundances((size_t)STBL_NZ * STBL_NM * STBL_NAGE * STBL_NELEM, 0.0f),
          elem_ej_wind_cumulative((size_t)STBL_NZ * STBL_NM * STBL_NAGE * STBL_NELEM, 0.0f),
          log_L_LW((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_FUV_total((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_FUV_M1((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_NUV((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_OPT_NIR((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_bol((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_Q_ion((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_ion_tot((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_ion_H0((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_ion_He0((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_ion_He1((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f),
          log_L_ion_He2((size_t)STBL_NZ * STBL_NM * STBL_NAGE, -99.0f)
    {
        for(int iz = 0; iz < STBL_NZ; iz++) {log_Z[iz] = -4.0 + iz * (2.8 / (STBL_NZ - 1));}
        for(int im = 0; im < STBL_NM; im++) {log_M[im] = -1.0 + im * (3.5 / (STBL_NM - 1));}
        for(int ia = 0; ia < STBL_NAGE; ia++) {log_age[ia] = 2.0 + ia * (8.5 / (STBL_NAGE - 1));}

        // Populate realistic massive-star tracks with distinct lifetimes across (Z, M), late post-grid wind,
        // zeroed post-death v_wind and surface_abundances (as stella-tables _tau_to_age writes above log_lifetime),
        // Z-dependent Gronow+21-style Ia yields, and closed per-cell mass budgets.
        for(int iz = 0; iz < STBL_NZ; iz++) {
            double Z = std::pow(10.0, log_Z[iz]);
            // Z-dependent Ia yields: Fe decreases slightly with Z while Ni and Mn increase linearly in logZ
            double m_fe = 0.64 - 0.02 * (log_Z[iz] + 4.0);
            double m_ni = 0.02 + 0.015 * (log_Z[iz] + 4.0);
            double m_si = 0.22;
            type_ia_yields[iz * STBL_NELEM + ELEM_Fe] = m_fe;
            type_ia_yields[iz * STBL_NELEM + ELEM_Ni] = m_ni;
            type_ia_yields[iz * STBL_NELEM + ELEM_Si] = m_si;
            type_ia_yields[iz * STBL_NELEM + ELEM_O]  = 1.0413 - m_fe - m_ni - m_si;

            for(int im = 0; im < STBL_NM; im++) {
                double M = std::pow(10.0, log_M[im]);
                int inode = STBL_IDX2(iz, im);
                // Steep lifetime variation with M and weak variation with Z, landing deliberately mid-age-step
                double lt = (M < 2.0) ? 5.0e9 * std::pow(M, -2.5) : 3.2e7 * std::pow(M / 8.0, -1.65) * (1.0 + 0.08 * (log_Z[iz] + 2.0));
                lt = DMAX(3.0e6, DMIN(1.0e10, lt));
                if(M >= 25.0) {lt = 8.0e6 * std::pow(M / 25.0, -0.85) * (1.0 - 0.05 * (log_Z[iz] + 2.0));}
                lifetime_yr[inode] = lt;
                double llt = std::log10(lt);

                int rt = REM_CCSN;
                if(M < 8.0) rt = REM_WD;
                else if(M >= 35.0 && M < 55.0) rt = REM_FSN;
                else if(M >= 140.0 && M < 260.0) rt = REM_PISN;
                else if(M >= 260.0) rt = REM_DBH;
                remnant_type[inode] = rt;

                // Total wind mass (with ~25% of it lost in the last age interval between ia_last and llt!)
                double w_tot = (M >= 8.0) ? (0.45 * M * (0.4 + 0.6 * std::pow(Z / 0.014, 0.4))) : (0.15 * M);
                w_tot = DMIN(w_tot, 0.65 * M);
                double x_h = 0.72 - 0.5 * Z, x_he = 0.28 - 0.5 * Z, x_o = 0.6 * Z, x_fe = 0.4 * Z;
                double w_elem[STBL_NELEM] = {0};
                w_elem[ELEM_H] = w_tot * x_h; w_elem[ELEM_He] = w_tot * x_he;
                w_elem[ELEM_O] = w_tot * x_o; w_elem[ELEM_Fe] = w_tot * x_fe;
                for(int k = 0; k < STBL_NELEM; k++) {elem_ej_wind_total[inode * STBL_NELEM + k] = w_elem[k];}

                double m_pre = M - w_tot;
                if(rt == REM_WD) {
                    remnant_mass[inode] = DMIN(0.55 + 0.08 * M, 0.9 * m_pre);
                    double mej = m_pre - remnant_mass[inode];
                    elem_ej_AGB_mass[inode * STBL_NELEM + ELEM_H]  = 0.68 * mej;
                    elem_ej_AGB_mass[inode * STBL_NELEM + ELEM_He] = 0.30 * mej;
                    elem_ej_AGB_mass[inode * STBL_NELEM + ELEM_C]  = 0.02 * mej;
                } else if(rt == REM_FSN || rt == REM_DBH) {
                    remnant_mass[inode] = m_pre; // zero SN ejecta
                } else if(rt == REM_PISN) {
                    remnant_mass[inode] = 0.0; // complete disruption
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_He] = 0.35 * m_pre;
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_O]  = 0.40 * m_pre;
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_Si] = 0.15 * m_pre;
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_Fe] = 0.10 * m_pre;
                } else {
                    remnant_mass[inode] = 1.4 + 0.05 * M;
                    double mej = m_pre - remnant_mass[inode];
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_H]  = 0.55 * mej;
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_He] = 0.30 * mej;
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_O]  = 0.12 * mej;
                    elem_ej_SN_mass[inode * STBL_NELEM + ELEM_Fe] = 0.03 * mej;
                }

                // Fill age-dependent arrays: alive for log_age <= llt, post-death 0 for v_wind and surface_abundances,
                // and cumulative wind holding w_total past death, with 25% of wind occurring between ia_last and llt.
                int ia_last = 0;
                for(int ia = 0; ia < STBL_NAGE; ia++) {if(log_age[ia] <= llt) ia_last = ia;}
                double la_last = log_age[ia_last];
                for(int ia = 0; ia < STBL_NAGE; ia++) {
                    size_t i3 = STBL_IDX3(iz, im, ia);
                    if(log_age[ia] <= llt) {
                        double tau = std::pow(10.0, log_age[ia] - llt); // fraction of lifetime in (0, 1]
                        double tau_last = std::pow(10.0, la_last - llt);
                        // Smooth wind profile up to 0.75 * w_tot at ia_last (the remaining 0.25 * w_tot is late WR/RSG wind!)
                        double frac = 0.75 * (tau / DMAX(tau_last, 1e-30));
                        v_wind[i3] = (float)(1800.0 + 900.0 * tau + 200.0 * (log_M[im] - 1.0));
                        // Surface abundances sum to 1.0 at every alive grid point
                        double sh = 0.70 - 0.20 * tau, she = 0.28 + 0.20 * tau, so = 0.012, sfe = 0.008;
                        surface_abundances[STBL_IDX4(iz, im, ia, ELEM_H)]  = (float)sh;
                        surface_abundances[STBL_IDX4(iz, im, ia, ELEM_He)] = (float)she;
                        surface_abundances[STBL_IDX4(iz, im, ia, ELEM_O)]  = (float)so;
                        surface_abundances[STBL_IDX4(iz, im, ia, ELEM_Fe)] = (float)sfe;
                        for(int k = 0; k < STBL_NELEM; k++) {
                            elem_ej_wind_cumulative[STBL_IDX4(iz, im, ia, k)] = (float)(frac * w_elem[k]);
                        }
                        // Band luminosities: deliberately set log_L_FUV_M1 2 float32 ulps ABOVE log_L_FUV_total at high mass
                        // to exercise float32 rounding where 8-13.6 eV nearly equals 6-13.6 eV in hot stars!
                        float l_fuv = 38.5f + 1.8f * (float)log_M[im];
                        log_L_FUV_total[i3] = l_fuv;
                        log_L_FUV_M1[i3]    = (M > 20.0) ? std::nextafter(l_fuv, 100.0f) : (l_fuv - 0.12f);
                        log_L_LW[i3]        = l_fuv - 0.45f;
                        log_L_NUV[i3]       = l_fuv - 0.20f;
                        log_L_OPT_NIR[i3]   = l_fuv - 0.30f;
                        log_L_bol[i3]       = l_fuv + 0.60f;
                    } else {
                        // Post-death grid entries: v_wind = 0, surface_abundances = 0, wind_cumulative = float(w_elem)
                        v_wind[i3] = 0.0f;
                        for(int k = 0; k < STBL_NELEM; k++) {
                            surface_abundances[STBL_IDX4(iz, im, ia, k)] = 0.0f;
                            elem_ej_wind_cumulative[STBL_IDX4(iz, im, ia, k)] = (float)w_elem[k];
                        }
                    }
                }
            }
        }
    }

    StellarTablesView view() const {
        StellarTablesView v; std::memset(&v, 0, sizeof(v));
        v.log_Z = log_Z.data(); v.log_M = log_M.data(); v.log_age = log_age.data();
        v.lifetime_yr = lifetime_yr.data(); v.remnant_mass = remnant_mass.data(); v.t_PMS = t_PMS.data();
        v.remnant_type = remnant_type.data();
        v.elem_ej_SN_mass = elem_ej_SN_mass.data(); v.elem_ej_AGB_mass = elem_ej_AGB_mass.data();
        v.elem_ej_wind_total = elem_ej_wind_total.data();
        v.type_ia_yields = type_ia_yields.data();
        v.v_wind = v_wind.data();
        v.surface_abundances = surface_abundances.data();
        v.elem_ej_wind_cumulative = elem_ej_wind_cumulative.data();
        v.log_L_LW = log_L_LW.data(); v.log_L_FUV_total = log_L_FUV_total.data(); v.log_L_FUV_M1 = log_L_FUV_M1.data();
        v.log_L_NUV = log_L_NUV.data(); v.log_L_OPT_NIR = log_L_OPT_NIR.data(); v.log_L_bol = log_L_bol.data();
        v.log_Q_ion = log_Q_ion.data(); v.log_L_ion_tot = log_L_ion_tot.data();
        v.log_L_ion_H0 = log_L_ion_H0.data(); v.log_L_ion_He0 = log_L_ion_He0.data();
        v.log_L_ion_He1 = log_L_ion_He1.data(); v.log_L_ion_He2 = log_L_ion_He2.data();
        return v;
    }

    template <class V> V view_as() const { /* the same tables as the view of another build of the header */
        V v; std::memset(&v, 0, sizeof(v));
        v.log_Z = log_Z.data(); v.log_M = log_M.data(); v.log_age = log_age.data();
        v.lifetime_yr = lifetime_yr.data(); v.remnant_mass = remnant_mass.data(); v.t_PMS = t_PMS.data();
        v.remnant_type = remnant_type.data();
        v.elem_ej_SN_mass = elem_ej_SN_mass.data(); v.elem_ej_AGB_mass = elem_ej_AGB_mass.data();
        v.elem_ej_wind_total = elem_ej_wind_total.data(); v.type_ia_yields = type_ia_yields.data();
        v.v_wind = v_wind.data(); v.surface_abundances = surface_abundances.data();
        v.elem_ej_wind_cumulative = elem_ej_wind_cumulative.data();
        return v;
    }

    winds_off_ns::StellarTablesView view_winds_off() const {
        winds_off_ns::StellarTablesView v; std::memset(&v, 0, sizeof(v));
        v.log_Z = log_Z.data(); v.log_M = log_M.data(); v.log_age = log_age.data();
        v.lifetime_yr = lifetime_yr.data(); v.remnant_mass = remnant_mass.data(); v.t_PMS = t_PMS.data();
        v.remnant_type = remnant_type.data();
        v.elem_ej_SN_mass = elem_ej_SN_mass.data(); v.elem_ej_AGB_mass = elem_ej_AGB_mass.data();
        v.elem_ej_wind_total = elem_ej_wind_total.data();
        v.type_ia_yields = type_ia_yields.data();
        v.v_wind = v_wind.data();
        v.surface_abundances = surface_abundances.data();
        v.elem_ej_wind_cumulative = elem_ej_wind_cumulative.data();
        v.log_L_LW = log_L_LW.data(); v.log_L_FUV_total = log_L_FUV_total.data(); v.log_L_FUV_M1 = log_L_FUV_M1.data();
        v.log_L_NUV = log_L_NUV.data(); v.log_L_OPT_NIR = log_L_OPT_NIR.data(); v.log_L_bol = log_L_bol.data();
        v.log_Q_ion = log_Q_ion.data(); v.log_L_ion_tot = log_L_ion_tot.data();
        v.log_L_ion_H0 = log_L_ion_H0.data(); v.log_L_ion_He0 = log_L_ion_He0.data();
        v.log_L_ion_He1 = log_L_ion_He1.data(); v.log_L_ion_He2 = log_L_ion_He2.data();
        return v;
    }
};

// Old unscaled corner-clamped lookup (demonstrates Finding A1 on the identical synthetic table!)
static double legacy_unscaled_wind_cumulative(const StellarTablesView &T, double logM, double logZ, double log_age, int elem)
{
    int iz, im; double fz, fm; stbl_idx_ZM(T, logM, logZ, &iz, &fz, &im, &fm);
    double corners[4];
    const int iz_c[4] = {iz, iz, iz + 1, iz + 1}, im_c[4] = {im, im + 1, im, im + 1};
    for(int c = 0; c < 4; c++) {
        double lt = T.lifetime_yr[STBL_IDX2(iz_c[c], im_c[c])];
        double log_age_c = (lt > 0 && std::pow(10.0, log_age) > lt) ? std::log10(lt) : log_age;
        int ia_c; double fa_c;
        stbl_idx_bsearch(T.log_age, STBL_NAGE, log_age_c, &ia_c, &fa_c);
        double v0 = T.elem_ej_wind_cumulative[STBL_IDX4(iz_c[c], im_c[c], ia_c, elem)];
        double v1 = T.elem_ej_wind_cumulative[STBL_IDX4(iz_c[c], im_c[c], ia_c + 1, elem)];
        corners[c] = v0 * (1.0 - fa_c) + v1 * fa_c;
    }
    return ((corners[0] * (1.0 - fm) + corners[1] * fm) * (1.0 - fz)
          + (corners[2] * (1.0 - fm) + corners[3] * fm) * fz);
}

TEST_CASE("A1: off-grid (M, Z) wind cumulative at death equals bilinear(elem_ej_wind_total) to 1e-12") {
    SyntheticTables S;
    StellarTablesView T = S.view();

    double max_rel_err = 0.0, max_legacy_shortfall = 0.0;
    int n_samples = 0;
    for(double M : {9.3, 14.7, 23.6, 32.4, 37.4, 68.5, 115.2}) {
        for(double Z : {0.00015, 0.0014, 0.0095, 0.014, 0.024}) {
            double logM = std::log10(M), logZ = std::log10(Z);
            double lt_star = stbl_interp2d(T, T.lifetime_yr, logM, logZ);
            double log_end = std::log10(lt_star);

            double delivered = 0.0, expected = 0.0, legacy = 0.0;
            int iz, im; double fz, fm; stbl_idx_ZM(T, logM, logZ, &iz, &fz, &im, &fm);
            for(int k = 0; k < STBL_NELEM; k++) {
                double w_got = stbl_wind_cumulative(T, logM, logZ, log_end, k);
                double w_exp = (1 - fz) * (1 - fm) * T.elem_ej_wind_total[STBL_IDX2(iz, im) * STBL_NELEM + k]
                             + (1 - fz) * fm       * T.elem_ej_wind_total[STBL_IDX2(iz, im + 1) * STBL_NELEM + k]
                             + fz       * (1 - fm) * T.elem_ej_wind_total[STBL_IDX2(iz + 1, im) * STBL_NELEM + k]
                             + fz       * fm       * T.elem_ej_wind_total[STBL_IDX2(iz + 1, im + 1) * STBL_NELEM + k];
                CHECK_CLOSE(w_got, w_exp, 1e-12 * DMAX(1.0, w_exp));
                // Past death (1.5 * lt_star), cumulative wind stays clamped at w_exp
                double w_past = stbl_wind_cumulative(T, logM, logZ, std::log10(1.5 * lt_star), k);
                CHECK_CLOSE(w_past, w_exp, 1e-12 * DMAX(1.0, w_exp));
                // Monotonic during the late-wind ramp [0.98 * lt_star -> lt_star]
                double w_98 = stbl_wind_cumulative(T, logM, logZ, std::log10(0.98 * lt_star), k);
                double w_99 = stbl_wind_cumulative(T, logM, logZ, std::log10(0.99 * lt_star), k);
                CHECK(w_98 <= w_99 + 1e-14 && w_99 <= w_got + 1e-14);

                delivered += w_got;
                expected  += w_exp;
                legacy    += legacy_unscaled_wind_cumulative(T, logM, logZ, log_end, k);
            }
            max_rel_err = DMAX(max_rel_err, std::fabs(delivered - expected) / DMAX(expected, 1e-30));
            max_legacy_shortfall = DMAX(max_legacy_shortfall, expected - legacy);
            n_samples++;
        }
    }
    std::printf("  off-grid wind at death (%d stars): max |delivered/bilinear(total) - 1| = %.3e (legacy shortfall up to %.2f Msun)\n",
                n_samples, max_rel_err, max_legacy_shortfall);
    CHECK(max_rel_err < 1e-12);
    CHECK(max_legacy_shortfall > 1.0); // proves unscaled corner clamping fails on this exact synthetic grid
}

TEST_CASE("B3: stbl_v_wind and stbl_surface_abundance near death never blend with post-death 0.0") {
    SyntheticTables S;
    StellarTablesView T = S.view();

    double worst_surf_sum_err = 0.0, min_v_wind = 1e30;
    for(double M : {12.3, 25.0, 32.4, 48.7, 92.1}) {
        for(double Z : {0.0004, 0.008, 0.014, 0.025}) {
            double logM = std::log10(M), logZ = std::log10(Z);
            double lt_star = stbl_interp2d(T, T.lifetime_yr, logM, logZ);
            for(double frac : {0.90, 0.99, 0.999, 0.999999, 1.0, 1.2}) {
                double la = std::log10(frac * lt_star);
                double vw = stbl_v_wind(T, logM, logZ, la);
                min_v_wind = DMIN(min_v_wind, vw);
                CHECK(vw > 2500.0); // every alive massive corner has v_wind > 2700 km/s near death; blending with 0 would drop it!

                double sum_surf = 0.0;
                for(int k = 0; k < STBL_NELEM; k++) {
                    double sk = stbl_surface_abundance(T, logM, logZ, la, k);
                    CHECK(sk >= 0.0);
                    sum_surf += sk;
                }
                worst_surf_sum_err = DMAX(worst_surf_sum_err, std::fabs(sum_surf - 1.0));
                CHECK_CLOSE(sum_surf, 1.0, 1e-6);
            }
        }
    }
    std::printf("  near/at death: min v_wind = %.1f km/s (> 2500), max |sum_k surface_abundance - 1| = %.3e\n",
                min_v_wind, worst_surf_sum_err);
}

TEST_CASE("2D stbl_type_ia_yield(T, logZ, k): exact at nodes, linear in logZ, clamped off-grid") {
    SyntheticTables S;
    StellarTablesView T = S.view();

    // Exact at grid nodes and clamped below/above
    for(int k = 0; k < STBL_NELEM; k++) {
        CHECK_CLOSE(stbl_type_ia_yield(T, S.log_Z[0] - 1.5, k), S.type_ia_yields[0 * STBL_NELEM + k], 1e-15);
        CHECK_CLOSE(stbl_type_ia_yield(T, S.log_Z[STBL_NZ - 1] + 1.0, k), S.type_ia_yields[(STBL_NZ - 1) * STBL_NELEM + k], 1e-15);
    }
    for(int iz = 0; iz < STBL_NZ - 1; iz++) {
        double f = 0.37;
        double logZ = (1.0 - f) * S.log_Z[iz] + f * S.log_Z[iz + 1];
        double tot = 0.0;
        for(int k = 0; k < STBL_NELEM; k++) {
            double want = (1.0 - f) * S.type_ia_yields[iz * STBL_NELEM + k] + f * S.type_ia_yields[(iz + 1) * STBL_NELEM + k];
            double got  = stbl_type_ia_yield(T, logZ, k);
            CHECK_CLOSE(got, want, 1e-15);
            tot += got;
        }
        CHECK_CLOSE(tot, 1.0413, 1e-13);
    }
    CHECK(stbl_type_ia_yield(T, -2.0, -1) == 0.0);
    CHECK(stbl_type_ia_yield(T, -2.0, STBL_NELEM) == 0.0);
}

TEST_CASE("stbl_death_ejecta closure: WINDS on & off, FSN/DBH Mej == 0, PISN M_rem == 0") {
    SyntheticTables S;
    StellarTablesView T_on = S.view();
    winds_off_ns::StellarTablesView T_off = S.view_winds_off();

    // Test across WD, CCSN, FSN, PISN, DBH (both inside uniform-rt cells and across rt boundaries)
    for(double M : {3.2, 7.8, 14.7, 37.4, 42.0, 185.0, 290.0}) {
        for(double Z : {0.0005, 0.014}) {
            double logM = std::log10(M), logZ = std::log10(Z);
            int rt = stbl_remnant_type(T_on, logM, logZ);

            // WINDS on: star arrives at death with M_death = M - wind_delivered
            double w_deliv = 0.0;
            double lt = stbl_interp2d(T_on, T_on.lifetime_yr, logM, logZ);
            for(int k = 0; k < STBL_NELEM; k++) {w_deliv += stbl_wind_cumulative(T_on, logM, logZ, std::log10(lt), k);}
            double M_death_on = M - w_deliv;
            double mk_on[STBL_NELEM] = {0};
            double rem_on = stbl_death_ejecta(T_on, logM, logZ, M_death_on, mk_on);
            double sum_on = 0.0;
            for(int k = 0; k < STBL_NELEM; k++) {CHECK(mk_on[k] >= 0.0); sum_on += mk_on[k];}
            CHECK_CLOSE(rem_on + sum_on, M_death_on, 1e-13 * M);
            if(rt == REM_FSN || rt == REM_DBH) {CHECK_CLOSE(sum_on, 0.0, 1e-15);}
            if(rt == REM_PISN) {CHECK_CLOSE(rem_on, 0.0, 1e-15); CHECK_CLOSE(sum_on, M_death_on, 1e-13 * M);}

            // WINDS off: star arrives at death with full birth mass M; FSN/DBH return lifetime winds at death, PISN M_rem == 0
            double mk_off[STBL_NELEM] = {0};
            double rem_off = winds_off_ns::stbl_death_ejecta(T_off, logM, logZ, M, mk_off);
            double sum_off = 0.0;
            for(int k = 0; k < STBL_NELEM; k++) {CHECK(mk_off[k] >= 0.0); sum_off += mk_off[k];}
            CHECK_CLOSE(rem_off + sum_off, M, 1e-13 * M);
            if(rt == REM_PISN) {CHECK_CLOSE(rem_off, 0.0, 1e-15); CHECK_CLOSE(sum_off, M, 1e-13 * M);}
            if(rt == REM_FSN) {CHECK(sum_off > 0.0);} // without WINDS, lifetime winds leave at death
        }
    }
}

TEST_CASE("Band luminosities: L_68 >= 0 under float32 rounding & TreeCol vs M1 6-13.6 eV conservation") {
    SyntheticTables S;
    StellarTablesView T_tc = S.view();
    winds_off_ns::StellarTablesView T_rt = S.view_winds_off();

    double M_arr[2] = {40.0, 12.0}, Z_arr[2] = {0.014, 0.002};
    float rho_arr[2] = {100.0f, 100.0f};
    SingleStarRecordView R_tc = {M_arr, Z_arr, rho_arr};
    winds_off_ns::SingleStarRecordView R_rt = {M_arr, Z_arr, rho_arr};

    All.Time = 0.002; // 2 Myr since t=0 -> past t_PMS (0.1 Myr) and before lifetime (~5-18 Myr)
    particle_data pp[2] = {{1, 0.0}, {2, 0.0}};

    // Star 0 (40 Msun): synthetic table has log_L_FUV_M1 > log_L_FUV_total by 1 float32 ulp!
    // Before the fix, L_68 went negative; after the fix, L_68 is clamped at 0 and TreeCol == M1 6-13.6 eV.
    for(int i = 0; i < 2; i++) {
        double L[SINGLE_STAR_NBANDS], L_bol = 0.0;
        int ok = single_star_band_luminosities_core(T_tc, R_tc, pp, i, L, &L_bol);
        CHECK(ok == 1);
        CHECK(L[SINGLE_STAR_BAND_68] >= 0.0);
        CHECK(L[SINGLE_STAR_BAND_PE] >= 0.0);
        CHECK(L[SINGLE_STAR_BAND_NUV] >= 0.0);

        double lum_tc[N_RT_FREQ_BINS] = {0}, lum_rt[N_RT_FREQ_BINS] = {0};
        CHECK(single_star_rt_band_luminosities_core(T_tc, R_tc, i, 0, lum_tc, pp) == 1);
        CHECK(winds_off_ns::single_star_rt_band_luminosities_core(T_rt, R_rt, i, 0, lum_rt, pp) == 1);

        CHECK(lum_tc[RT_FREQ_BIN_GENERIC_USER_FREQ] >= 0.0);
        CHECK(lum_rt[RT_FREQ_BIN_NUV] >= 0.0);

        // Unreduced 6-13.6 eV (G0) luminosity in code units must agree to machine precision between TreeCol and M1!
        double g0_treecol = lum_tc[RT_FREQ_BIN_PHOTOELECTRIC] + lum_tc[RT_FREQ_BIN_GENERIC_USER_FREQ];
        double g0_m1      = (lum_rt[RT_FREQ_BIN_PHOTOELECTRIC] + lum_rt[RT_FREQ_BIN_NUV]) / (C_LIGHT_CODE_REDUCED / C_LIGHT_CODE);
        CHECK_CLOSE(g0_treecol, g0_m1, 1e-13 * g0_treecol);
    }
    // Star 0 specifically had log_L_FUV_M1 > log_L_FUV_total by 1 float32 ulp -> L_68 must be exact 0.0, not negative
    double L0[SINGLE_STAR_NBANDS], Lbol0 = 0.0;
    single_star_band_luminosities_core(T_tc, R_tc, pp, 0, L0, &Lbol0);
    CHECK(L0[SINGLE_STAR_BAND_68] == 0.0);
}

// ---- GALSF_RESOLVEDISM_TABLES_PHASE_MATCHED_LOOKUP off: stella_dev's lookups without the flag (c550ee584), copied as reference ----
static void sd_bsearch(const double *grid, int N, double val, int *i0, double *f)
{
    if(val <= grid[0])   { *i0 = 0;     *f = 0.0; return; }
    if(val >= grid[N-1]) { *i0 = N - 2; *f = 1.0; return; }
    int lo = 0, hi = N - 1;
    while(hi - lo > 1) { int mid = (lo + hi) / 2; if(grid[mid] <= val) lo = mid; else hi = mid; }
    *i0 = lo;
    *f  = (val - grid[lo]) / (grid[hi] - grid[lo]);
}
static double sd_cum_wind_star(const float *cum, int stride, const double *log_age, int N, double lifetime_yr, double total, double log_age_q)
{
    double llt = (lifetime_yr > 0) ? std::log10(lifetime_yr) : log_age[N - 1];
    double la = (log_age_q > llt) ? llt : log_age_q;
    int ia; double fa;
    sd_bsearch(log_age, N, la, &ia, &fa);
    double c0 = cum[(size_t)ia * stride];
    if(log_age[ia + 1] > llt && llt > log_age[ia])
        return c0 + (total - c0) * (la > log_age[ia] ? (la - log_age[ia]) / (llt - log_age[ia]) : 0.0);
    return c0 * (1 - fa) + cum[(size_t)(ia + 1) * stride] * fa;
}
static double sd_v_wind_star(const float *v, int stride, const double *log_age, int N, double lifetime_yr, double log_age_q)
{
    double llt = (lifetime_yr > 0) ? std::log10(lifetime_yr) : log_age[N - 1];
    int ia; double fa;
    sd_bsearch(log_age, N, log_age_q, &ia, &fa);
    if(log_age[ia + 1] > llt && llt > log_age[ia] && log_age_q <= llt)
        return v[(size_t)ia * stride];
    return v[(size_t)ia * stride] * (1 - fa) + v[(size_t)(ia + 1) * stride] * fa;
}
static double sd_v_wind(const SyntheticTables &S, double logM, double logZ, double log_age)
{
    int iz, im; double fz, fm;
    sd_bsearch(S.log_Z.data(), STBL_NZ, logZ, &iz, &fz); sd_bsearch(S.log_M.data(), STBL_NM, logM, &im, &fm);
    double c[2][2];
    for(int a = 0; a < 2; a++) for(int b = 0; b < 2; b++)
        c[a][b] = sd_v_wind_star(&S.v_wind[STBL_IDX3(iz + a, im + b, 0)], 1, S.log_age.data(), STBL_NAGE, S.lifetime_yr[STBL_IDX2(iz + a, im + b)], log_age);
    return (c[0][0]*(1-fm) + c[0][1]*fm)*(1-fz) + (c[1][0]*(1-fm) + c[1][1]*fm)*fz;
}
static double sd_surface_abundance(const SyntheticTables &S, double logM, double logZ, double log_age, int elem)
{
    int iz, im; double fz, fm;
    sd_bsearch(S.log_Z.data(), STBL_NZ, logZ, &iz, &fz); sd_bsearch(S.log_M.data(), STBL_NM, logM, &im, &fm);
    double corners[4]; int iz_c[4] = {iz, iz, iz+1, iz+1}, im_c[4] = {im, im+1, im, im+1};
    for(int c = 0; c < 4; c++) {
        double lt = S.lifetime_yr[STBL_IDX2(iz_c[c], im_c[c])];
        double log_age_c = (lt > 0 && std::pow(10.0, log_age) > lt) ? std::log10(lt) : log_age;
        int ia_c; double fa_c;
        sd_bsearch(S.log_age.data(), STBL_NAGE, log_age_c, &ia_c, &fa_c);
        double v0 = S.surface_abundances[STBL_IDX4(iz_c[c], im_c[c], ia_c,   elem)];
        double v1 = S.surface_abundances[STBL_IDX4(iz_c[c], im_c[c], ia_c+1, elem)];
        corners[c] = v0*(1-fa_c) + v1*fa_c;
    }
    double c0 = corners[0]*(1-fm) + corners[1]*fm, c1 = corners[2]*(1-fm) + corners[3]*fm;
    return c0*(1-fz) + c1*fz;
}
static double sd_wind_cumulative(const SyntheticTables &S, double logM, double logZ, double log_age, int elem)
{
    int iz, im; double fz, fm;
    sd_bsearch(S.log_Z.data(), STBL_NZ, logZ, &iz, &fz); sd_bsearch(S.log_M.data(), STBL_NM, logM, &im, &fm);
    double corners[4]; int iz_c[4] = {iz, iz, iz+1, iz+1}, im_c[4] = {im, im+1, im, im+1};
    for(int c = 0; c < 4; c++)
        corners[c] = sd_cum_wind_star(&S.elem_ej_wind_cumulative[STBL_IDX4(iz_c[c], im_c[c], 0, elem)], STBL_NELEM, S.log_age.data(), STBL_NAGE,
                                      S.lifetime_yr[STBL_IDX2(iz_c[c], im_c[c])], S.elem_ej_wind_total[STBL_IDX2(iz_c[c], im_c[c]) * STBL_NELEM + elem], log_age);
    double c0 = corners[0]*(1-fm) + corners[1]*fm, c1 = corners[2]*(1-fm) + corners[3]*fm;
    return c0*(1-fz) + c1*fz;
}

TEST_CASE("flag off: v_wind, surface abundances and cumulative wind equal stella_dev's lookups without the flag, bit for bit") {
    SyntheticTables S;
    pm_off_ns::StellarTablesView T = S.view_as<pm_off_ns::StellarTablesView>();
    StellarTablesView T_on = S.view();
    int n = 0, n_differ_from_on = 0;
    for(double M : {0.3, 1.0, 3.2, 9.3, 14.7, 23.6, 25.0, 32.4, 48.7, 68.5, 115.2, 185.0, 290.0}) {
        for(double Z : {0.00005, 0.00015, 0.0014, 0.0095, 0.014, 0.024, 0.2}) {
            double logM = std::log10(M), logZ = std::log10(Z);
            double lt_star = stbl_interp2d(T_on, T_on.lifetime_yr, logM, logZ);
            for(double frac : {1.0e-3, 0.1, 0.5, 0.9, 0.98, 0.99, 0.999, 1.0, 1.001, 1.2, 3.0}) {
                double la = std::log10(frac * lt_star);
                CHECK(pm_off_ns::stbl_v_wind(T, logM, logZ, la) == sd_v_wind(S, logM, logZ, la));
                if(pm_off_ns::stbl_v_wind(T, logM, logZ, la) != stbl_v_wind(T_on, logM, logZ, la)) {n_differ_from_on++;}
                for(int k = 0; k < STBL_NELEM; k++) {
                    CHECK(pm_off_ns::stbl_surface_abundance(T, logM, logZ, la, k) == sd_surface_abundance(S, logM, logZ, la, k));
                    CHECK(pm_off_ns::stbl_wind_cumulative(T, logM, logZ, la, k) == sd_wind_cumulative(S, logM, logZ, la, k));
                }
                n++;
            }
        }
    }
    std::printf("  flag off: %d (M, Z, age) points equal to stella_dev's lookups; v_wind differs from the flag-on arm at %d of them\n", n, n_differ_from_on);
    CHECK(n_differ_from_on > 0); /* the flag changes the lookup */
}

TEST_CASE("flag off: the late wind is released without the flag (grid star at death: elem_ej_wind_total)") {
    SyntheticTables S;
    pm_off_ns::StellarTablesView T = S.view_as<pm_off_ns::StellarTablesView>();
    double max_rel = 0, max_late = 0;
    for(int iz = 0; iz < STBL_NZ; iz += 3) {
        for(int im = 40; im < STBL_NM; im += 7) {
            int inode = STBL_IDX2(iz, im);
            double llt = std::log10(S.lifetime_yr[inode]);
            for(int k = 0; k < STBL_NELEM; k++) {
                double w_tot = S.elem_ej_wind_total[inode * STBL_NELEM + k];
                double w_end = pm_off_ns::stbl_wind_cumulative(T, S.log_M[im], S.log_Z[iz], llt, k);
                double w_past = pm_off_ns::stbl_wind_cumulative(T, S.log_M[im], S.log_Z[iz], llt + 0.3, k);
                CHECK_CLOSE(w_end, w_tot, 1e-12 * DMAX(1.0, w_tot));
                CHECK_CLOSE(w_past, w_tot, 1e-12 * DMAX(1.0, w_tot));
                if(w_tot > 0) {max_rel = DMAX(max_rel, std::fabs(w_end / w_tot - 1));}
                int ia_last = 0; for(int ia = 0; ia < STBL_NAGE; ia++) {if(S.log_age[ia] <= llt) ia_last = ia;}
                max_late = DMAX(max_late, w_tot - S.elem_ej_wind_cumulative[STBL_IDX4(iz, im, ia_last, k)]); /* what the ramp adds */
            }
        }
    }
    std::printf("  flag off: grid stars at death deliver elem_ej_wind_total to %.3e (late wind released: up to %.2f Msun per element)\n", max_rel, max_late);
    CHECK(max_late > 0.1);
}

TEST_CASE("flag off: stbl_death_ejecta closure, WINDS on and off; without WINDS the death adds the cumulative wind at the lifetime (stella_dev)") {
    SyntheticTables S;
    pm_off_ns::StellarTablesView T_on = S.view_as<pm_off_ns::StellarTablesView>();
    pm_off_nowinds_ns::StellarTablesView T_off = S.view_as<pm_off_nowinds_ns::StellarTablesView>();
    for(double M : {3.2, 7.8, 14.7, 37.4, 42.0, 185.0, 290.0}) {
        for(double Z : {0.0005, 0.014}) {
            double logM = std::log10(M), logZ = std::log10(Z);
            int rt = pm_off_ns::stbl_remnant_type(T_on, logM, logZ);
            double lt = pm_off_ns::stbl_interp2d(T_on, T_on.lifetime_yr, logM, logZ), w_deliv = 0;
            for(int k = 0; k < STBL_NELEM; k++) {w_deliv += pm_off_ns::stbl_wind_cumulative(T_on, logM, logZ, std::log10(lt), k);}
            double mk_on[STBL_NELEM] = {0}, sum_on = 0;
            double rem_on = pm_off_ns::stbl_death_ejecta(T_on, logM, logZ, M - w_deliv, mk_on);
            for(int k = 0; k < STBL_NELEM; k++) {CHECK(mk_on[k] >= 0.0); sum_on += mk_on[k];}
            CHECK_CLOSE(rem_on + sum_on, M - w_deliv, 1e-13 * M);
            if(rt == REM_FSN || rt == REM_DBH) {CHECK_CLOSE(sum_on, 0.0, 1e-15);}
            if(rt == REM_PISN) {CHECK_CLOSE(rem_on, 0.0, 1e-15);}
            double mk_off[STBL_NELEM] = {0}, sum_off = 0;
            double rem_off = pm_off_nowinds_ns::stbl_death_ejecta(T_off, logM, logZ, M, mk_off);
            for(int k = 0; k < STBL_NELEM; k++) {CHECK(mk_off[k] >= 0.0); sum_off += mk_off[k];}
            CHECK_CLOSE(rem_off + sum_off, M, 1e-13 * M);
            if(rt == REM_PISN) {CHECK_CLOSE(rem_off, 0.0, 1e-15);}
            if(rt == REM_FSN) {CHECK(sum_off > 0.0);}
        }
    }
    /* one grid star: its death fractions hold the cumulative wind at its lifetime, as stella_dev's stbl_build_death_fractions */
    int iz = 4, im = 70, inode = STBL_IDX2(iz, im);
    double e[STBL_NELEM]; pm_off_nowinds_ns::stbl_death_fractions(T_off, inode, e);
    double log_end = std::log10(DMAX(S.lifetime_yr[inode], 100.0)), ref[STBL_NELEM], sum = 0;
    const std::vector<double> &ej = (S.remnant_type[inode] == REM_WD) ? S.elem_ej_AGB_mass : S.elem_ej_SN_mass;
    for(int k = 0; k < STBL_NELEM; k++) {ref[k] = DMAX(ej[inode * STBL_NELEM + k], 0) + sd_wind_cumulative(S, S.log_M[im], S.log_Z[iz], log_end, k); sum += ref[k];}
    double D = sum + ((S.remnant_type[inode] == REM_PISN) ? 0 : DMAX(S.remnant_mass[inode], 0));
    for(int k = 0; k < STBL_NELEM; k++) {CHECK(e[k] == ((D > 0) ? ref[k] / D : 0));}
}

TEST_CASE("stbl_wind_cumulative_all and stbl_surface_abundance_all match per-element lookups bit for bit (flag on and off)") {
    SyntheticTables S;
    StellarTablesView T_on = S.view_as<StellarTablesView>();
    pm_off_ns::StellarTablesView T_off = S.view_as<pm_off_ns::StellarTablesView>();
    for(double M : {8.0, 14.7, 37.4, 85.0, 290.0}) {
        for(double Z : {0.0001, 0.002, 0.014, 0.03}) {
            double logM = std::log10(M), logZ = std::log10(Z);
            double lt = stbl_interp2d(T_on, T_on.lifetime_yr, logM, logZ);
            for(double frac : {0.01, 0.35, 0.92, 0.999, 1.0, 1.25}) {
                double la = std::log10(DMAX(frac * lt, 100.0));
                double w_all_on[STBL_NELEM], s_all_on[STBL_NELEM];
                double w_all_off[STBL_NELEM], s_all_off[STBL_NELEM];
                stbl_wind_cumulative_all(T_on, logM, logZ, la, w_all_on);
                stbl_surface_abundance_all(T_on, logM, logZ, la, s_all_on);
                pm_off_ns::stbl_wind_cumulative_all(T_off, logM, logZ, la, w_all_off);
                pm_off_ns::stbl_surface_abundance_all(T_off, logM, logZ, la, s_all_off);
                for(int k = 0; k < STBL_NELEM; k++) {
                    CHECK(w_all_on[k]  == stbl_wind_cumulative(T_on, logM, logZ, la, k));
                    CHECK(s_all_on[k]  == stbl_surface_abundance(T_on, logM, logZ, la, k));
                    CHECK(w_all_off[k] == pm_off_ns::stbl_wind_cumulative(T_off, logM, logZ, la, k));
                    CHECK(s_all_off[k] == pm_off_ns::stbl_surface_abundance(T_off, logM, logZ, la, k));
                }
            }
        }
    }
}

TEST_MAIN()
