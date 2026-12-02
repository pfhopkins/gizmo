# sgchem_onezone

One-zone check of the SGChem chemistry networks (`src/cooling/sgchem/`, `SGCHEM` + `CHEMISTRYNETWORK=N`), without a GIZMO run.

For each network (3, 5, 15, 16, 17, 18, 20) `build_onezone_dump.sh` compiles `cooling/sgchem/cxx/fortran_reference/reference_dump.cc`
against this tree and writes the chemistry tables, the cooling-function rates on a (T, n) grid and 18 one-zone runs
(n_H = 1/100/1e4 cm^-3, T0 = 50/8000/1e6 K, Z = 0.1/1 solar; 12-pixel columns of 10 pc, G0 = 1.7). `reference.py compare`
checks them against the frozen reference: the SGChem Fortran networks for 3/5/15/16/17, the C++ backend at its introduction
for 18/20. Bars: tables 1e-6, rates 1e-10, final one-zone temperature 1e-2 (the Fortran DVODE and CVODE step differently).
For nets 5 and 17, `threads_identity.cc` solves eight cells serially and 64 times concurrently on OpenMP threads; the
temperatures must be bit-identical.

`test_sgchem_net5_euv_h2[10, 100]` (`euv_h2.cc`, from the reference implementation's `golden/test_euv_h2.cc`): network 5 with ionising photons
(Gamma_HI = 1e-9 s^-1, <h nu> = 18.6 eV, sigma_H2/sigma_HI = 1.34). The H2 channel adds exactly its rate and heating to
the right-hand side. A molecular cell (x_H2 = 0.4999) loses its H2 and ionises at G0 = 1.7 and at G0 = 1e-4 (shielded).
Without the H2 channel the shielded cell stays molecular (x_H2 = 0.45 after 1 Myr). G0 = 0 cannot stand for shielding:
the backend then skips every photo-rate, the ionising ones too, as the SGChem Fortran does.

`test_h2_shielding_db96` (`h2_shield_db96.cc`, network 5): H2 self-shielding of the Lyman-Werner rate. The factor equals
Draine & Bertoldi (1996) eq. 37 (b = sqrt(2kT/m_H2), written out in the driver) at N_H2 = 1e12-1e22 cm^-2 and T = 10-8000 K;
with 12 pixel columns it is the pixel average with the field's weights, isotropic and beamed (as the TreeCol walk and the
moment solver set them); and it is applied once: the LW rate does not change with the H2 columns and the right-hand side
term of dx_H2/dt is -rate x factor x x_H2. Background: reports/m1_molecular_opacity_options.md.

Inputs (not in the repository):
- `SUNDIALS_DIR` (6.x or 7.x), `KOKKOS_PATH`, `mpicxx`;
- the chemistry tables: `SGCHEM_TABLES_DIR`, else installed by `scripts/get_stella_tables.sh`; content hashes as in
  `src/galaxy_sf/stella_tables_check.h`;
- the frozen reference data: `SGCHEM_REFERENCE_DATA`, checked against `fortran_reference/data.sha256`.

The test is skipped, with the reason, when an input is not set.

Pop III one-zone collapse (`test_popIII_onezone`, driver `popIII_onezone.cc`, built by `build_popIII_onezone.sh` on network 17 with
`SGCHEM_HMINUS_PHOTODETACHMENT_FROM_STELLAR_BANDS`): free fall at z = 17 with He/H = 0.079. Z = 0 loiters at 150-250 K near
n = 1e3; the Pop III criterion of `GALSF_RESOLVEDISM_POPIII_STARS` (src/galaxy_sf/single_star_popIII.h) first passes at n_H = 1e6-3e6,
the Stella Jeans test (M_J < 32 Msun) only above 1e9; 1e-3 Zsun gas is not pristine and fragments below 1e6 with the
Remy-Ruyer+14 dust-to-gas ratio (above 1e7 with the linear law); H- from the stellar bands equals the direct spectral
integral and lets Pop III form below 5e6 in a 3e4 K, G0 = 1 field (the ISRF-calibrated rate: above 1e7).
