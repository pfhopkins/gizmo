# sgchem_depletion_follows_dust

Without a dust model the chemistry takes a fixed share of C, O and Si out of the gas phase: the part locked in grains. With
`SGCHEM_DGR_REMY_RUYER14` the dust-to-gas ratio falls below the linear law under 0.26 solar metallicity, and the locked share
has to fall with it. Otherwise more metals are missing from the gas than the dust holds.

## Setup

`Config_stella_default.sh`, a small gas box for the start-up, one rank. A driver sets the metals of one cell at 0, 0.001, 0.01,
0.1, 0.2, 0.25, 0.3, 1 and 3 solar metallicities (fixed element ratios) and reads the gas-phase abundances from
`chem_fill_gas_abundances` and the dust from `resolvedism_cell_DGR_solar`.

## What is tested

- Locked C + O + Si is the same share of the dust mass at every metallicity (1e-9).
- The locked fractions are the Milky Way values at 0.3, 1 and 3 solar (1e-9).
- The value at 0.1 solar follows from table 1 of Remy-Ruyer et al. 2014, computed in the test.
- A metal-free cell has nothing locked and no dust.

With locked fractions that do not depend on metallicity the first and the third check fail.

## What is not tested

The temperatures that follow from it, the dust model (`GALSF_RESOLVEDISM_DUST`, which subtracts its own dust), gas above 1e5 K
(no dust there, but the same locked fractions) and Mg and Fe of network 18, which are not depleted.
