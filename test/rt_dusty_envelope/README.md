# rt_dusty_envelope

A star in an optically thick dusty envelope in radiative equilibrium: the IR band, its coupling to dust and gas, and the
radiation force there, against statements that are exact in steady state.

## Setup

- One 30 Msun main-sequence STARFORGE star (L = 1.19e5 Lsun) at the centre of a 4 pc periodic box (16^3 glass) of uniform,
  static (`FREEZE_HYDRO`) solar-metallicity gas at n_H = 4e6, full STARFORGE radiation and thermochemistry (`COOLING`),
  no ISRF. Everything the star emits is reprocessed into the IR next to it.
- `RT_OPEN_BOX_BOUNDARY`: the IR leaves through the box faces, so a steady state exists (in a closed periodic box the IR
  has nowhere to go). The test is skipped on a tree without it.
- From a uniform 20 K start the own-step run reaches its steady state by t = 3 (flux and outflow change by < 1% after);
  it runs to t = 8 and its last snapshot starts every other case, which runs 3 more time units.
- At n_H = 4e6 the IR optical depth per cell is 1.3-5.9 and the temperature 11-28 K.

## Exact statements (code variables: stored flux = c_r/c x physical, energy density physical)

- flux conservation: 4 pi r^2 sum_b F_r (c/c_r) = L in every shell;
- the energy leaving through the faces per time is (c_r/c) L;
- the force per unit mass is kappa_IR F_IR / c_r (the code's own opacity and flux), = kappa_IR L / (4 pi r^2 c);
- diffusion: E(r) - E(r_out) = integral of 3 kappa_IR rho F_IR / c_r, with the code's own kappa_IR(r);
- LTE where kappa rho dx > 1: T_dust = T_rad; at this density T_gas = T_dust;
- none of these depends on the step or on c_r.

`rt_envelope_exact.py` computes these per shell; `python test/rt_convergence.py envelope --out <dir>` runs the space,
time and c_r matrix.
