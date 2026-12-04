# rt_trad_reservoir

Static, transparent gas (no metals, IR optical depth per cell ~1e-10) in a periodic 8 pc box. A slab of a quarter of
the box holds IR radiation at 3.9e5 eV/cm^3 and `T_rad` = 1000 K; the rest holds 1e-4 of that energy density at 10 K and
is filled by the slab's radiation, each cell within a few steps.

Checks that the IR radiation temperature of the M1 solver follows the radiation when a nearly empty cell fills fast.
With nothing absorbing, emitting or held at a boundary, transport conserves photons and `T_rad` is the energy per
photon: the photon-weighted mean `T_rad`, `sum(E) / sum(E / T_rad)`, of the whole box must stay at its initial value
(within 2%), that of the region outside the slab must end within 5% of the box's and its median within 10% of 1000 K. The reference
is exact (a conservation law), not a stored run.

Started from a snapshot-format IC (restart flag 2), because a flag-0 start resets the radiation field.
