# rt_trad_advection

Static, transparent gas (no metals, IR optical depth per cell ~1e-10) in an 8 pc box whose edge cells are held at
the interstellar background by `RT_ISRF_BACKGROUND` (IR energy density `0.39 eV/cm^3 x InterstellarRadiationFieldStrength`
at `InitRadiationTemp` = 100 K). The interior starts with a cold (10 K) IR field 1e4 times weaker and is filled by the
edge's radiation.

Checks that the IR radiation temperature of the M1 solver follows the radiation. With nothing absorbing or emitting,
transport conserves photons, and `T_rad` is the energy per photon: the photon-weighted mean `T_rad` of the interior,
`sum(E) / sum(E / T_rad)`, must end at that of the radiation it holds (99.9 K, within 5%), the median `T_rad` of the
inner half of the box within 10% of the edge's, and the interior energy density within 5% of the edge's. The reference
is exact (a conservation law), not a stored run.

Runs in about two minutes on 4 ranks. Started from a snapshot-format IC (restart flag 2), because a flag-0 start resets
the radiation field.
