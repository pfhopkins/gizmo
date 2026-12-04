# sink_formation_tidal

Sink formation in a tidal field, run three ways that must agree.

A uniform gas sphere (20000 cells of 0.01 Msun, n_H = 1e10 cm^-3, 10 K barotropic gas, at rest) sits
2 R from a point mass of 2.4 sphere masses. Every cell is above the formation density threshold, bound
and Jeans-unstable at the cell scale, so within a few steps the remaining formation criteria decide
where sinks appear; the tidal (Hill) criterion forbids them on the side facing the point mass, where
the stretching tide exceeds the local self-gravity, and allows them on the far side. The run covers
half a free-fall time of the sphere and forms several hundred sinks.

`test_sink_formation_tidal.py` runs the problem in pc/Msun/km/s (the parameter file), in pc/Msun/m/s
(every time-like parameter rescaled) and in km/s with 20 times as many snapshots, and requires the
three sink formation ledgers to hold the same sinks at the same times:

- **unit invariance**: the formation criteria compare quantities that carry the gravitational constant;
  a term without it changes weight with the velocity unit.
- **snapshot cadence**: evaluating the star formation rate for a snapshot must not advance the
  time-averaged virial state the formation criterion uses.

There is no reference solution: the three runs are compared with each other, exactly.
