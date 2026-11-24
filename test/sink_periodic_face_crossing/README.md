# sink_periodic_face_crossing

An accreting sink that drifts through a face of a periodic box with periodic gravity (tree + Ewald
correction), the configuration of the periodic-box star-formation runs. No other test builds the
three-dimensional Ewald path together with sinks.

| | |
|-|-|
| problem | the `shu1977` collapse (10 Msun singular isothermal sphere, 128000 cells, c_s = 0.2 km/s), whole cloud drifting at 0.5 km/s along +x |
| box | 4.34 pc, periodic for gas and gravity; the sphere radius is 0.27 pc, so images are negligible |
| runs | `cross`: cloud centre 0.004 pc below the x = BoxSize face, the sink crosses it at t = 0.008. `shift`: the same state moved by half a box length; nothing reaches a face |
| check | final sink mass of `cross` within 2.5% of `shift` |

A periodic box is translation invariant, so the two runs describe the same collapse and may differ
only by the noise of accreting whole cells (up to 1.1% at a snapshot). The comparison is sensitive
to any state that stops being consistent across the wrap: a sink integrated on an unwrapped
trajectory while its tree nodes sit at the wrapped position has its mass misplaced for every walk
that uses those nodes as multipoles, the infall onto it slows, and its mass falls behind (5 to 7% by
the end of this run, against 0.3% when the two are consistent).

`TreeDomainUpdateFrequency` is 0.2 on purpose. At 0.005 a run this small rebuilds its tree every
~80 steps, which repairs node moments before they can act. What matters is the number of steps
between rebuilds: the lag appears from ~270 (0.02 here) and 0.2 gives ~1900, for a robust signal.
A 2e7-cell run has tens to hundreds of steps between rebuilds at 0.02.

The ICs are made by `make_sink_periodic_face_crossing_ics.py` from the `shu1977` ICs.
