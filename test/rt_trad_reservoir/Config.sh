# IR radiation temperature carried by streaming radiation: static, transparent gas in a periodic box; a slab
# holding hot IR radiation fills the nearly empty rest of the box (see test_rt_trad_reservoir.py)
BOX_PERIODIC
SELFGRAVITY_OFF
METALS
FREEZE_HYDRO
STOP_WHEN_BELOW_MINTIMESTEP
RT_M1
RT_COMOVING
RT_SOURCES=32
RT_INFRARED
RT_DISABLE_RAD_PRESSURE
RT_SPEEDOFLIGHT_REDUCTION=1e-4
IO_SUPPRESS_OUTPUT_EDDINGTON_TENSOR
