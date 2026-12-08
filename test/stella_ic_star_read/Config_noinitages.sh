# single stars without metals or mechanical feedback: INIT_STELLAR_METALS_AGES_DEFINED is not defined, so a fresh start
# sets the formation time of the other Type 4 particles to 0 (the zero-age path of init.cc)
HYDRO_MESHLESS_FINITE_MASS
BOX_PERIODIC
SELFGRAVITY_OFF
EOS_GAMMA=(5.0/3.0)
GALSF
GALSF_RESOLVEDISM
OUTPUT_IN_DOUBLEPRECISION
STOP_WHEN_BELOW_MINTIMESTEP
INPUT_READ_STELLA_STARS
