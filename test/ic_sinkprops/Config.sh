########################################
# ic_sinkprops: sink properties written in an initial-conditions file must survive the read (test_ic_sinkprops.py).
# SINGLE_STAR_FB_JETS implies the protostellar-evolution fields; the two capture flags are what the
# production build gets from SINGLE_STAR_FB_RAD, and they make Sink_Radius a field the IC can set.
########################################
SINGLE_STAR_STARFORGE_DEFAULTS
SINGLE_STAR_FB_JETS
SINK_GRAVCAPTURE_GAS
SINK_GRAVCAPTURE_FIXEDSINKRADIUS
IO_SUPPRESS_TIMEBIN_STDOUT=15
OUTPUT_IN_DOUBLEPRECISION
DEVELOPER_MODE
