########################################
# sink_periodic_face_crossing -- the shu1977 collapse (isothermal singular sphere, one accreting sink) with
# periodic gravity (tree + Ewald correction: BOX_PERIODIC without GRAVITY_NOT_PERIODIC or PMGRID), drifting
# through a face of the box. STARFORGE sink and Hermite settings, as the periodic-box production runs use.
########################################
SINGLE_STAR_STARFORGE_DEFAULTS
HYDRO_MESHLESS_FINITE_MASS
BOX_PERIODIC
ADAPTIVE_TREEFORCE_UPDATE=0.0625
# P = 0.04 rho^gamma: isothermal sound speed 0.2 km/s
EOS_GAMMA=1.001
EOS_ENFORCE_ADIABAT=0.04
