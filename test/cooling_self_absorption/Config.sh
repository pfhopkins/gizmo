# STARFORGE full-physics RT build, with the interstellar background off so the cosmic-ray heating does not depend on the
# local column (which scales with the cell size).
SINGLE_STAR_STARFORGE_DEFAULTS
MAGNETIC
COOLING
SINGLE_STAR_FB_RAD
RT_ISRF_BACKGROUND=0
BOX_PERIODIC
GRAVITY_NOT_PERIODIC
RT_SPEEDOFLIGHT_REDUCTION=1e-4
