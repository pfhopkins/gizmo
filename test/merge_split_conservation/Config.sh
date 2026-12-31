# Metal diffusion and MHD: the merge/split paths for pending exchange, metals and B. No solver flag: the default (MFM)
# is the base case, and the test adds HYDRO_MESHLESS_FINITE_VOLUME for its MFV case
BOX_PERIODIC
SELFGRAVITY_OFF
METALS
TURB_DIFF_METALS
TURB_DIFF_METALS_EXACT_CONSERVATION
MAGNETIC
