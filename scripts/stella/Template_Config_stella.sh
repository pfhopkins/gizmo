# Stella options on top of Config_stella_cloud.sh / _tallbox.sh / _wlm.sh (flag names of this tree). Uncomment what a run needs.
## cloud variants of the paper runs
#CHEMISTRYNETWORK=15                    # replaces =5 (net 17: the same line with 17)
#COSMIC_RAY_FLUID                       # CR fluid: drop CR_BACKGROUND_IONRATE_ATTENUATED; zeta then comes from the fluid
#CRFLUID_DIFFUSION_MODEL=7
#CRFLUID_INJECTION_AT_SHOCKS=(0.1)
#KETJU_REGULARIZATION                   # KETJU regularisation of close star encounters (stars use fixed softening)
#RESOLVED_ISM_RECOMPUTE_HYDRO_POST_FB    # off in every Stella config; with RESOLVED_ISM_FB_AFTER_CLOSING_KICK (set in all of them): wind, AGB and radiation-pressure deposits also redo the hydro pass (almost every step with continuous winds)
#KETJU_MERGE_STARS
#KETJU_MERGE_BH
#GALSF_RESOLVEDISM_BH_PROMOTION
## moment-method transport instead of the tree columns: drop GALSF_FB_PHOTOIONIZATION_PER_DIRECTION and the TreeCol band fluxes
#RT_M1
#RT_CHEM_PHOTOION=2
#RT_SPEEDOFLIGHT_REDUCTION=3.0e-4
#GALSF_RESOLVEDISM_RT_TABLE_BANDS
#RT_TREECOL_STELLAR_PIXELS_PREATTENUATED  # SGChem switch that comes with GALSF_RESOLVEDISM_RT_TABLE_BANDS (list it); drop GALSF_RESOLVEDISM_G0_VARIABLE with the band fluxes
## options
#INPUT_READ_STELLA_STARS                # start flag 0 from ICs with Stella stars: a Type 4 with SingleStarDrawnMass > 0 keeps its StellarFormationTime and record, its Metallicity is its birth Z (ICs need SingleStarDrawnMass, StellarFormationTime, SingleStarBirthMetallicity, living stars within their lifetime; else the run stops); other Type 4 particles get the zero or random age as without it
#GALSF_FB_MECHANICAL_HEALPIX_WEIGHTS
#GALSF_ISMDUSTCHEM_HU_MODEL
#CR_SCALE_WITH_G0
#SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR # SGChem cosmic-ray rate 0 until the first star of the run (on in Config_stella_zoom.sh)
#ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR
#OUTPUT_SHIELD_FAC
#OUTPUT_CHEM_PHOTORATES
