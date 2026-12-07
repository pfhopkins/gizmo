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
## moment-method transport instead of the tree columns: drop GALSF_FB_PHOTOIONIZATION_PER_DIRECTION, the TreeCol band fluxes and OUTPUT_SGCHEM_RADIATION_FIELDS
#RT_M1
#RT_CHEM_PHOTOION=2
#RT_SPEEDOFLIGHT_REDUCTION=3.0e-4
#GALSF_RESOLVEDISM_RT_TABLE_BANDS
#RT_TREECOL_STELLAR_PIXELS_PREATTENUATED  # SGChem switch that comes with GALSF_RESOLVEDISM_RT_TABLE_BANDS (list it); drop GALSF_RESOLVEDISM_G0_VARIABLE with the band fluxes
## options
#GALSF_RESOLVEDISM_EJECTA_CARRY_BIRTH_COMPOSITION # SN, AGB and wind ejecta carry the star's birth element pattern instead of X_init(Z) (needs GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
#GALSF_RESOLVEDISM_CR_INJECT_FULL_SHARE # with COSMIC_RAY_FLUID (single bin): full CosmicRay_SNeFraction enters the CR fluid (divides out reduced-speed factor)
#GALSF_RESOLVEDISM_PHOTOION_BILL_HE_ELECTRONS # with CHEMISTRYNETWORK=17: photoionisation recombination bill includes He+ electrons (1 + ABHE)
#GALSF_FB_PHOTOIONIZATION_RECOMBINATION_AT_CELL_TEMPERATURE # photoionisation recombination bill uses T-dependent case-B alpha_B(T) above 1e4 K
#GALSF_FB_MECHANICAL_HEALPIX_WEIGHTS
#GALSF_ISMDUSTCHEM_MODEL=(1)            # live dust carrier (needed by GALSF_ISMDUSTCHEM_HU_MODEL; drop SGCHEM_DGR_REMY_RUYER14)
#GALSF_ISMDUSTCHEM_HU_MODEL
#CR_SCALE_WITH_G0
#SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR # SGChem cosmic-ray rate 0 until the first star of the run (on in Config_stella_zoom.sh)
#ISRF_AND_CR_RATE_SCALE_WITH_RECENT_SFR
#OUTPUT_SHIELD_FAC
#OUTPUT_CHEM_PHOTORATES
## on-the-fly & snapshot structure finders (needs FOF and DesLinkNgb in params)
#FOF
#SUBFIND_HBT
#SUBCLUSTER
#SUBCLOUD
