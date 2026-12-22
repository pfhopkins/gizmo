/* KETJU option logic; included at the end of declarations/precompiler_logic.h */
#ifndef KETJU_PRECOMPILER_LOGIC_H
#define KETJU_PRECOMPILER_LOGIC_H
#if defined(FORCE_EQUAL_TIMESTEPS)
#error "KETJU_REGULARIZATION puts the members of a chain on their own timebin: not compatible with FORCE_EQUAL_TIMESTEPS"
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORALL) && ((ADAPTIVE_GRAVSOFT_FORALL) & 16)
#error "KETJU_REGULARIZATION needs a fixed softening of the stars: use ADAPTIVE_GRAVSOFT_FORALL without bit 16 (Type 4)"
#endif
#if defined(HERMITE_INTEGRATION) && ((HERMITE_INTEGRATION) & 16)
#error "KETJU_REGULARIZATION integrates the stars of a region with MSTAR: use HERMITE_INTEGRATION without bit 16 (Type 4)"
#endif
#ifndef LET_FOREIGN_LEAF_IDS
#define LET_FOREIGN_LEAF_IDS /* the copies of region members on other tasks are found by particle ID (let_ketju_refresh_foreign_leaf) */
#endif
#if defined(USE_TIMESTEP_DILATION_FOR_ZOOMS)
#error "KETJU_REGULARIZATION integrates the stars of a region on one physical clock: not compatible with USE_TIMESTEP_DILATION_FOR_ZOOMS"
#endif
#if defined(KETJU_MERGE_STARS)
#define KETJU_MERGERS /* bodies of a region merge inside MSTAR: survivors take the mass, the merged ones are removed */
#endif
#endif
