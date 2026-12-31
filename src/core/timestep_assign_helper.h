/* timestep_assign_helper.h -- shared per-particle timebin & step finalizer.
 *
 * Implemented in core/timestep.cc and called identically by find_timesteps()
 * and any caller promoting/restoring a particle's timebin and step descriptor.
 * Zero ML dependencies.
 */
#pragma once

#include "../declarations/allvars.h"

/* Relink particle `i` into timebin `bin` (updating TimeBinCount, TimeBinCountGas,
 * TimeBinSfr, TimeBin_Sink_*, and the Prev/Next/First/LastInTimeBin doubly-linked
 * list), advance `P[i].Ti_begstep += P[i].dt_step` (or set `P[i].Ti_begstep = ti_beg_override`
 * when `use_ti_beg_override != 0`), set `P[i].dt_step = ti_step`, optionally re-freeze
 * `P[i].TimestepDilationFactor` under USE_TIMESTEP_DILATION_FOR_ZOOMS, and update
 * sink gas-search schedule under SINK_INTERACT_ON_GAS_TIMESTEP. */
void assign_particle_timebin_and_step(int i, int bin, integertime ti_step,
                                      int use_ti_beg_override, integertime ti_beg_override,
                                      int freeze_dilation);
