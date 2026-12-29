/* domain_cost_functions.h
 *
 * The one definition of each per-particle quantity the domain decomposition reads from P[]/CellP[]
 * to cost a particle, shared by the host (domain.cc) and the device data plane (gpu_domain.cc).
 *
 * The device gathers these into a compact per-particle record (struct domain_particle_record) once
 * per decomposition, from HBM, so the host loops that cost and histogram the particles read 32
 * host-local bytes per particle instead of walking the particle records across the CPU-GPU fabric.
 * The record holds only values whose device evaluation is bit-identical to the host's: copies of
 * stored fields, and products/quotients/comparisons (no sums a fused multiply-add could contract
 * differently -- the one sum, 1 + 0.5*(n-1), is exact either way, since 0.5*(n-1) is).  Everything
 * whose result depends on summation order, and the star-age weight (a cosmological integral whose
 * transcendentals differ between host and device libraries), stays with the host.
 *
 * Header-only and Kokkos-free: include after declarations/allvars.h and core/proto.h; a device
 * translation unit also includes core/timestep_functions.h first for the device definition of
 * get_particle_timestep_in_physical.
 */

#ifndef GIZMO_DOMAIN_COST_FUNCTIONS_H
#define GIZMO_DOMAIN_COST_FUNCTIONS_H

#ifndef GIZMO_GPU_FUNCTION
#error "domain_cost_functions.h needs GIZMO_GPU_FUNCTION: include declarations/allvars.h first"
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
#include "../core/transport_subcycle.h"
#endif
#define DOMAIN_COST_FUNCTION GIZMO_GPU_FUNCTION inline

DOMAIN_COST_FUNCTION void domain_clear_work_history_core(int i, particle_data *p, gas_cell_data *cells)
{
    p[i].GravWork = 0; p[i].MinGravWorkBin = -1;
#if defined(GALSF) && !defined(CHIMES)
    p[i].ExtraWorkEstimate = 0; p[i].MinExtraWorkBin = -1;
#endif
    if(p[i].Type == 0) {cells[i].HydroWorkEstimate = 0; cells[i].MinHydroWorkBin = -1;}
}

/* Exponentially decay per-particle work history by `decay` (deterministic single IEEE-754 float
 * multiply across host and device, flushing < 1e-6f to 0.0f for subnormal hygiene) and reset
 * Min*WorkBin to -1 so the per-interval field invariant stays intact. Preserves CellP[].LastSubcycleWork. */
DOMAIN_COST_FUNCTION void domain_decay_work_history_core(int i, particle_data *p, gas_cell_data *cells, float decay)
{
    float gw = p[i].GravWork * decay;
    p[i].GravWork = (gw < 1.0e-6f) ? 0.0f : gw;
    p[i].MinGravWorkBin = -1;
#if defined(GALSF) && !defined(CHIMES)
    float ew = p[i].ExtraWorkEstimate * decay;
    p[i].ExtraWorkEstimate = (ew < 1.0e-6f) ? 0.0f : ew;
    p[i].MinExtraWorkBin = -1;
#endif
    if(p[i].Type == 0)
    {
        float hw = cells[i].HydroWorkEstimate * decay;
        cells[i].HydroWorkEstimate = (hw < 1.0e-6f) ? 0.0f : hw;
        cells[i].MinHydroWorkBin = -1;
    }
}

/* Per-particle inputs of the domain costing, gathered once per decomposition (32 bytes). */
struct domain_particle_record
{
    double gas_weight;          /*!< domain_gas_work_weight_core (gas only, else 0) */
    float grav_work;            /*!< P[].GravWork */
    float extra_work;           /*!< P[].ExtraWorkEstimate (GALSF without CHIMES, else 0) */
    float hydro_work;           /*!< CellP[].HydroWorkEstimate (gas only, else 0) */
    float subcycle_work;        /*!< domain_subcycle_raw_work_core (gas with TRANSPORT_SUBCYCLE_CELL_LEVELS, else 0) */
    short type;                 /*!< P[].Type, flag bits included */
    signed char timebin;        /*!< P[].TimeBin (TIMEBINS <= 127) */
    unsigned char cool_bucket;  /*!< CellP[].CoolingEvalBucket (gas only, else 0xFF) */
    signed char min_grav_bin;   /*!< P[].MinGravWorkBin */
    signed char min_extra_bin;  /*!< P[].MinExtraWorkBin (GALSF without CHIMES, else -1) */
    signed char min_hydro_bin;  /*!< CellP[].MinHydroWorkBin (gas only, else -1) */
    signed char skip;           /*!< 1 if a SUBFIND group decomposition leaves this particle out */
};
static_assert(TIMEBINS <= 127, "domain_particle_record::timebin requires TIMEBINS <= 127");
static_assert(sizeof(struct domain_particle_record) == 32, "domain_particle_record must remain 32 bytes");

/* Activity-frequency weight multiplier for gas timebin tb relative to ref_bin
 * (clamped to [0, 6] => [1x, 64x] so coarse-bin work persists without letting ultra-fine single cells
 * create indivisible top-leaf floors). Scale-invariant under normalization for 0 <= ref_bin - tb <= 6. */
DOMAIN_COST_FUNCTION double domain_gas_freq_scale(int tb, int ref_bin)
{
    if(ref_bin < 0) {return 1.0;}
    int diff = ref_bin - tb;
    if(diff < 0) {diff = 0;}
    if(diff > 6) {diff = 6;}
    return (double)(1 << diff);
}

/* Pure predicate: 1 if persistent CellP[].CoolingEvalBucket holds a recorded GPU solve bucket [0..15]. */
DOMAIN_COST_FUNCTION int domain_cooling_hinted_core(unsigned char bucket)
{
    return (bucket < (unsigned char) 16) ? 1 : 0;
}

/* Empirically fitted per-cell cooling work estimate from CoolingEvalBucket (Frontier MI250X
 * CAAR wall_clock64 probe: fixed pre/post/final + outer-call overhead = 15.0 eval-eq plus
 * midpoint of cooling_evals_to_bucket() inner evals; abandoned b=15 capped at 15+350=365;
 * unhinted >=16 uses empirical mean 48.0). Pure switch avoids function-local static device storage. */
DOMAIN_COST_FUNCTION double domain_cooling_raw_work_from_bucket(unsigned char bucket)
{
    switch(bucket)
    {
        case 0:  return 20.0;
        case 1:  return 26.5;
        case 2:  return 32.5;
        case 3:  return 39.5;
        case 4:  return 47.5;
        case 5:  return 57.5;
        case 6:  return 71.5;
        case 7:  return 89.5;
        case 8:  return 111.5;
        case 9:  return 137.5;
        case 10: return 169.5;
        case 11: return 209.5;
        case 12: return 257.5;
        case 13: return 309.5;
        case 14: return 350.0;
        case 15: return 365.0;
        default: return 48.0;
    }
}

#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
/* Transport sub-steps gas cell i needs this step (1 if none beyond the hydro step). */
DOMAIN_COST_FUNCTION int domain_transport_subcycle_need_core(int i, struct particle_data *pp, struct gas_cell_data *cp)
{
    const double dt_i = get_particle_timestep_in_physical(i, pp);
    return transport_subcycle_need(dt_i, cp[i].Transport_Dt_Subcycle, TRANSPORT_SUBCYCLE);
}

/* Unweighted per-step s>0 transport subcycle work for gas cell i: persistent EMA of smoothed
 * (n_eff - 1) stored in CellP[i].LastSubcycleWork when set (!= 0xFF), else snapshot (n_need - 1). */
DOMAIN_COST_FUNCTION double domain_subcycle_raw_work_core(int i, struct particle_data *pp, struct gas_cell_data *cp)
{
    if(pp[i].Type != 0) {return 0.0;}
    const unsigned char last = cp[i].LastSubcycleWork;
    double w = 0.0;
    if(last != (unsigned char) 0xFF) {
        w = (double) last;
    } else {
        const int n_need = domain_transport_subcycle_need_core(i, pp, cp);
        w = (n_need > 1) ? (double)(n_need - 1) : 0.0;
    }
#ifdef RT_INFRARED
    if(w > 0.0) {
        const unsigned char kh = cp[i].KickStiffnessHint;
        if(kh != (unsigned char) 0xFF && kh > 0) {
            /* kh stores EMA of 4x mean excess dust-solve evals per s>0 substep in [0, 254].
             * Apply a smooth, conservative multiplier in [1.0, 3.0] so illuminated stiff RT clumps
             * split across ranks without over-correcting SIMT wavefront cost. */
            const double extra = (double) kh * (1.0 / 64.0);
            w *= (1.0 + ((extra < 2.0) ? extra : 2.0));
        }
    }
#endif
    return w;
}

DOMAIN_COST_FUNCTION double domain_subcycle_freq_scale(int tb, int ref_bin)
{
    return domain_gas_freq_scale(tb, ref_bin);
}

/* Scale-invariant high-frequency stride-tier threshold for s>0 transport subcycling:
 * isolates cells active on >= ~half of all substeps (stride <= 2; meaningful when TRANSPORT_SUBCYCLE >= 4)
 * so domain balance separates stride=1 hotspots from stride=15 tails without extra particle record bytes. */
DOMAIN_COST_FUNCTION double domain_subcycle_hifreq_threshold(void)
{
    return (TRANSPORT_SUBCYCLE >= 4) ? (0.45 * (double)(TRANSPORT_SUBCYCLE - 1)) : 1.0e30;
}

DOMAIN_COST_FUNCTION double domain_subcycle_hifreq_raw_work_from_raw(double raw_w)
{
    return (TRANSPORT_SUBCYCLE >= 4 && raw_w >= domain_subcycle_hifreq_threshold()) ? raw_w : 0.0;
}

/* Unified time-invariant s>0 transport subcycle work predicate shared by host and device totals/leaf sums. */
DOMAIN_COST_FUNCTION double domain_subcycle_work_core(int i, struct particle_data *pp, struct gas_cell_data *cp,
                                                      int ref_bin)
{
    const double w = domain_subcycle_raw_work_core(i, pp, cp);
    if(w <= 0.0) {return 0.0;}
    return w * domain_subcycle_freq_scale((int) pp[i].TimeBin, ref_bin);
}
#endif

/* Per-step hydro work weight of gas cell i: its neighbour count relative to the target, with the
 * chemistry / spectral-CR / transport-subcycling multipliers. */
DOMAIN_COST_FUNCTION double domain_gas_work_weight_core(int i, struct particle_data *pp, struct gas_cell_data *cp)
{
    double nngb_reduced = pp[i].NumNgb; /* stored as the cube root (density.cc), so cube it back */
#if (NUMDIMS==3)
    double weight = nngb_reduced*nngb_reduced*nngb_reduced / All.DesNumNgb;
#elif (NUMDIMS==2)
    double weight = nngb_reduced*nngb_reduced / All.DesNumNgb;
#else
    double weight = nngb_reduced / All.DesNumNgb;
#endif
    if(weight < 0.5) {weight = 0.5;} // floor //
#ifdef CHIMES
    /* With CHIMES, cost is dominated by the chemistry, particularly in dense gas. We therefore boost the cost factor of gas particles with nH >~ 1 cm^-3. */
    {double nH_cgs = cp[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS; if(nH_cgs > 1) {weight = 10.0;}}
#endif
#ifdef CRFLUID_EVOLVE_SPECTRUM // again, cost totally dominated by dense gas here, this helps significantly
    {double nH_cgs = cp[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_NHCGS; if(nH_cgs > 1) {weight *= 100.;} else {weight *= 10.;}}
#endif
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    {
        const int n_need = domain_transport_subcycle_need_core(i, pp, cp);
        if(n_need > 1) {weight *= (1.0 + 0.5 * (double)(n_need - 1));}
    }
#endif
    (void) cp;
    return weight;
}

/* Fill the record of particle i; grnr is the SUBFIND group being decomposed (-1: all particles). */
DOMAIN_COST_FUNCTION void domain_particle_record_fill(struct domain_particle_record *r, int i,
                                                      struct particle_data *pp, struct gas_cell_data *cp, int grnr)
{
    const int is_gas = (pp[i].Type == 0);
    r->type = pp[i].Type;
    r->timebin = (signed char) pp[i].TimeBin;
    r->cool_bucket = is_gas ? cp[i].CoolingEvalBucket : (unsigned char) 0xFF;
    r->grav_work = pp[i].GravWork;
    r->min_grav_bin = pp[i].MinGravWorkBin;
#if defined(GALSF) && !defined(CHIMES)
    r->extra_work = pp[i].ExtraWorkEstimate;
    r->min_extra_bin = pp[i].MinExtraWorkBin;
#else
    r->extra_work = 0; r->min_extra_bin = -1;
#endif
    r->hydro_work    = is_gas ? cp[i].HydroWorkEstimate : 0.0f;
    r->min_hydro_bin = is_gas ? cp[i].MinHydroWorkBin : (signed char) -1;
    r->gas_weight    = is_gas ? domain_gas_work_weight_core(i, pp, cp) : 0.0;
#ifdef TRANSPORT_SUBCYCLE_CELL_LEVELS
    r->subcycle_work = is_gas ? (float) domain_subcycle_raw_work_core(i, pp, cp) : 0.0f;
#else
    r->subcycle_work = 0.0f;
#endif
#ifdef SUBFIND
    r->skip = (grnr >= 0 && pp[i].GrNr != grnr) ? 1 : 0;
#else
    (void) grnr; r->skip = 0;
#endif
}

#undef DOMAIN_COST_FUNCTION

#endif /* GIZMO_DOMAIN_COST_FUNCTIONS_H */
