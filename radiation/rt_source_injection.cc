#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#include <unordered_map>
#include <vector>

/*! \file rt_source_injection.c
 *  \brief inject luminosity from point sources to neighboring gas particles
 *
 *  This file contains a loop modeled on the gas density computation which will
 *    share luminosity from non-gas particles to the surrounding gas particles,
 *    so that it can be treated within e.g. the flux-limited diffusion or other
 *    radiation-hydrodynamic approximations. Basically the same concept as
 *    injecting the radiation 'in a cell' surrounding the particle
 */
/*
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifdef RT_SOURCE_INJECTION


#define CORE_FUNCTION_NAME rt_sourceinjection_evaluate /*! name of the 'core' function doing the actual inter-neighbor operations. this MUST be defined somewhere as "int CORE_FUNCTION_NAME(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)" */
#define CONDITIONFUNCTION_FOR_EVALUATION if(rt_sourceinjection_active_check(i)) /*! function for which elements will be 'active' and allowed to undergo operations. can be a function call, e.g. 'density_is_active(i)', or a direct function call like 'if(P[i].Mass>0)' */
#include "../system/code_block_xchange_initialize.h" /*! pre-define all the ALL_CAPS variables we will use below, so their naming conventions are consistent and they compile together, as well as defining some of the function calls needed */

#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
/* The angle weights w are corrected to w (1 + lam.n), n the unit vector from the source to the cell, with lam chosen so that
   the deposit has no first moment about the source: sum w (1 + lam.n) n = 0. The energy, the outward flux and (in a uniform
   medium) the momentum given to the gas are then balanced about the source, however close one cell sits to it.
   Pass 0 sums w, w n and w n n over the source's neighbours; pass 1 deposits. */
#define RT_INJ_NSUM 10 /* sum w; sum w n (x, y, z); sum w n n (xx, yy, zz, xy, yz, xz) */
static std::unordered_map<int,int> rt_inj_slot; /* local source index -> row of rt_inj_sum */
static std::vector<double> rt_inj_sum;

/* factor (1 + lam.n) / sum w (1 + lam.n) from the pass-0 sums S, for a cell in direction n = -kdir from the source */
static double rt_injection_moment_correction(const MyDouble *S, const Vec3<double>& kdir)
{
    double b0=S[1], b1=S[2], b2=S[3], a00=S[4], a11=S[5], a22=S[6], a01=S[7], a12=S[8], a02=S[9], lam[3]={0,0,0};
    double c00=a11*a22-a12*a12, c01=a02*a12-a01*a22, c02=a01*a12-a02*a11, c11=a00*a22-a02*a02, c12=a01*a02-a00*a12, c22=a00*a11-a01*a01;
    double det = a00*c00 + a01*c01 + a02*c02;
    if(det > 1.e-12*S[0]*S[0]*S[0]) /* lam = -M^-1 sum w n, with M = sum w n n */
    {
        lam[0] = -(c00*b0+c01*b1+c02*b2)/det; lam[1] = -(c01*b0+c11*b1+c12*b2)/det; lam[2] = -(c02*b0+c12*b1+c22*b2)/det;
        double lmag = sqrt(lam[0]*lam[0]+lam[1]*lam[1]+lam[2]*lam[2]);
        if(lmag > 1) {lam[0]/=lmag; lam[1]/=lmag; lam[2]/=lmag;} /* keeps every weight >= 0; the moment is then only reduced (gas on one side of the source) */
    }
    double norm = S[0] + lam[0]*b0 + lam[1]*b1 + lam[2]*b2;
    if(!(norm > 0)) {return 0;}
    return (1. - lam[0]*kdir[0] - lam[1]*kdir[1] - lam[2]*kdir[2]) / norm;
}
#endif


/*! Structure for communication during the kernel computation. Holds data that is sent to other processors  */
static struct INPUT_STRUCT_NAME
{
    Vec3<MyDouble> Pos; MyFloat KernelRadius, KernelSum_Around_RT_Source, Luminosity[N_RT_FREQ_BINS]; Vec3<MyFloat> Vel;
#ifdef RT_REINJECT_ACCRETED_PHOTONS
    MyFloat Reinjected_Energy; /* the part of the last band's Luminosity that is returned accreted radiation, not emission */
#endif
    int NodeList[NODELISTLENGTH];
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
    MyDouble Dt;
    MyDouble Density;
#endif
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
    MyDouble WtSum[RT_INJ_NSUM];
#endif
}
*DATAIN_NAME, *DATAGET_NAME;

/*! subroutine to insert the data needed to be passed to other processors: here for convenience, match to structure above  */
void INPUTFUNCTION_NAME(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration)
{
    int k;
    in->Pos = P[i].Pos;
    in->KernelRadius = P[i].KernelRadius;
    //if(P[i].Type==0) {in->KernelSum_Around_RT_Source = CellP[i].Density;} else {in->KernelSum_Around_RT_Source = P[i].DensityAroundParticle;}
    in->KernelSum_Around_RT_Source = P[i].KernelSum_Around_RT_Source;
    /* luminosity is set to zero here for gas particles because their self-illumination is handled trivially in a single loop, earlier */
    double lum[N_RT_FREQ_BINS];
    int active_check = rt_get_source_luminosity(i,0,lum, P, CellP);
    double dt = 1; // make this do nothing unless flags below are set:
#if defined(RT_INJECT_PHOTONS_DISCRETELY)
    dt = get_particle_feedback_timestep_in_physical(i);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(P[i].Type == 5) {dt = P[i].dt_since_last_gas_search;}
#endif
#if defined(RT_EVOLVE_FLUX)
    {int k; for(k=0; k<3; k++) {if(P[i].Type==0) {in->Vel[k] = CellP[i].VelPred[k];} else {in->Vel[k] = P[i].Vel[k];}}}
#endif
#endif
    for(k=0; k<N_RT_FREQ_BINS; k++) {if(P[i].Type==0 || active_check==0) {in->Luminosity[k]=0;} else {in->Luminosity[k] = lum[k] * dt;}}
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
    /* NaN CAUSE-FINDER (2026-07-04): if any band luminosity is non-finite, print the
     * band index + full vector at the moment it is packed — finds the SOURCE of the
     * Rad_Je NaN chain (not a guard; we want the cause). */
    if(P[i].Type!=0 && active_check) { int kbad=-1; for(k=0;k<N_RT_FREQ_BINS;k++) {if(!isfinite(lum[k])) {kbad=k; break;}}
        if(kbad>=0) { static int nansrc=0; if(nansrc<20) { nansrc++;
            printf("RT_NANSRC star=%llu BAD_BAND=%d lumvec:", (unsigned long long)P[i].ID, kbad);
            for(k=0;k<N_RT_FREQ_BINS;k++) {printf(" [%d]=%g", k, lum[k]);}
            printf("\n"); fflush(stdout); } } }
#endif
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
    if(P[i].Type==4 && active_check) { static int rtdbg_np=0; if(rtdbg_np<50) { rtdbg_np++;
        printf("RTDBG_PACK star=%llu active=%d dt=%.6e lum[0]=%.6e Lum_in[0]=%.6e KernelSum=%.6e KernelRadius=%.6e\n",
            (unsigned long long)P[i].ID, active_check, dt, lum[0], in->Luminosity[0],
            P[i].KernelSum_Around_RT_Source, in->KernelRadius);
        { /* smoking gun: exact interp inputs + direct table result + bin map + full vector */
          double Mst=0;
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
          if(P[i].sampled) Mst = P[i].MstarSampleIMF[0];
#endif
          double lgM=log10(DMAX(Mst,1e-10)), lgZ=log10(DMAX(P[i].BirthMetallicity,1e-10));
          double age_yr=evaluate_stellar_age_Gyr(i)*1.0e9, lga=log10(DMAX(age_yr,100.));
          printf("RTDBG_LUM inputs: logM=%.4f logZ=%.4f log_age=%.4f | stellar_log_L_ion_tot=%.4f UNIT_LUM=%.4e",
              lgM, lgZ, lga, stellar_log_L_ion_tot(lgM,lgZ,lga), (double)UNIT_LUM_IN_CGS);
#if defined(RT_CHEM_PHOTOION)
          printf(" | RT_FREQ_BIN_H0=%d", (int)RT_FREQ_BIN_H0);
#endif
          printf(" | lumvec:"); int kk; for(kk=0;kk<N_RT_FREQ_BINS;kk++) printf(" [%d]=%.3e",kk,lum[kk]);
          printf("\n"); fflush(stdout);
        } } }
#endif
#ifdef RT_REINJECT_ACCRETED_PHOTONS // if this is enabled, we track how many photons the sink has accreted from gas cells and reinject them here
    in->Reinjected_Energy = 0; if(P[i].Type==5 && active_check) {in->Luminosity[N_RT_FREQ_BINS-1] += P[i].Sink_accreted_photon_energy; in->Reinjected_Energy = P[i].Sink_accreted_photon_energy;} // do NOT reset here: this function is called twice per exported source (once for local eval, once for export packing), so resetting on the first call would give remote tasks zero reinjection energy; reset happens in a post-loop instead
#endif
#if defined(RT_REPROCESS_INJECTED_PHOTONS) && defined(RT_CHEM_PHOTOION)
    in->Dt = dt;
    if(P[i].Type>0) {in->Density = P[i].DensityAroundParticle;} else {in->Density = CellP[i].Density;}
#endif
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
    {auto it = rt_inj_slot.find(i); for(k=0;k<RT_INJ_NSUM;k++) {in->WtSum[k] = (it == rt_inj_slot.end()) ? 0 : rt_inj_sum[(size_t)it->second*RT_INJ_NSUM + k];}}
#endif
}


/*! this structure defines the variables that need to be sent -back to- the 'searching' element */
struct OUTPUT_STRUCT_NAME
{ /* define variables below as e.g. "double X;" */
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
    MyDouble WtSum[RT_INJ_NSUM];
#endif
}
*DATARESULT_NAME, *DATAOUT_NAME; /* dont mess with these names, they get filled-in by your definitions automatically */

/*! this subroutine assigns the values to the variables that need to be sent -back to- the 'searching' element */
static inline void OUTPUTFUNCTION_NAME(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration)
{  /* "i" is the particle to which data from structure "out" will be assigned. mode=0 for local communication,
    =1 for data sent back from other processors. you must account for this. */
    /* example: ASSIGN_ADD(P[i].X,out->X,mode); which is short for: if(mode==0) {P[i].X=out->X;} else {P[i].X+=out->X;} */
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
    if(loop_iteration == 0)
    {
        auto it = rt_inj_slot.find(i); if(it == rt_inj_slot.end()) {return;}
        double *sum = &rt_inj_sum[(size_t)it->second*RT_INJ_NSUM];
        int k; for(k=0;k<RT_INJ_NSUM;k++) {if(mode == 0) {sum[k] = out->WtSum[k];} else {sum[k] += out->WtSum[k];}}
    }
#endif
}



/*! determine if an element is active as a source */
int rt_sourceinjection_active_check(int i);
int rt_sourceinjection_active_check(int i)
{
    if(P[i].NumNgb <= 0) return 0;
    if(P[i].KernelRadius <= 0) return 0;
    if(P[i].Mass <= 0) return 0;
    if(P[i].KernelSum_Around_RT_Source <= 0) {return 0;}
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(P[i].Type == 5 && !P[i].do_gas_search_this_timestep) return 0;
#endif
    double lum[N_RT_FREQ_BINS];
    return rt_get_source_luminosity(i,-1,lum, P, CellP);
}


/*! operations that need to be performed before entering the main loop */
void rt_source_injection_initial_operations_preloop(void);
void rt_source_injection_initial_operations_preloop(void)
{
#if !defined(RT_INJECT_PHOTONS_DISCRETELY) || (RT_SOURCES & 1)
    /* first, we do a loop over the gas particles themselves. these are trivial -- they don't need to share any information,
     they just determine their own source functions. so we don't need to do any loops. and we can zero everything before the loop below.
     The zeroing is needed whether or not gas cells are sources: continuous (non-discrete) injection adds to Rad_Je. */
    int j;
    for(j=0;j<NumPart;j++) {
        if(P[j].Type==0) {
            int k; for(k=0;k<N_RT_FREQ_BINS;k++) {CellP[j].Rad_Je[k]=0;} // need to zero -before- calling injection //
            if(!(RT_SOURCES & 1)) {continue;} // gas cells have no explicit source terms
            double lum[N_RT_FREQ_BINS];
            int active_check = rt_get_source_luminosity(j,0,lum, P, CellP);
            /* here is where we would need to code some source luminosity for the gas */
            for(k=0;k<N_RT_FREQ_BINS;k++) if(active_check) {CellP[j].Rad_Je[k]=lum[k];}
        }
    }
#else
    /* Discrete injection deposits straight into Rad_E_gamma and gas cells are not sources, so nothing in this build
       ever writes Rad_Je: it keeps the zero rt_set_simple_inits gave it (new cells are cloned from existing ones).
       The all-cell zeroing sweep is dead work on every step, and it is O(N) under a deep timestep hierarchy. */
#endif
}




/*! subroutine that actually distributes the luminosity as desired to neighbor particles in the kernel */
/*!   -- this subroutine writes to shared memory [updating the neighbor values]: need to protect these writes for openmp below. none of the modified values are read, so only the write block is protected. */
int rt_sourceinjection_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    /* Load the data for the particle */
    int j, k, n, startnode, numngb_inbox, listindex = 0;
    struct INPUT_STRUCT_NAME local;
    struct OUTPUT_STRUCT_NAME out; memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));
    if(mode == 0) {INPUTFUNCTION_NAME(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];}
    /* basic calculations */
    if(local.KernelRadius<=0) {if(mode == 0) {OUTPUTFUNCTION_NAME(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;} return 0;} // zero-extent kernel, no particles //
    double hinv, hinv3, hinv4, h2=local.KernelRadius*local.KernelRadius;
    kernel_hinv(local.KernelRadius, &hinv, &hinv3, &hinv4);
    
    /* Now start the actual operations for this particle */
    if(mode == 0) {startnode = All.MaxPart; /* root node */} else {startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode;/* open it */}
    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION // we want the 2-way search to ensure overlapping diffuse gas gets radiation
            if(All.TimeStep > 0) {numngb_inbox = ngb_treefind_pairs_threads(local.Pos, local.KernelRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);}
            else {numngb_inbox = ngb_treefind_variable_threads(local.Pos, local.KernelRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);}// we don't have the necessary weights yet on timestep 0, so we will proceed with normal injection weighting and neighbor searching
#else
            numngb_inbox = ngb_treefind_variable_threads(local.Pos, local.KernelRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
#endif            
            if(numngb_inbox < 0) {return -2;}
            for(n = 0; n < numngb_inbox; n++)
            {
                /* figure out if the neighbor is eligible to receive photons, calculate some useful quantities ahead of time */
                j = ngblist[n]; /* since we use the -threaded- version above of ngb-finding, its super-important this is the lower-case ngblist here! */
                if(P[j].Type != 0) {continue;} // require a gas particle //
                if(P[j].Mass <= 0) {continue;} // require the particle has mass //
                Vec3<double> dp = local.Pos - P[j].Pos;
                nearest_xyz(dp); /* find the closest image in the given box size  */
                double r2 = dp.norm_sq(), r, wk;
                if(r2<=0) {continue;} // same particle //
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
                if((All.TimeStep > 0) && (r2>=h2) && (r2 >= P[j].KernelRadius*P[j].KernelRadius)) {continue;} // outside kernel //
#else
                if(r2>=h2) {continue;} // outside kernel //
#endif
#ifdef SINK_WIND_SPAWN
                if(P[j].FormationTime==All.Time) {continue;} // This is a wind cell that was just spawned, and is not yet part of the volume partition, so don't inject // 
#endif
                r = sqrt(r2); // useful variables for below
                
                /* calculate the kernel weight used to apply photons to the neighbor */
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION // use the angle-weighted coupling, corrected to have no first moment about the source
                if(All.TimeStep > 0)
                {
                    wk = sink_fb_angleweight_localcoupling(j,0,r,local.KernelRadius);
                    if((wk <= 0) || isnan(wk)) {continue;}
                    Vec3<double> kdir = dp / r; /* from the cell to the source */
                    if(loop_iteration == 0)
                    {
                        int m; for(m=0;m<3;m++) {out.WtSum[1+m] -= wk*kdir[m]; out.WtSum[4+m] += wk*kdir[m]*kdir[m];}
                        out.WtSum[0] += wk; out.WtSum[7] += wk*kdir[0]*kdir[1]; out.WtSum[8] += wk*kdir[1]*kdir[2]; out.WtSum[9] += wk*kdir[0]*kdir[2];
                        continue;
                    }
                    wk *= rt_injection_moment_correction(local.WtSum, kdir); /* the shares sum to one over the cells summed in pass 0 */
                    if(!(wk > 0)) {continue;}
                } else {wk = (1 - r2*hinv*hinv) / local.KernelSum_Around_RT_Source;}
#else
                wk = (1 - r2*hinv*hinv) / local.KernelSum_Around_RT_Source;
#endif
                
#ifdef RT_EVOLVE_INTENSITIES /* additional weights needed to deal with directionality if we are using the intensity evolution module */
                int kx; double angle_wt_Inu_sum=0, angle_wt_Inu[N_RT_INTENSITY_BINS];
                // pre-compute a set of weights based on the projection of the particle position along the radial direction for the radiation direction //
                for(kx=0;kx<N_RT_INTENSITY_BINS;kx++)
                {
                    double cos_t=0; int kq; for(kq=0;kq<3;kq++) {cos_t+=All.Rad_Intensity_Direction[kx][kq]*dp[kq]/r;}
                    double wt_function = cos_t*cos_t*cos_t*cos_t; if(cos_t < 0) {wt_function=0;}
                    angle_wt_Inu[kx] = wt_function; angle_wt_Inu_sum += angle_wt_Inu[kx];
                }
#endif

                /* now actually apply the photon coupling for each RHD bin */
#ifdef GALSF_RESOLVEDISM_ISOLATED_FB_TEST
                { static int rtdbg_nd=0; if(rtdbg_nd<50 && local.Luminosity[0]>0) { rtdbg_nd++;
                    printf("RTDBG_DEPOSIT cell=%llu r=%.4e h=%.4e wk=%.6e L0=%.6e dE0(rate)=%.6e\n",
                        (unsigned long long)P[j].ID, r, local.KernelRadius, wk,
                        local.Luminosity[0], wk*local.Luminosity[0]); fflush(stdout); } }
#endif
                for(k=0;k<N_RT_FREQ_BINS;k++)
                {
                    double dE=0; dE = wk * local.Luminosity[k]; int kv; kv=0;
                    Vec3<double> dfluxes = {};

#if !defined(RT_INJECT_PHOTONS_DISCRETELY) /* the only accumulation into Rad_Je: the preloop's per-step zeroing is compiled out exactly when this is (and gas cells are not sources); add a writer under discrete injection and that #if must change too */
                    #pragma omp atomic
                    CellP[j].Rad_Je[k] += dE; // inject photons as a source term, terms like fluxes, intensities, etc, will all be calculated later
#endif
                    

#if defined(RT_INJECT_PHOTONS_DISCRETELY_ADD_MOMENTUM_FOR_LOCAL_EXTINCTION) || defined(RT_REPROCESS_INJECTED_PHOTONS)
                    // add discrete photon momentum from un-resolved absorption //
                    double x_abs = 2. * CellP[j].Rad_Kappa[k] * (CellP[j].Density*All.cf_a3inv) * (DMAX(2.*P[j].Get_Particle_Size(), DMAX(local.KernelRadius, r))) * All.cf_atime; // effective optical depth through particle
                    double slabfac_x = x_abs * slab_averaging_function(x_abs); // 1-exp(-x)
                    if(isnan(slabfac_x)||(slabfac_x<=0)) {slabfac_x=0;} else if(slabfac_x>1) {slabfac_x=1;}
#if !defined(RT_DISABLE_RAD_PRESSURE) && defined(RT_INJECT_PHOTONS_DISCRETELY_ADD_MOMENTUM_FOR_LOCAL_EXTINCTION)
                    double dE_emitted = dE; /* returned accreted radiation was diffuse when captured: it is given back as energy, without the momentum of a first absorption */
#ifdef RT_REINJECT_ACCRETED_PHOTONS
                    if(k==N_RT_FREQ_BINS-1) {dE_emitted -= wk * local.Reinjected_Energy; if(dE_emitted < 0) {dE_emitted = 0;}}
#endif
                    double dv = -slabfac_x * dE_emitted / (C_LIGHT_CODE_REDUCED * P[j].Mass); // total absorbed momentum (needs multiplication by dp[kv]/r for directionality)
#ifdef FREEZE_HYDRO_FULL
                    for(kv=0;kv<3;kv++) { /* frozen gas keeps its velocity: record the momentum instead */
                        double dp_tmp = dv*(dp[kv]/r)*All.cf_atime * P[j].Mass;
                        #pragma omp atomic
                        CellP[j].FrozenRadMom_Injection[kv] += dp_tmp;
                    }
#else
                    for(kv=0;kv<3;kv++) {
                        double dv_tmp = dv*(dp[kv]/r)*All.cf_atime;
                        #pragma omp atomic
                        P[j].Vel[kv] += dv_tmp;
                        #pragma omp atomic
                        CellP[j].VelPred[kv] += dv_tmp;
                        #pragma omp atomic
                        P[j].dp[kv] += dv_tmp * P[j].Mass;
                    } // applies direction and converts to code units
                    force_note_motion_change(j); /* this cell now moves faster than the nodes above it know */
#endif
#endif
#endif


#ifdef RT_REPROCESS_INJECTED_PHOTONS // conserving photon energy, put only the un-absorbed component of the current band into that band, putting the rest in its "donation" bin (ionizing->optical, all others->IR). This would happen anyway during the routine for resolved absorption, but this may more realistically handle situations where e.g. your dust destruction front is at totally unresolved scales and you don't want to spuriously ionize stuff on larger scales. Assume isotropic re-radiation, so inject only energy for the donated bin and not net flux/momentum.
                    double dE_donation=0; int donation_bin=rt_get_donation_target_bin(k), do_donation=0; if(donation_bin > -1) {do_donation = 1;}
#ifdef RT_CHEM_PHOTOION  // figure out if we have enough photons to carve a Stromgren sphere through this cell. If yes, inject ionizing radiation, otherwise more accurate to downgrade it to model an unresolved HII region
                    if(RT_BAND_IS_IONIZING(k)){
                        double stellum=0;
                        if(local.Dt > 0) {
#if (RT_CHEM_PHOTOION==1)
                            stellum = local.Luminosity[RT_FREQ_BIN_H0];
#else
                            int k2; for(k2=RT_FREQ_BIN_H0; k2 < RT_FREQ_BIN_H0 + 4; k2++) {stellum += local.Luminosity[k2];} // add up total ionizing photon energy
#endif
                            stellum *= 1. / (C_LIGHT_CODE_REDUCED/C_LIGHT_CODE) / local.Dt * UNIT_LUM_IN_CGS; // convert energy to luminosity in cgs
                        }
                        double RHII = 4.01e-9*pow(stellum,0.333)*pow(local.Density*All.cf_a3inv*UNIT_DENSITY_IN_CGS,-0.66667) / UNIT_LENGTH_IN_CGS;
                        if(DMAX(r, P[j].Get_Particle_Size())*All.cf_atime < RHII) {do_donation = 0;} // don't inject ionizing photons outside the Stromgren radius
                    }
#endif
#ifdef RT_INFRARED
                    if(k==RT_FREQ_BIN_INFRARED) {do_donation = 0;} // IR just reprocesses to IR, so don't change dE if we're doing IR here
#endif                        
                    if(do_donation) {dE_donation=slabfac_x*dE; dE *= fabs(1-slabfac_x);}
#endif // RT_REPROCESS_INJECTED_PHOTONS

#if defined(RT_EVOLVE_FLUX) && (defined(RT_INJECT_PHOTONS_DISCRETELY_ADD_MOMENTUM_FOR_LOCAL_EXTINCTION) || (defined(RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION) && defined(RT_INJECT_PHOTONS_DISCRETELY))) /* also without radiation pressure, so that M1 need not infer the direction of the injected photons from gradients next to the source */ /* when we use these flags, we add the 'full' optically-thin flux directly to the neighbor cells. a more general formulation allows these fluxes to build up self-consistently, since we don't know a-priori what these 'should' be */
                    double dflux = -dE * C_LIGHT_CODE_REDUCED / r;
                    dfluxes += dflux*dp;
#endif

                    
#if defined(RT_INJECT_PHOTONS_DISCRETELY)
                    /* now add the actual photon energies */
                    #pragma omp atomic
                    CellP[j].Rad_E_gamma[k] += dE; // dump discretely (noisier, but works smoothly with large timebin hierarchy)
#if defined(RT_DIAG_IR_DOUBLE_COUNT) && defined(RT_INFRARED)
                    rt_diag_add(RT_DIAG_INJECTED, k, dE);
#ifdef RT_REPROCESS_INJECTED_PHOTONS
                    if(donation_bin > -1) {rt_diag_add(RT_DIAG_INJECTED, donation_bin, dE_donation);}
#endif
#endif
#ifdef RT_EVOLVE_ENERGY
                    #pragma omp atomic
                    CellP[j].Rad_E_gamma_Pred[k] += dE;
#endif
#ifdef RT_REPROCESS_INJECTED_PHOTONS
                    if(donation_bin > -1) {
                        #pragma omp atomic
                        CellP[j].Rad_E_gamma[donation_bin] += dE_donation;
                    } // dump energy to other bin if using sub-grid reprocessing model
#ifdef RT_EVOLVE_ENERGY
		            if(donation_bin > -1) {
                        #pragma omp atomic
                        CellP[j].Rad_E_gamma_Pred[donation_bin] += dE_donation;
                    }
#endif
#endif
#ifdef RT_EVOLVE_INTENSITIES
                    double dflux = dE / angle_wt_Inu_sum; // have to add directly to the intensities since Rad_E_gamma here is actually a derived variable
                    for(kv=0;kv<N_RT_INTENSITY_BINS;kv++) {
                        double dI_temp = dflux * angle_wt_Inu[N_RT_INTENSITY_BINS];
                        #pragma omp atomic
                        CellP[j].Rad_Intensity[k][kv] += dI_temp;
                        #pragma omp atomic
                        CellP[j].Rad_Intensity_Pred[k][kv] += dI_temp;
                    }
#endif

#if defined(RT_EVOLVE_FLUX) // add relativistic corrections here, which should be there in general. however we will ignore [here] the 'back-reaction' term, since we're assuming the source is a star or something like that, where this would be negligible. gas self gain/loss is handled separately.
                    {int kv; for(kv=0;kv<3;kv++) {dfluxes[kv] += dE * (RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS*local.Vel[kv]/All.cf_atime);}}
#ifdef GRAIN_RDI_TESTPROBLEM_LIVE_RADIATION_INJECTION
                    double qtau=(0.75*All.Grain_Q_at_MaxGrainSize)/((All.Grain_Internal_Density/UNIT_DENSITY_IN_CGS)*(All.Grain_Size_Max/UNIT_LENGTH_IN_CGS)), e0=(P[j].Mass/CellP[j].Density)*All.Vertical_Grain_Accel/qtau,tau_tot=All.Dust_to_Gas_Mass_Ratio*qtau,flux_egy_0=C_LIGHT_CODE_REDUCED*DMAX(CellP[j].Rad_E_gamma[k],CellP[j].Rad_E_gamma_Pred[k])/(1.+3.*tau_tot),f0=DMAX(flux_egy_0,DMAX(C_LIGHT_CODE_REDUCED*e0,DMAX(CellP[j].Rad_Flux[k][2],CellP[j].Rad_Flux_Pred[k][2])));
                    dfluxes[0]=0; dfluxes[1]=0; dfluxes[2]=f0; /* for now, for this special problem setup, we have everything hard-coded here to ensure it obeys the desired flux boundary condition */
                    {
                        #pragma omp atomic
                        CellP[j].Rad_Flux[k][0]=0;
                        #pragma omp atomic
                        CellP[j].Rad_Flux[k][1]=0;
                        #pragma omp atomic
                        CellP[j].Rad_Flux[k][2]=0;
                        #pragma omp atomic
                        CellP[j].Rad_Flux_Pred[k][0]=0;
                        #pragma omp atomic
                        CellP[j].Rad_Flux_Pred[k][1]=0;
                        #pragma omp atomic
                        CellP[j].Rad_Flux_Pred[k][2]=0;
                    }
                    //{double dflux=dE*C_LIGHT_CODE_REDUCED; dfluxes[2] += dflux;}
#endif
                    {int kv; for(kv=0;kv<3;kv++) {
                        #pragma omp atomic
                        CellP[j].Rad_Flux[k][kv] += dfluxes[kv]; // actually apply the variable update
                        #pragma omp atomic
                        CellP[j].Rad_Flux_Pred[k][kv] += dfluxes[kv]; // actually apply the variable update
                    }}

#endif
                    
#endif // RT_INJECT_PHOTONS_DISCRETELY
                }                
            } // for(n = 0; n < numngb; n++)
        } // while(startnode >= 0)
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                startnode = DATAGET_NAME[target].NodeList[listindex];
                if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;}	/* open it */
            }
        } // if(mode == 1)
    } // while(startnode >= 0)
    if(mode == 0) {OUTPUTFUNCTION_NAME(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
} 



/*! routine to do the top-level loop over particles, for the source injection (photons put into surrounding gas) */
void rt_source_injection(void)
{
    PRINT_STATUS(" ..injecting radiation onto grid for RHD steps");
    rt_source_injection_initial_operations_preloop(); /* operations before the main loop */
    /* Rank-uniform early-out. The generic loop below pays an Alltoall + Barrier + two Allreduces per iteration and an
       O(MaxPart) memset even when no rank has an active source, which is the common case deep in the timestep
       hierarchy. Every rank must take the same branch (a source's neighbours can live on other ranks), so the local
       flag is reduced; the check is the loop's own CONDITIONFUNCTION, so the active set is unchanged. */
    int any_source_local = 0, any_source_global = 0;
    for(int i : ActiveParticleList) {if(rt_sourceinjection_active_check(i)) {any_source_local = 1; break;}}
    MPI_Allreduce(&any_source_local, &any_source_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(any_source_global)
    {
#ifdef RT_SINK_ANGLEWEIGHT_PHOTON_INJECTION
    rt_inj_slot.clear();
    for(int i : ActiveParticleList) {if(rt_sourceinjection_active_check(i)) {int n_slot = (int)rt_inj_slot.size(); rt_inj_slot[i] = n_slot;}}
    rt_inj_sum.assign(rt_inj_slot.size()*RT_INJ_NSUM, 0.);
    int loop_first = (All.TimeStep > 0) ? 0 : 1; /* no angle weights before the first sink pass: deposit only, with kernel weights */
#else
    int loop_first = 1;
#endif
    #include "../system/code_block_xchange_perform_ops_malloc.h" /* this calls the large block of code which contains the memory allocations for the MPI/OPENMP/Pthreads parallelization block which must appear below */
    for(loop_iteration=loop_first; loop_iteration<=1; loop_iteration++)
    {
    #include "../system/code_block_xchange_perform_ops.h" /* this calls the large block of code which actually contains all the loops, MPI/OPENMP/Pthreads parallelization */
    }
    #include "../system/code_block_xchange_perform_ops_demalloc.h" /* this de-allocates the memory for the MPI/OPENMP/Pthreads parallelization block which must appear above */
    }
    force_raise_noted_motion_bounds(); /* kicked cells: raise the bounds above them before the next node drift */
#ifdef RT_REINJECT_ACCRETED_PHOTONS
    /* reset after all injection (local+remote) is complete. Only a sink active this step can hold a non-zero value:
       accretion credits it through SinkTempInfo (active sinks only) and it is cleared at the end of every active
       step, so the active list is the whole set and the all-particle sweep is not needed. */
    for(int i : ActiveParticleList) {if(P[i].Type==5) {P[i].Sink_accreted_photon_energy = 0;}}
#endif
    CPU_Step[CPU_RTNONFLUXOPS] += measure_time(); /* collect timings and reset clock for next timing */
}
#include "../system/code_block_xchange_finalize.h" /* de-define the relevant variables and macros to avoid compilation errors and memory leaks */





#endif
