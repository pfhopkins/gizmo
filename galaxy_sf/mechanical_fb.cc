#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"

/* Routines for mechanical feedback/enrichment models: stellar winds, supernovae, etc
 * This file was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifdef GALSF_FB_MECHANICAL

int N_Gas_Couplings_ThisTask; // define variable to use below to record if and how many times a coupling to a cell occurs in a timestep per MPI task
#ifdef ENERGY_BUDGET_DIAGNOSTIC
static double EnergyBudget_MechFB_dE = 0; /* this rank's cumulative change in gas thermal+kinetic energy applied by mechanical feedback */
double energy_budget_mechfb_injected_local(void) {return EnergyBudget_MechFB_dE;}
#endif

int addFB_evaluate_active_check(int i, int fb_loop_iteration);
int addFB_evaluate_active_check(int i, int fb_loop_iteration)
{
    if(P[i].Type <= 1) {return 0;} // note quantities used here must -not- change in the loop [hence not using mass here], b/c can change offsets for return from different processors, giving a negative mass and undefined behaviors
    if(P[i].KernelRadius <= 0) {return 0;}
    if(P[i].NumNgb <= 0) {return 0;}
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
    if(P[i].Type == 5 && !P[i].do_gas_search_this_timestep) {return 0;}
#endif
    if(P[i].SNe_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==0) {return 1;}}
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
    if(P[i].MassReturn_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==1) {return 1;}}
#ifdef GALSF_FB_FIRE_RPROCESS
    if(P[i].RProcessEvent_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==2) {return 1;}}
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    if(P[i].AgeDeposition_ThisTimeStep>0) {if(fb_loop_iteration<0 || fb_loop_iteration==3) {return 1;}}
#endif
#endif
    return 0;
}


void determine_where_SNe_occur(void)
{
    if(All.Time<=0) return;
    int i; double dt,star_age,npossible,nhosttotal,ntotal,ptotal,dtmean,rmean;
    npossible=nhosttotal=ntotal=ptotal=dtmean=rmean=0;
    double mpi_npossible,mpi_nhosttotal,mpi_ntotal,mpi_ptotal,mpi_dtmean,mpi_rmean;
    mpi_npossible=mpi_nhosttotal=mpi_ntotal=mpi_ptotal=mpi_dtmean=mpi_rmean=0;
    // loop over particles //
    for (int i : ActiveParticleList)
    {
        P[i].SNe_ThisTimeStep=0;
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
        P[i].MassReturn_ThisTimeStep=0;
#ifdef GALSF_FB_FIRE_RPROCESS
        P[i].RProcessEvent_ThisTimeStep=0;
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
        P[i].AgeDeposition_ThisTimeStep=0;
#endif
#endif
    

#if defined(SINGLE_STAR_SINK_DYNAMICS)
        if(P[i].Type == 0) {continue;} // any non-gas type is eligible to be a 'star' here
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
        if(P[i].Type == 5)
        {   // single sink type, for type 5
            if((P[i].ProtoStellarStage != 5) && (P[i].ProtoStellarStage != 6)) {continue;} // only MS or SN-tagged particles eligible to have winds or SN in this routine
        } else { // stellar population type allowed here
            if(All.ComovingIntegrationOn) {if(P[i].Type != 4) {continue;}} // in cosmological simulations, 'stars' have particle type=4
            if(All.ComovingIntegrationOn==0) {if((P[i].Type<2)||(P[i].Type>4)) {continue;}} // in non-cosmological sims, types 2,3,4 are valid 'stars'
        }
#endif
#else
        if(All.ComovingIntegrationOn) {if(P[i].Type != 4) {continue;}} // in cosmological simulations, 'stars' have particle type=4
        if(All.ComovingIntegrationOn==0) {if((P[i].Type<2)||(P[i].Type>4)) {continue;}} // in non-cosmological sims, types 2,3,4 are valid 'stars'
#endif
        if(P[i].Mass<=0) {continue;}
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
        if(STELLA_OWNS_STAR(P[i])) {continue;} /* Stella stars are evolved by resolvedism_fb */
#endif
        dt = get_particle_feedback_timestep_in_physical(i);
#ifdef SINK_INTERACT_ON_GAS_TIMESTEP
        if(P[i].Type == 5) {dt = P[i].dt_since_last_gas_search;}
#endif
        if(dt<=0) {continue;} // no time, no events
        star_age = evaluate_stellar_age_Gyr(i);
        if(star_age<=0) {continue;} // unphysical age, no events
        // now use a calculation of mechanical event rates to determine where/when the events actually occur //
        npossible++;
        double RSNe = mechanical_fb_calculate_eventrates(i,dt);
        rmean += RSNe; ptotal += RSNe * (P[i].Mass*UNIT_MASS_IN_SOLAR) * (dt*UNIT_TIME_IN_MYR);
#ifdef GALSF_SFR_IMF_SAMPLING
        if(P[i].Type<5) {if(P[i].IMF_NumMassiveStars>0) {P[i].IMF_NumMassiveStars=DMAX(0,P[i].IMF_NumMassiveStars-P[i].SNe_ThisTimeStep);}} // lose an O-star for every SNe //
#endif
        if(P[i].SNe_ThisTimeStep>0) {ntotal+=P[i].SNe_ThisTimeStep; nhosttotal++;}
        dtmean += dt;
    } // for (int i : ActiveParticleList) //

    {
        double sne_loc[6] = {dtmean, rmean, ptotal, nhosttotal, ntotal, npossible}, sne_tot[6];
        MPI_Reduce(sne_loc, sne_tot, 6, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD); /* log-file statistics only */
        mpi_dtmean = sne_tot[0]; mpi_rmean = sne_tot[1]; mpi_ptotal = sne_tot[2]; mpi_nhosttotal = sne_tot[3]; mpi_ntotal = sne_tot[4]; mpi_npossible = sne_tot[5];
    }

    if(ThisTask == 0)
    {
        if(mpi_ntotal > 0 && mpi_nhosttotal > 0 && mpi_dtmean > 0)
        if(mpi_npossible>0)
        {
            mpi_dtmean /= mpi_npossible; mpi_rmean /= mpi_npossible;
            fprintf(FdSNeFBLogFile, "%.16g %g %g %g %g %g %g \n", All.Time,mpi_npossible,mpi_nhosttotal,mpi_ntotal,mpi_ptotal,mpi_dtmean,mpi_rmean); fflush(FdSNeFBLogFile);
        }
        if(All.HighestActiveTimeBin == All.HighestOccupiedTimeBin) {fflush(FdSNeFBLogFile);}
    } // if(ThisTask == 0) //

} // void determine_where_SNe_occur() //



/* this is a temporary structure for quantities used ONLY in the loops below,
 for example for ensuring conservation if there are many overlapping events */
static struct temporary_mech_fb_data_tohold
{
    int N_injected; double m_injected, p_injected[3], KE_injected, TE_injected, Z_injected[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION];
#if defined(GALSF_ISMDUSTCHEM_MODEL)
    double Mass_Where_Dust_Shocked;
#endif
}
*LocalGasMechFBInfoTemp;





#define CORE_FUNCTION_NAME addFB_evaluate /* name of the 'core' function doing the actual inter-neighbor operations. this MUST be defined somewhere as "int CORE_FUNCTION_NAME(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)" */
#define INPUTFUNCTION_NAME particle2in_addFB    /* name of the function which loads the element data needed (for e.g. broadcast to other processors, neighbor search) */
#define OUTPUTFUNCTION_NAME out2particle_addFB  /* name of the function which takes the data returned from other processors and combines it back to the original elements */
#define CONDITIONFUNCTION_FOR_EVALUATION if(addFB_evaluate_active_check(i,loop_iteration)) /* function for which elements will be 'active' and allowed to undergo operations. can be a function call, e.g. 'density_is_active(i)', or a direct function call like 'if(P[i].Mass>0)' */
#include "../system/code_block_xchange_initialize.h" /* pre-define all the ALL_CAPS variables we will use below, so their naming conventions are consistent and they compile together, as well as defining some of the function calls needed */

// define kernel structure (purely for convenience, will hold variables below) //
struct kernel_addFB {Vec3<double> dp; double r, wk, dwk, hinv, hinv3, hinv4;};

struct OUTPUT_STRUCT_NAME
{
    MyFloat M_coupled, Area_weighted_sum[AREA_WEIGHTED_SUM_ELEMENTS];
}
*DATARESULT_NAME, *DATAOUT_NAME;


void particle2in_addFB(struct addFB_evaluate_data_in_ *in, int i, int loop_iteration)
{
    // pre-assign various values that will be used regardless of feedback physics //
    int k; in->Pos = P[i].Pos; in->Vel = P[i].Vel;
    double heff = P[i].KernelRadius / P[i].NumNgb; in->V_i = heff*heff*heff; in->KernelRadius = P[i].KernelRadius;
#ifdef METALS
    for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {in->yields[k]=0.0;}
#endif
    for(k=0;k<AREA_WEIGHTED_SUM_ELEMENTS;k++) {in->Area_weighted_sum[k] = P[i].Area_weighted_sum[k];}
    in->Msne = 0; in->unit_mom_SNe = 0; in->SNe_v_ejecta = 0;
    if((P[i].DensityAroundParticle <= 0)||(P[i].Mass <= 0)) {return;} // events not possible [catch for mass->0]
    if(loop_iteration < 0) /* weighting loops. The second (-1) builds the mass-loading weights mu_inv = 1/(1 + w Msne/m_j), so it needs the
                              ejecta mass the coupling loop will use, not the star particle's: SNe if any this step, else stellar mass loss */
    {
        in->Msne = P[i].Mass;
        if(loop_iteration == -1)
        {
            int channel = -1;
#if defined(GALSF_FB_MECHANICAL) && defined(GALSF_FB_FIRE_STELLAREVOLUTION)
            if(P[i].SNe_ThisTimeStep > 0) {channel = 0;} else if(P[i].MassReturn_ThisTimeStep > 0) {channel = 1;}
#endif
            if(channel >= 0)
            {
#ifdef SNE_NONSINK_SPAWN
                double unspawned_0 = P[i].unspawned_wind_mass; /* the SN routine books the spawned fraction: undo it, the coupling loop will */
#endif
                particle2in_addFB_fromstars(in, i, channel);
#ifdef SNE_NONSINK_SPAWN
                P[i].unspawned_wind_mass = unspawned_0;
#endif
            }
        }
        in->unit_mom_SNe = 1.e-4; in->SNe_v_ejecta = 1.0e-4; return;
    }
    particle2in_addFB_fromstars(in,i,loop_iteration); // subroutine that actually deals with the assignment of feedback properties
    in->unit_mom_SNe = in->Msne * in->SNe_v_ejecta;
}

void out2particle_addFB(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration)
{
    if(P[i].Mass > 0)
    {
        if(loop_iteration < 0)
        {
            int k=0, kmin=0, kmax=7; if(loop_iteration == -1) {kmin=kmax; kmax=AREA_WEIGHTED_SUM_ELEMENTS;}
#ifdef GALSF_USE_SNE_ONELOOP_SCHEME
            kmin=0; kmax=AREA_WEIGHTED_SUM_ELEMENTS;
#endif
            for(k=kmin;k<kmax;k++) {ASSIGN_ADD(P[i].Area_weighted_sum[k], out->Area_weighted_sum[k], mode);}
        } else {
            P[i].dp -= out->M_coupled * P[i].Vel; /* track momentum change from mass loss for tree node update */
            P[i].Mass -= out->M_coupled; if((P[i].Mass<0)||(isnan(P[i].Mass))) {P[i].Mass=0;} if(P[i].Type==0) {CellP[i].Mass = P[i].Mass;}
            force_note_mass_change(i);
#ifdef SINGLE_STAR_FB_WINDS
            P[i].Sink_Mass -= out->M_coupled; if((P[i].Sink_Mass<0)||(isnan(P[i].Sink_Mass))) {P[i].Sink_Mass=0;}
#endif
        }
    }
}


/* here we have the subroutine that is the work center of this module. does the key calculations over neighbors and actually couples the relevant feedback quantities */
/*!   -- this subroutine [in all versions] writes important conservative variables to shared memory [updating the neighbor values]:
        we need to protect these writes for openmp (thread safety) below. the read-in values are themselves modified, so we need to protect -both- the read and write operations in all cases */

#ifdef GALSF_USE_SNE_ONELOOP_SCHEME

int addFB_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int startnode, numngb_inbox, listindex = 0, j, k, n;
    double u,r2,h2,kernel_zero,wk,dM,dP,E_coupled,dP_sum,dP_boost_sum;
    struct kernel_addFB kernel; struct addFB_evaluate_data_in_ local; struct OUTPUT_STRUCT_NAME out;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));
    kernel_main(0.0,1.0,1.0,&kernel_zero,&wk,-1); wk=0;
    if(mode == 0) {particle2in_addFB(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];} /* Load the data for the particle injecting feedback */
    if(local.Msne<=0) {return 0;} // no SNe for the origin particle! nothing to do here //
    if(local.KernelRadius<=0) {return 0;} // zero-extent kernel, no particles //
    h2 = local.KernelRadius*local.KernelRadius; kernel_hinv(local.KernelRadius, &kernel.hinv, &kernel.hinv3, &kernel.hinv4);
    double unitlength_in_kpc=UNIT_LENGTH_IN_KPC * All.cf_atime, density_to_n=All.cf_a3inv*UNIT_DENSITY_IN_NHCGS, unit_egy_SNe = 1.0e51/UNIT_ENERGY_IN_CGS; // some units (just used below, but handy to define for clarity) //

#if defined(CR_DYNAMICAL_INJECTION_IN_SNE)
    double CR_energy_to_inject = 0; // account for energy going into CRs, so we don't 'double count' //
    if((local.SNe_v_ejecta > 1000./UNIT_VEL_IN_KMS))
    {
        local.SNe_v_ejecta *= sqrt(1.-All.CosmicRay_SNeFraction);
        CR_energy_to_inject = (All.CosmicRay_SNeFraction/(1.-All.CosmicRay_SNeFraction)) * 0.5 * local.Msne * local.SNe_v_ejecta * local.SNe_v_ejecta;
    }
#endif

    // now define quantities that will be used below //
    double Esne51; Esne51 = 0.5*local.SNe_v_ejecta*local.SNe_v_ejecta*local.Msne / unit_egy_SNe;
    double RsneKPC, RsneKPC_0; RsneKPC=0.; RsneKPC_0=(0.0284/unitlength_in_kpc) * pow(1+Esne51,0.286); //Cioffi: weak external pressure
    double r2max_phys = 2.0/unitlength_in_kpc; r2max_phys *= r2max_phys; // no super-long-range effects allowed! (of course this is arbitrary in code units) //

    /* Now start the actual FB computation for this particle */
    if(mode == 0) {startnode = All.MaxPart;} else {startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode;} /* root node & node opening */
    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
            numngb_inbox = ngb_treefind_pairs_threads(local.Pos, local.KernelRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
            if(numngb_inbox < 0) {return -2;}

            E_coupled = dP_sum = dP_boost_sum = 0;
            for(n = 0; n < numngb_inbox; n++)
            {
                j = ngblist[n]; /* since we use the -threaded- version above of ngb-finding, its super-important this is the lower-case ngblist here! */
                if(P[j].Type != 0) {continue;} // require a gas particle //
#ifdef SINK_WIND_SPAWN
                if(P[j].ID == All.SpawnedWindCellID) {continue;} // dont couple to jet cells
#endif
                double Mass_j, InternalEnergy_j, rho_j, Vel_j[3]; // initialize holders for the local variables that might change below
                #pragma omp atomic read
                Mass_j = P[j].Mass; // this can get modified below, so we need to read it thread-safe now
                
                // quick block of checks to make sure it's actually worth continuing!
                if(Mass_j <= 0) continue; // require the particle has mass //
                kernel.dp = local.Pos - P[j].Pos;
                nearest_xyz(kernel.dp); // find the closest image in the given box size  //
                r2 = kernel.dp.norm_sq();
                if(r2<=0) {continue;} // same particle //
                double h2j = P[j].KernelRadius * P[j].KernelRadius;
                if((r2>h2)&&(r2>h2j)) {continue;} // outside kernel (in both 'directions') //
                if(r2 > r2max_phys) {continue;} // outside long-range cutoff //
                kernel.r = sqrt(r2); if(kernel.r <= 0) {continue;}

                // calculate kernel quantities //
                #pragma omp atomic read
                rho_j = CellP[j].Density;
                u = kernel.r * kernel.hinv;
                double hinv_j = 1./P[j].KernelRadius, hinv3_j = hinv_j*hinv_j*hinv_j; /* note these lines and many below assume 3D sims! */
                double wk_j = 0, dwk_j = 0, u_j = kernel.r * hinv_j, hinv4_j = hinv_j*hinv3_j, V_j = Mass_j / rho_j;
                if(u<1) {kernel_main(u, kernel.hinv3, kernel.hinv4, &kernel.wk, &kernel.dwk, 1);} else {kernel.dwk=kernel.wk=0;}
                if(u_j<1) {kernel_main(u_j, hinv3_j, hinv4_j, &wk_j, &dwk_j, 1);} else {wk_j=dwk_j=0;}
                if(local.V_i<0 || isnan(local.V_i)) {local.V_i=0;}
                if(V_j<0 || isnan(V_j)) {V_j=0;}
                double face_area = fabs(local.V_i*local.V_i*kernel.dwk + V_j*V_j*dwk_j); // effective face area //
                wk = 0.5 * (1 - 1/sqrt(1 + face_area / (M_PI*kernel.r*kernel.r))); // corresponding geometric weight //
                if((wk <= 0)||(isnan(wk))) continue; // no point in going further, there's no physical weight here
                double wk_vec[AREA_WEIGHTED_SUM_ELEMENTS]={0}, wk_tmp=0;
                wk_vec[0] = wk;
                wk_tmp=wk*kernel.dp[0]/kernel.r; if(kernel.dp[0]>0) {wk_vec[1]=wk_tmp;} else {wk_vec[2]=wk_tmp;}
                wk_tmp=wk*kernel.dp[1]/kernel.r; if(kernel.dp[1]>0) {wk_vec[3]=wk_tmp;} else {wk_vec[4]=wk_tmp;}
                wk_tmp=wk*kernel.dp[2]/kernel.r; if(kernel.dp[2]>0) {wk_vec[5]=wk_tmp;} else {wk_vec[6]=wk_tmp;}

                // if loop_iteration==-1, this is a pre-calc loop to get the relevant weights for coupling //
                if(loop_iteration < 0)
                {
                    for(k=0;k<AREA_WEIGHTED_SUM_ELEMENTS;k++) out.Area_weighted_sum[k] += wk_vec[k];
                    continue;
                }
                // NOW do the actual feedback calculation //
                double wk_norm = 1. / (MIN_REAL_NUMBER + fabs(local.Area_weighted_sum[0])); // normalization for scalar weight sum
                wk *= wk_norm; // this way wk matches the value summed above for the weighting //
                if((wk <= 0)||(isnan(wk))) continue;

                // ok worth initializing other variables we will use below
                #pragma omp atomic read
                InternalEnergy_j = CellP[j].InternalEnergy; // this can get modified below, so we need to read it thread-safe now
                for(k=0;k<3;k++) {
                    #pragma omp atomic read
                    Vel_j[k] = P[j].Vel[k]; // this can get modified below, so we need to read it thread-safe now
                }
                double InternalEnergy_j_0 = InternalEnergy_j, Mass_j_0 = Mass_j, rho_j_0 = rho_j, Vel_j_0[3]; for(k=0;k<3;k++) {Vel_j_0[k]=Vel_j[k];} // save initial values to use below
                double Vel_star_j[3]; {double dv_sj[3]; for(k=0;k<3;k++) {dv_sj[k] = local.Vel[k] - Vel_j[k];} NGB_SHEARBOX_BOUNDARY_VELCORR_(local.Pos,P[j].Pos,dv_sj,1); for(k=0;k<3;k++) {Vel_star_j[k] = Vel_j[k] + dv_sj[k];}} // star velocity in j's frame (differs across shearing-box boundaries)
#ifdef METALS
                double Metallicity_j[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION], Metallicity_j_0[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION];
                for(k=0;k<NUM_METAL_SPECIES;k++) {
                    #pragma omp atomic read
                    Metallicity_j[k] = P[j].Metallicity[k]; // this can get modified below, so we need to read it thread-safe now
                }
#if defined(GALSF_ISMDUSTCHEM_MODEL)
                double Mass_Where_Dust_Shocked=0.; // mass fraction of gas cleared of dust from SNe
                for(k=NUM_METAL_SPECIES;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {
                    #pragma omp critical(_feedbackreturnyieldsFIRE2_)
                    Metallicity_j[k] = return_ismdustchem_species_of_interest_for_diffusion_and_yields(j,k, Mass_j_0); // load local scalar dust properties, note for grain size evolution this includes dust grain bin mass and number but they still work as scalars
                }
#endif
                for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {Metallicity_j_0[k] = Metallicity_j[k];} // save initial values to  use below
#endif
                
                /* define initial mass and ejecta velocity in this 'cone' */
                double v_bw[3]={0}, e_shock=0, pnorm = 0, pvec[3]={0};
                for(k=0; k<3; k++)
                {
                    double q; q = 0; int i1=2*k+1, i2=i1+1;
                    double q_i1 = fabs(local.Area_weighted_sum[i1]);
                    double q_i2 = fabs(local.Area_weighted_sum[i2]);
                    if((q_i1>MIN_REAL_NUMBER)&&(q_i2>MIN_REAL_NUMBER))
                    {
                        double rr = q_i2/q_i1;
                        double rr2 = rr * rr;
                        if(wk_vec[i1] != 0)
                        {
                            q += wk_norm * wk_vec[i1] * sqrt(0.5*(1.0+rr2));
                        } else {
                            q += wk_norm * wk_vec[i2] * sqrt(0.5*(1.0+1.0/rr2));
                        }
                    } else {
                        q += wk_norm * (wk_vec[i1] + wk_vec[i2]);
                    }
                    pvec[k] = -q;
                    pnorm += pvec[k]*pvec[k];
                }
                pnorm = sqrt(pnorm);

                wk = pnorm; // this (vector norm) is the new 'weight function' for our purposes
                dM = wk * local.Msne;

                /* now, add contribution from relative star-gas particle motion to shock energy */
                for(k=0;k<3;k++)
                {
                    v_bw[k] = local.SNe_v_ejecta*pvec[k]/pnorm + (Vel_star_j[k]-Vel_j[k])/All.cf_atime;
                    e_shock += v_bw[k]*v_bw[k];
                }
                double mj_preshock, dM_ejecta_in, massratio_ejecta, mu_j;
                mj_preshock = Mass_j;
                dM_ejecta_in = dM;
                massratio_ejecta = dM_ejecta_in / (dM_ejecta_in + Mass_j);
                mu_j = Mass_j / (dM + Mass_j);
                e_shock *= pnorm * 0.5*local.Msne * mu_j;

                if((wk <= 0)||(isnan(wk))) continue;

                RsneKPC = RsneKPC_0;
                double n0 = rho_j*density_to_n;
                /* this is tedious, but is a fast approximation (essentially a lookup table) for the -0.429 power above */
                if(n0 < 1.e-3) {RsneKPC *= 19.4;} else {
                    if(n0 < 1.e-2) {RsneKPC *= 1.9 + 23./(1.+333.*n0);} else {
                        if(n0 < 1.e-1) {RsneKPC *= 0.7 + 8.4/(1.+33.3*n0);} else {
                            if(n0 < 1) {RsneKPC *= 0.08 + 3.1/(1.+2.5*n0);} else {
                                if(n0 < 10) {RsneKPC *= 0.1 + 1.14/(1.+0.333*n0);} else {
                                    if(n0 < 100) {RsneKPC *= 0.035 + 0.43/(1.+0.0333*n0);} else {
                                        if(n0 < 1000) {RsneKPC *= 0.017 + 0.154/(1.+0.00333*n0);} else {
                                            if(n0 < 1.e4) {RsneKPC *= 0.006 + 0.057/(1.+0.000333*n0);} else {
                                                RsneKPC *= pow(n0, -0.429); }}}}}}}}


                /* below expression is again just as good a fit to the simulations, and much faster to evaluate */
                double z0 = Metallicity_j[0]/All.SolarAbundances[0];
                if(z0 < 0.01) {RsneKPC *= 2.0;} else {
                    if(z0 < 1) {RsneKPC *= 0.93 + 0.0615 / (0.05 + 0.8*z0);} else {RsneKPC *= 0.8 + 0.4 / (1 + z0);}}
                /* calculates cooling radius given density and metallicity in this annulus into which the ejecta propagate */

                /* if coupling radius > R_cooling, account for thermal energy loss in the post-shock medium:
                 from Thornton et al. thermal energy scales as R^(-6.5) for R>R_cool */
                double r_eff_ij = sqrt(r2) - P[j].Get_Particle_Size();
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2) || defined(SINGLE_STAR_SINK_DYNAMICS)
                if(loop_iteration == 0) /* an unresolved-remnant correction, like the momentum boost below: SNe only, not continuous winds */
#endif
                if(r_eff_ij > RsneKPC) {e_shock *= RsneKPC*RsneKPC*RsneKPC/(r_eff_ij*r_eff_ij*r_eff_ij);}

                /* now we have the proper energy to couple */
                E_coupled += e_shock;

                /* inject actual mass from mass return */
                int couple_anything_but_scalar_mass_and_metals = 1; // key to indicate whether or not we actually need to do the next set of steps beyond pure scalar mass+metal couplings //
                if(P[j].KernelRadius<=0) {if(rho_j>0){rho_j*=(1+dM_ejecta_in/Mass_j);} else {rho_j=dM_ejecta_in*kernel.hinv3;}} else {rho_j+=kernel_zero*dM_ejecta_in*hinv3_j;}
                rho_j *= 1 + dM_ejecta_in/Mass_j; // inject mass at constant particle volume //
                Mass_j += dM_ejecta_in;
                out.M_coupled += dM_ejecta_in;
#if defined(METALS) /* inject metals */
                for(k=0;k<NUM_METAL_SPECIES;k++) {if(k<AGE_TRACER_OFFSET || k>=AGE_TRACER_OFFSET+NUM_AGE_TRACERS) {Metallicity_j[k]=(1-massratio_ejecta)*Metallicity_j[k] + massratio_ejecta*local.yields[k];}} // the age tracers are coupled below
                if(NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION>0 && loop_iteration < 2) {
#if defined(GALSF_ISMDUSTCHEM_MODEL)
                    // treat like any other yield when doing stellar mass exchange 
                    for(k=NUM_METAL_SPECIES;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {Metallicity_j[k]=(1-massratio_ejecta)*Metallicity_j[k] + massratio_ejecta*local.yields[k];}
#endif
                }
#ifdef GALSF_FB_FIRE_AGE_TRACERS
                if(loop_iteration == 3) {for(k=AGE_TRACER_OFFSET;k<AGE_TRACER_OFFSET+NUM_AGE_TRACERS;k++) {Metallicity_j[k] += pnorm*local.yields[k]/Mass_j;}} // add age tracers in taking yields to mean MASS, so we can make it large without actually exchanging large masses
                if(loop_iteration != 3) {for(k=AGE_TRACER_OFFSET;k<AGE_TRACER_OFFSET+NUM_AGE_TRACERS;k++) {Metallicity_j[k]=(1-massratio_ejecta)*Metallicity_j[k] + massratio_ejecta*local.yields[k];}} // treat like any other yield when doing stellar mass exchange
#endif
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
                if(loop_iteration >= 2) {couple_anything_but_scalar_mass_and_metals = 0;} // for r-process, age-tracers, etc., nothing left here to bother coupling //
#endif
#endif

#if defined(GALSF_ISMDUSTCHEM_MODEL)
                if(loop_iteration == 0) {Mass_Where_Dust_Shocked = ISMDustChem_Return_Mass_Where_Dust_Shocked(rho_j, pnorm*Esne51, mj_preshock, Metallicity_j[0]);} /* feedback is sne, so destroy some dust in surrounding gas due to SNe shock */
#endif
                    
                if(couple_anything_but_scalar_mass_and_metals)
                {
                    
#if defined(COSMIC_RAY_FLUID) && defined(GALSF_FB_FIRE_STELLAREVOLUTION) /* inject cosmic rays */
                Vec3<double> crdir = -kernel.dp / kernel.r;
                inject_cosmic_rays(pnorm * CR_energy_to_inject, local.SNe_v_ejecta, loop_iteration, j, crdir.data_ptr(), CellP, -1);
#endif
                /* inject the post-shock energy and momentum (convert to specific units as needed first) */
                e_shock *= 1 / Mass_j;
                InternalEnergy_j = InternalEnergy_j * (mj_preshock / Mass_j) + e_shock; /* ejecta bring no thermal energy of their own: dilute the cell's specific energy by the added mass */
                /* inject momentum */
                double m_ej_input = pnorm * local.Msne;
                /* appropriate factor for the ejecta being energy-conserving inside the cooling radius (or KernelRadius, if thats smaller) */
                double m_cooling = 4.18879*pnorm*rho_j*RsneKPC*RsneKPC*RsneKPC;
                /* apply limiter for energy conservation */
                double mom_boost_fac = 1 + sqrt(DMIN(mj_preshock , m_cooling) / m_ej_input);
#if (GALSF_FB_FIRE_STELLAREVOLUTION > 2) || defined(SINGLE_STAR_SINK_DYNAMICS) 
                if(loop_iteration > 0) {mom_boost_fac=1;} /* no unresolved PdV component for winds+r-process */
#endif
                /* save summation values for outputs */
                dP = local.unit_mom_SNe / Mass_j * pnorm;
                dP_sum += dP;
                dP_boost_sum += dP * mom_boost_fac;

                /* actually do the injection */
                double q0 = All.cf_atime * (pnorm*local.Msne/Mass_j) * mom_boost_fac;
                for(k=0; k<3; k++)
                {
                    double q = q0 * v_bw[k];
                    Vel_j[k] += q;
                }
                    
                } // couple_anything_but_scalar_mass_and_metals

                /* we updated variables that need to get assigned to element 'j' -- let's do it here in a thread-safe manner */
                #pragma omp atomic
                P[j].Mass += Mass_j - Mass_j_0; // finite mass update [delta difference added here, allowing for another element to update in the meantime]. done this way to ensure conservation. if(P[j].Type==0) {CellP[j].Mass = P[j].Mass;}
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
                #pragma omp atomic
                CellP[j].MassTrue += Mass_j - Mass_j_0; // finite mass update
#endif
                if(rho_j_0 > 0) {
                    #pragma omp atomic
                    CellP[j].Density *= rho_j / rho_j_0; // inject mass at constant particle volume [no need to be exactly conservative here] //
                }
                for(k=0;k<3;k++) {
                    #pragma omp atomic
                    P[j].Vel[k] += Vel_j[k] - Vel_j_0[k]; // delta-update
                    #pragma omp atomic
                    CellP[j].VelPred[k] += Vel_j[k] - Vel_j_0[k]; // delta-update
                    #pragma omp atomic
                    P[j].dp[k] += Mass_j*Vel_j[k] - Mass_j_0*Vel_j_0[k]; // discrete momentum change
                }
                force_note_motion_change(j);
                force_note_mass_change(j);
                #pragma omp atomic
                CellP[j].InternalEnergy += InternalEnergy_j - InternalEnergy_j_0; // delta-update
                #pragma omp atomic
                CellP[j].InternalEnergyPred += InternalEnergy_j - InternalEnergy_j_0; // delta-update
                for(k=0;k<NUM_METAL_SPECIES;k++) {
                    #pragma omp atomic
                    P[j].Metallicity[k] += Metallicity_j[k] - Metallicity_j_0[k]; // delta-update
                }
#if defined(GALSF_ISMDUSTCHEM_MODEL)
                double Z_injected[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION]={0};
                for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {Z_injected[k]=Mass_j*Metallicity_j[k] - Mass_j_0*Metallicity_j_0[k];}
                #pragma omp critical(_feedbackyieldinjectionFIRE2_)
                {
                    update_ISMDustChem_after_mechanical_injection(j, Mass_Where_Dust_Shocked, Mass_j_0, Mass_j, Z_injected); /* update dust chemistry quantities */
                }
#endif
            } // for(n = 0; n < numngb; n++)
        } // while(startnode >= 0)
        if(mode == 1) {listindex++; if(listindex < NODELISTLENGTH) {startnode = DATAGET_NAME[target].NodeList[listindex]; if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;}}}    /* open it */
    } // while(startnode >= 0)

    /* Now collect the result at the right place */
    if(mode == 0) {out2particle_addFB(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
} // int addFB_evaluate



#else // new 'default' scheme using different method to control the loop for SNe momentum ensures local isotropy and linear momentum-conservation and a velocity-independent p_terminal



/* here we have the subroutine that is the work center of this module. does the key calculations over neighbors and actually couples the relevant feedback quantities */
/*!   -- this subroutine [in all versions] writes important conservative variables to shared memory [updating the neighbor values]:
 we need to protect these writes for openmp (thread safety) below. the read-in values are themselves modified, so we need to protect -both- the read and write operations in all cases */
int addFB_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int startnode, numngb_inbox, listindex = 0, j, k, n;
    double u,r2,kernel_zero,wk,dM_ejecta_in,dP,E_coupled,dP_sum,dP_boost_sum;
    struct kernel_addFB kernel; struct addFB_evaluate_data_in_ local; struct OUTPUT_STRUCT_NAME out;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));
    
    /* Load the data for the particle injecting feedback */
    if(mode == 0) {particle2in_addFB(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];}
    if(local.Msne<=0) {return 0;} // no SNe for the origin particle! nothing to do here //
    if(local.KernelRadius<=0) {return 0;} // zero-extent kernel, no particles //
    
    // some units (just used below, but handy to define for clarity) //
    double h2 = local.KernelRadius*local.KernelRadius; kernel_main(0.0,1.0,1.0,&kernel_zero,&wk,-1); wk=0; // define the kernel zero-point value, needed to prevent some nasty behavior when no neighbors found
    kernel_hinv(local.KernelRadius, &kernel.hinv, &kernel.hinv3, &kernel.hinv4); // define kernel quantities
    double unitlength_in_kpc= UNIT_LENGTH_IN_KPC * All.cf_atime, density_to_n=All.cf_a3inv*UNIT_DENSITY_IN_NHCGS, unit_egy_SNe = 1.0e51/UNIT_ENERGY_IN_CGS;
    
    // now define quantities that will be used below //
    double v_speedlim_fac=0, psi_cool=1, psi_egycon=1, v_ejecta_eff_init=local.SNe_v_ejecta, v_ejecta_eff=v_ejecta_eff_init, residual_thermal_frac=0; // separate initial [pre-shock] ejecta velocity, which defines energy, and post-shock
    double wk_norm = 1. / (MIN_REAL_NUMBER + fabs(local.Area_weighted_sum[0])); // normalization for scalar weight sum
    double pnorm_sum = 1./(MIN_REAL_NUMBER + fabs(local.Area_weighted_sum[10])); // re-normalization after second pass for normalized "pnorm" (should be close to ~1)
    double thermal_to_kinetic_ratio_universal = 2.54, f_sedov_kin; // define ratio of thermal-to-kinetic energy for sedov-taylor phase
    int retain_thermal_flag = 1; // flag to determine whether additional post-shock thermal energy should be considered to have radiated away already
    int feedback_type_is_SNe = 0; // variable to know if this is a sne or continuous wind or other form of mechanical feedback (discrete injection treated differently from continuous in some ways below)
    if(loop_iteration == 0) {feedback_type_is_SNe = 1;} // assume, for now, that loop 0 represents SNe, for purposes of energy-momentum switch below //
    if(feedback_type_is_SNe == 0) {thermal_to_kinetic_ratio_universal = 1.e-2;} // negligible excess thermal component for continuous sources
    f_sedov_kin=1./(1.+thermal_to_kinetic_ratio_universal); // fraction of total energy in kinetic after reverse shock, to assume for sedov-taylor phase
    double momentum_to_couple_term_units = 0;
    double U_thermal_residual_tocouple = 0;
    double Energy_injected_codeunits = 0.5 * local.Msne * local.SNe_v_ejecta*local.SNe_v_ejecta;
    if((local.Area_weighted_sum[0] > MIN_REAL_NUMBER) && (loop_iteration >= 0))
    {
        double vba_2_eff = pnorm_sum * local.Area_weighted_sum[7]; // phi term for energy: weighted mass-deposited KE for ejecta neighbors
        v_ejecta_eff_init = sqrt(local.SNe_v_ejecta*local.SNe_v_ejecta + vba_2_eff); // account for all terms to get the revised KE term here
        Energy_injected_codeunits = 0.5*local.Msne*v_ejecta_eff_init*v_ejecta_eff_init;
        
        double p_terminal_multiplier_rhoZE = (pnorm_sum * local.Area_weighted_sum[9]) * (Energy_injected_codeunits/unit_egy_SNe);
        double p_terminal = sqrt(f_sedov_kin) * (4.8e5 / (UNIT_MASS_IN_SOLAR*UNIT_VEL_IN_KMS)) * p_terminal_multiplier_rhoZE; // define here
        if(feedback_type_is_SNe==0) {p_terminal = local.Msne*v_ejecta_eff_init;} // use only initial ejecta momentum in this case
        
        double egy_0_norm_for_soln = f_sedov_kin * Energy_injected_codeunits;
        double S1 = pnorm_sum * local.Area_weighted_sum[8]; // normalize appropriately. should have units of velocity
        double S2 = pnorm_sum*pnorm_sum * local.Area_weighted_sum[11]; // normalize appropriately. should have units of 1/mass
        double S1_2 = S1*S1, S2_E = 4.*S2*egy_0_norm_for_soln; // couple useful variables below
        double p0_egycon = 1./(2.*S2) * (-S1 + sqrt(S1_2 + S2_E)); // total momentum to couple in fully energy-conserving solution
        if((S2_E < 0.01*S1_2) && (S1>0.)) {p0_egycon = egy_0_norm_for_soln/S1 * (1.-S2_E/(4.*S1_2));}
        
        double p_coupled = DMIN(p0_egycon , p_terminal); // couple smaller momentum
        double egy_RHS = p_coupled*p_coupled * S2 + p_coupled * S1; // kinetic energy change of surrounding medium
        momentum_to_couple_term_units = p_coupled;
        U_thermal_residual_tocouple = Energy_injected_codeunits - egy_RHS; /* required for energy conservation */
    }
    
#if defined(CR_DYNAMICAL_INJECTION_IN_SNE)
    double CR_energy_to_inject = 0; // account for energy going into CRs, so we don't 'double count' //
    if((v_ejecta_eff_init > 1000./UNIT_VEL_IN_KMS))
    {
        double post_cr_corr=sqrt(1.-All.CosmicRay_SNeFraction); v_ejecta_eff_init*=post_cr_corr; v_ejecta_eff*=post_cr_corr;
        CR_energy_to_inject = (All.CosmicRay_SNeFraction/(1.-All.CosmicRay_SNeFraction)) * 0.5 * local.Msne * v_ejecta_eff_init * v_ejecta_eff_init;
    }
#endif
    
    double Esne51 = Energy_injected_codeunits / unit_egy_SNe;
    double r2max_phys = 2.0/unitlength_in_kpc; // no super-long-range effects allowed! (of course this is arbitrary in code units) //
    if(local.KernelRadius >= r2max_phys) {psi_egycon=DMIN(psi_egycon,1); psi_cool=DMIN(psi_cool,1);}
    r2max_phys *= r2max_phys;
    
    /* Now start the actual FB computation for this particle */
    if(mode == 0) {startnode = All.MaxPart;} else {startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode;}    /* start at root node, open it */
    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
            numngb_inbox = ngb_treefind_pairs_threads(local.Pos, local.KernelRadius, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
            if(numngb_inbox < 0) {return -2;}
            E_coupled = dP_sum = dP_boost_sum = 0;
            for(n = 0; n < numngb_inbox; n++)
            {
                j = ngblist[n]; /* since we use the -threaded- version above of ngb-finding, its super-important this is the lower-case ngblist here! */
                if(P[j].Type != 0) {continue;} // require a gas particle //
#ifdef SINK_WIND_SPAWN
                if(P[j].ID == All.SpawnedWindCellID) {continue;} // dont couple to jet cells
#endif
                double Mass_j, InternalEnergy_j, rho_j, Vel_j[3]; // initialize holders for the local variables that might change below
#pragma omp atomic read
                Mass_j = P[j].Mass; // this can get modified below, so we need to read it thread-safe now
                
                // now consider a block of conditions we will use to evaluate whether its worth opening this loop at all //
                if(Mass_j <= 0) {continue;} // require the particle has mass //
                kernel.dp = local.Pos - P[j].Pos;
                nearest_xyz(kernel.dp); // find the closest image in the given box size  //
                r2 = kernel.dp.norm_sq();
                if(r2<=0) {continue;} // same particle //
                double h2j = P[j].KernelRadius * P[j].KernelRadius;
                if((r2>h2)&&(r2>h2j)) {continue;} // outside kernel (in both 'directions') //
                if(r2 > r2max_phys) {continue;} // outside long-range cutoff //
                kernel.r = sqrt(r2); if(kernel.r <= 0) {continue;}
                
                // calculate kernel quantities //
#pragma omp atomic read
                rho_j = CellP[j].Density;
                u = kernel.r * kernel.hinv;
                double hinv_j = 1./P[j].KernelRadius, hinv3_j = hinv_j*hinv_j*hinv_j;
                double wk_j = 0, dwk_j = 0, u_j = kernel.r * hinv_j, hinv4_j = hinv_j*hinv3_j, V_j = Mass_j / rho_j;
                if(u<1) {kernel_main(u, kernel.hinv3, kernel.hinv4, &kernel.wk, &kernel.dwk, 1);} else {kernel.wk=kernel.dwk=0;}
                if(u_j<1) {kernel_main(u_j, hinv3_j, hinv4_j, &wk_j, &dwk_j, 1);} else {wk_j=dwk_j=0;}
                if(local.V_i<0 || isnan(local.V_i)) {local.V_i=0;}
                if(V_j<0 || isnan(V_j)) {V_j=0;}
                double face_area = fabs(local.V_i*local.V_i*kernel.dwk + V_j*V_j*dwk_j); // effective face area //
                wk = 0.5 * (1 - 1/sqrt(1 + face_area / (M_PI*kernel.r*kernel.r))); // corresponding geometric weight //
                if((wk <= 0)||(isnan(wk))) {continue;} // no point in going further, there's no physical weight here
                
                double wk_vec[AREA_WEIGHTED_SUM_ELEMENTS] = {0};
                wk_vec[0] = wk;
                if(kernel.dp[0]>0) {wk_vec[1]=wk*kernel.dp[0]/kernel.r; wk_vec[2]=0;} else {wk_vec[1]=0; wk_vec[2]=wk*kernel.dp[0]/kernel.r;}
                if(kernel.dp[1]>0) {wk_vec[3]=wk*kernel.dp[1]/kernel.r; wk_vec[4]=0;} else {wk_vec[3]=0; wk_vec[4]=wk*kernel.dp[1]/kernel.r;}
                if(kernel.dp[2]>0) {wk_vec[5]=wk*kernel.dp[2]/kernel.r; wk_vec[6]=0;} else {wk_vec[5]=0; wk_vec[6]=wk*kernel.dp[2]/kernel.r;}
                if(loop_iteration==-2) {
                    for(k=0;k<AREA_WEIGHTED_SUM_ELEMENTS;k++) {out.Area_weighted_sum[k] += wk_vec[k];} // normal summation on the first loop
                    continue;
                }
                // ok worth initializing other variables we will use below
#pragma omp atomic read
                InternalEnergy_j = CellP[j].InternalEnergy; // this can get modified below, so we need to read it thread-safe now
                for(k=0;k<3;k++) {
#pragma omp atomic read
                    Vel_j[k] = P[j].Vel[k]; // this can get modified below, so we need to read it thread-safe now
                }
                double InternalEnergy_j_0,Mass_j_0,rho_j_0,Vel_j_0[3]; InternalEnergy_j_0=InternalEnergy_j; Mass_j_0=Mass_j; rho_j_0=rho_j; for(k=0;k<3;k++) {Vel_j_0[k]=Vel_j[k];} // save initial values to use below
                double Vel_star_j[3]; {double dv_sj[3]; for(k=0;k<3;k++) {dv_sj[k] = local.Vel[k] - Vel_j[k];} NGB_SHEARBOX_BOUNDARY_VELCORR_(local.Pos,P[j].Pos,dv_sj,1); for(k=0;k<3;k++) {Vel_star_j[k] = Vel_j[k] + dv_sj[k];}} // star velocity in j's frame (differs across shearing-box boundaries)
#ifdef METALS
                double Metallicity_j[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION], Metallicity_j_0[NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION];
                for(k=0;k<NUM_METAL_SPECIES;k++) {
#pragma omp atomic read
                    Metallicity_j[k] = P[j].Metallicity[k]; // this can get modified below, so we need to read it thread-safe now
                }
#if defined(GALSF_ISMDUSTCHEM_MODEL)
                double Mass_Where_Dust_Shocked=0.; // mass fraction of gas cleared of dust from SNe
                for(k=NUM_METAL_SPECIES;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {
#pragma omp critical(_feedbackreturnyieldsFIRE3_)
                    Metallicity_j[k] = return_ismdustchem_species_of_interest_for_diffusion_and_yields(j,k,Mass_j_0); // load local scalar dust properties, note for grain size evolution this includes dust grain bin mass and number
                } 
#endif
                for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {Metallicity_j_0[k] = Metallicity_j[k];} // save initial values to  use below
#endif
                // if loop_iteration==-1, this is a pre-calc loop to get the relevant weights for coupling //
                if(loop_iteration < 0)
                {
                    if(loop_iteration==-1) // the Area_weighted_sum quantities are computed on loop=-2; these quantities must be computed on loop=-1 (after Area_weighted_sums are computed)
                    {
                        /* calculate the corrected momentum vectors that we will actually use in the coupling proper */
                        double pnorm=0, pvec[3]={0}, vel_ba_2=0, cos_vel_ba_pcoupled=0;
                        for(k=0;k<3;k++)
                        {
                            double q = 0; int i1=2*k+1, i2=i1+1;
                            double q_i1 = fabs(local.Area_weighted_sum[i1]);
                            double q_i2 = fabs(local.Area_weighted_sum[i2]);
                            if((q_i1>MIN_REAL_NUMBER)&&(q_i2>MIN_REAL_NUMBER))
                            {
                                double rr = q_i2/q_i1;
                                double rr2 = rr * rr;
                                if(wk_vec[i1] != 0)
                                {
                                    q += wk_norm * wk_vec[i1] * sqrt(0.5*(1.0+rr2));
                                } else {
                                    q += wk_norm * wk_vec[i2] * sqrt(0.5*(1.0+1.0/rr2));
                                }
                            } else {
                                q += wk_norm * (wk_vec[i1] + wk_vec[i2]);
                            }
                            pvec[k] = -q;
                            pnorm += pvec[k]*pvec[k];
                        }
                        pnorm = sqrt(pnorm);
                        /* now calculate the additional weights that are needed for energy terms */
                        for(k=0;k<3;k++)
                        {
                            double v_ba = (Vel_j[k] - Vel_star_j[k]) / All.cf_atime; // relative gas-star velocity (working in physical units here) //
                            vel_ba_2 += v_ba*v_ba; // magnitude of velocity vector (for corrected post-shock energies to distribute)
                            cos_vel_ba_pcoupled += v_ba * pvec[k]/pnorm; // direction of ejecta [after correction loop]
                        }
                        double mu_inv = 1./(1. + pnorm*local.Msne/Mass_j);
                        wk_vec[7] = pnorm * vel_ba_2 * mu_inv; // phi_0 term : residual KE term from mass-coupling for {small, second-order} energy correction
                        wk_vec[8] = pnorm * cos_vel_ba_pcoupled * mu_inv; // beta_0 term : cross-term for momentum coupling effect on energy-coupling
                        wk_vec[10] = pnorm; // normalization (so that we can divide by its sum to properly normalize the beta_egy and beta_cool quantities)
                        wk_vec[11] = 0.5 * pnorm * pnorm * mu_inv / Mass_j; // SUM[wb.wb / (2*mb*(1+mu_b))] needed to properly normalize energy coupling
                        
                        /* calculate cooling radius given density and metallicity in this annulus into which the ejecta propagate */
                        double n0=DMAX(0.001,rho_j*density_to_n ), z0=DMAX(0.01,Metallicity_j[0]/All.SolarAbundances[0]);
                        double z0_term=pow(z0,-0.18); if(z0>1.) {z0_term=pow(z0,-0.12);}
                        double p_term_prefac = pow(n0, -0.143) * z0_term;
                        wk_vec[9] = pnorm * p_term_prefac; // mean value of the 'multiplier factor' needed for terminal momentum
                        
                        for(k=7;k<AREA_WEIGHTED_SUM_ELEMENTS;k++) {out.Area_weighted_sum[k] += wk_vec[k];} // pass these, which have not yet been calculated
                    }
                    continue;
                }
                // NOW do the actual feedback calculation //
                wk *= wk_norm; // this way wk matches the value summed above for the weighting //
                if((wk <= 0)||(isnan(wk))) continue;
                
                /* define initial mass and ejecta velocity in this 'cone' */
                double pnorm = 0, pvec[3] = {0};
                for(k=0; k<3; k++)
                {
                    double q = 0; int i1=2*k+1, i2=i1+1;
                    double q_i1 = fabs(local.Area_weighted_sum[i1]);
                    double q_i2 = fabs(local.Area_weighted_sum[i2]);
                    if((q_i1>MIN_REAL_NUMBER)&&(q_i2>MIN_REAL_NUMBER))
                    {
                        double rr = q_i2/q_i1;
                        double rr2 = rr * rr;
                        if(wk_vec[i1] != 0)
                        {
                            q += wk_norm * wk_vec[i1] * sqrt(0.5*(1.0+rr2));
                        } else {
                            q += wk_norm * wk_vec[i2] * sqrt(0.5*(1.0+1.0/rr2));
                        }
                    } else {
                        q += wk_norm * (wk_vec[i1] + wk_vec[i2]);
                    }
                    pvec[k] = -q;
                    pnorm += pvec[k]*pvec[k];
                }
                pnorm = sqrt(pnorm); // this (vector norm) is the new 'weight function' for our purposes
                pnorm *= pnorm_sum; for(k=0;k<3;k++) {pvec[k] *= pnorm_sum;} // normalize following sum [10] to ensure faces sum to unity
                dM_ejecta_in = pnorm * local.Msne;
                double mj_preshock, massratio_ejecta;
                mj_preshock = Mass_j;
                massratio_ejecta = dM_ejecta_in / (dM_ejecta_in + Mass_j);
                
                /* inject actual mass from mass return */
                int couple_anything_but_scalar_mass_and_metals = 1; // key to indicate whether or not we actually need to do the next set of steps beyond pure scalar mass+metal couplings //
                if(P[j].KernelRadius<=0) {if(rho_j>0){rho_j*=(1+dM_ejecta_in/Mass_j);} else {rho_j=dM_ejecta_in*kernel.hinv3;}} else {rho_j+=kernel_zero*dM_ejecta_in*hinv3_j;}
                rho_j *= 1 + dM_ejecta_in/Mass_j; // inject mass at constant particle volume //
                Mass_j += dM_ejecta_in;
                out.M_coupled += dM_ejecta_in;
                
#ifdef METALS   /* inject metals */
                for(k=0;k<NUM_METAL_SPECIES;k++) {if(k<AGE_TRACER_OFFSET || k>=AGE_TRACER_OFFSET+NUM_AGE_TRACERS) {Metallicity_j[k]=(1-massratio_ejecta)*Metallicity_j[k] + massratio_ejecta*local.yields[k];}} // the age tracers are coupled below
                if(NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION>0 && loop_iteration < 2) {
#if defined(GALSF_ISMDUSTCHEM_MODEL) 
                    // treat like any other yield when doing stellar mass exchange 
                    for(k=NUM_METAL_SPECIES;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {Metallicity_j[k]=(1-massratio_ejecta)*Metallicity_j[k] + massratio_ejecta*local.yields[k];}
#endif
                }
#ifdef GALSF_FB_FIRE_AGE_TRACERS
                if(loop_iteration == 3) {for(k=AGE_TRACER_OFFSET;k<AGE_TRACER_OFFSET+NUM_AGE_TRACERS;k++) {Metallicity_j[k] += pnorm*local.yields[k]/Mass_j;}} // add age tracers in taking yields to mean MASS, so we can make it large without actually exchanging large masses
                if(loop_iteration != 3) {for(k=AGE_TRACER_OFFSET;k<AGE_TRACER_OFFSET+NUM_AGE_TRACERS;k++) {Metallicity_j[k]=(1-massratio_ejecta)*Metallicity_j[k] + massratio_ejecta*local.yields[k];}} // treat like any other yield when doing stellar mass exchange
#endif
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
                if(loop_iteration >= 2) {couple_anything_but_scalar_mass_and_metals = 0;} // for r-process, age-tracers, etc., nothing left here to bother coupling //
#endif
#endif

#if defined(GALSF_ISMDUSTCHEM_MODEL)
                if(feedback_type_is_SNe == 1) {Mass_Where_Dust_Shocked = ISMDustChem_Return_Mass_Where_Dust_Shocked(rho_j, pnorm*Esne51, mj_preshock, Metallicity_j[0]);} /* feedback is sne, so destroy some dust in surrounding gas due to SNe shock */
#endif
                
                double KE_initial=0, KE_final=0;
                if(couple_anything_but_scalar_mass_and_metals)
                {
#if defined(COSMIC_RAY_FLUID) && defined(GALSF_FB_FIRE_STELLAREVOLUTION)
                    Vec3<double> crdir = -kernel.dp / kernel.r;
                    inject_cosmic_rays(pnorm * CR_energy_to_inject, local.SNe_v_ejecta, loop_iteration, j, crdir.data_ptr(), CellP, -1);
#endif
                    /* inject momentum: account for ejecta being energy-conserving inside the cooling radius (or KernelRadius, if thats smaller) */
                    double mom_prefactor = All.cf_atime * momentum_to_couple_term_units / Mass_j; // divide by mass to make velocity units used below, include cosmological factor to correctly convert to comoving code units
                    if(mom_prefactor > 0)
                    {
                        for(k=0; k<3; k++)
                        {
                            double d_vel = mom_prefactor * pvec[k] + massratio_ejecta*(Vel_star_j[k] - Vel_j[k]); // local.Vel term from extra momentum of moving star, Vel_j term from going from momentum to velocity boost with added mass
                            KE_initial += Vel_j_0[k]*Vel_j_0[k]; Vel_j[k] += d_vel; KE_final += Vel_j[k]*Vel_j[k]; // calculate initial and final kinetic energies (here v^2, multiply by mass below)
                        }
                        KE_initial *= 0.5*mj_preshock*All.cf_a2inv; KE_final *= 0.5*Mass_j*All.cf_a2inv;
                    }
                    double d_Egy_internal = pnorm * U_thermal_residual_tocouple; // simple scalar coupling
                    if(retain_thermal_flag==0) {d_Egy_internal=0;} // use flag to determined if we should retain this residual thermal energy for this stage
                    d_Egy_internal /= Mass_j; // convert to specific internal energy, finally //
#ifndef MECHANICAL_FB_MOMENTUM_ONLY
                    if(d_Egy_internal > 0) {InternalEnergy_j += d_Egy_internal; E_coupled += d_Egy_internal;}
#endif
                    
                } // couple_anything_but_scalar_mass_and_metals

                /* we updated variables that need to get assigned to element 'j' -- let's do it here in a thread-safe manner */
#pragma omp atomic
                N_Gas_Couplings_ThisTask++; // note that a cell recieved some feedback
#pragma omp atomic
                LocalGasMechFBInfoTemp[j].N_injected++; // flag that -this- cell received feedback
#pragma omp atomic
                LocalGasMechFBInfoTemp[j].m_injected += Mass_j - Mass_j_0; // finite mass update [delta difference added here, allowing for another element to update in the meantime]. done this way to ensure conservation.
#pragma omp atomic
                LocalGasMechFBInfoTemp[j].TE_injected += Mass_j*InternalEnergy_j - Mass_j_0*InternalEnergy_j_0; // delta-update of conserved quantity (total internal energy)
#pragma omp atomic
                LocalGasMechFBInfoTemp[j].KE_injected += KE_final - KE_initial; // delta-update of conserved quantity (total kinetic energy)
                for(k=0;k<NUM_METAL_SPECIES+NUM_ADDITIONAL_PASSIVESCALAR_SPECIES_FOR_YIELDS_AND_DIFFUSION;k++) {
#pragma omp atomic
                    LocalGasMechFBInfoTemp[j].Z_injected[k] += Mass_j*Metallicity_j[k] - Mass_j_0*Metallicity_j_0[k]; // delta-update of conserved quantity (total metal mass)
                }
                for(k=0;k<3;k++) {
#pragma omp atomic
                    LocalGasMechFBInfoTemp[j].p_injected[k] += (Mass_j*Vel_j[k] - Mass_j_0*Vel_j_0[k]) / All.cf_atime; // delta-update of conserved quantity (total momentum), converted to physical units
                }
#if defined(GALSF_ISMDUSTCHEM_MODEL)
#pragma omp atomic
                LocalGasMechFBInfoTemp[j].Mass_Where_Dust_Shocked += Mass_Where_Dust_Shocked; // mass update (gas mass shocked to the point of dust destruction)
#endif
            } // for(n = 0; n < numngb; n++)
        } // while(startnode >= 0)
        if(mode == 1) {listindex++; if(listindex < NODELISTLENGTH) {startnode = DATAGET_NAME[target].NodeList[listindex]; if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;}}}    /* open it */
    } // while(startnode >= 0)
    
    /* Now collect the result at the right place */
    if(mode == 0) {out2particle_addFB(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
} // int addFB_evaluate


#endif // GALSF_USE_SNE_ONELOOP_SCHEME else



/* subroutine to check for total kinetic energy change and thermal energy change after integrating the effects of all SNe over all cells, and coupling this to particles,  */
void verify_and_assign_local_mechfb_integrals(void)
{
    if(N_Gas_Couplings_ThisTask <= 0) {return;} /* no cells had feedback deposited */
    int j,k,ndone=0; for(j=0;j<N_gas;j++)
    {
        if(LocalGasMechFBInfoTemp[j].N_injected <= 0) {continue;} /* all mechanisms deposit non-zero mass, so skip if this is not >0*/
        if(P[j].Type==0 && P[j].Mass>0)
        {
#ifdef ENERGY_BUDGET_DIAGNOSTIC
            double eb_e0 = P[j].Mass * (CellP[j].InternalEnergy + 0.5*P[j].Vel.norm_sq()*All.cf_a2inv);
#endif
#ifdef SNE_BROADCAST_TIMESTEP
            Vec3<double> sn_v0 = P[j].Vel;
#endif
            double m0=P[j].Mass, dm=LocalGasMechFBInfoTemp[j].m_injected; P[j].Mass += dm; /* update mass */ if(P[j].Type==0) {CellP[j].Mass = P[j].Mass;}
            force_note_mass_change(j);
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            m0=CellP[j].MassTrue; CellP[j].MassTrue += dm; /* update conserved mass */
#endif
            double mf=m0+dm; /* save for below */
            for(k=0;k<NUM_METAL_SPECIES;k++) {P[j].Metallicity[k] = (m0/mf)*P[j].Metallicity[k] + (1./mf)*LocalGasMechFBInfoTemp[j].Z_injected[k];} /* update metallicity */
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            update_ISMDustChem_after_mechanical_injection(j, LocalGasMechFBInfoTemp[j].Mass_Where_Dust_Shocked, m0, mf, LocalGasMechFBInfoTemp[j].Z_injected); /* update dust chemistry quantities */
#endif
            CellP[j].Density *= mf/m0; /* update density [semi-drift] */
            double dTE=LocalGasMechFBInfoTemp[j].TE_injected;
            if(dTE > 0)
            {
                double TE_0=m0*CellP[j].InternalEnergy; dTE=DMAX(-TE_0,dTE); /* ensure against non-negative values */
                double dU = (-dm/mf)*CellP[j].InternalEnergy + (1./mf)*dTE; /* using new mass get updated internal energy */
                double dt = get_particle_timestep_in_physical(j), implied_heating_cgs=(dU*UNIT_SPECEGY_IN_CGS*PROTONMASS_CGS)/(dt*UNIT_TIME_IN_CGS), typical_cooling_cgs=1.e-23*(CellP[j].Density*All.cf_a3inv*UNIT_DENSITY_IN_NHCGS);
#ifdef SNE_BROADCAST_TIMESTEP
                const int defer_ok = 0; /* inject instantaneously: a rate spread over the next step is not conserved under KDK, and hydro resets DtInternalEnergy */
#else
                const int defer_ok = 1;
#endif
                if(defer_ok && (implied_heating_cgs < 0.3*typical_cooling_cgs) && (dt > MIN_REAL_NUMBER) && ((dU < 4.*CellP[j].InternalEnergy) || ((dU < 1000.*CellP[j].InternalEnergy) && ((dU+CellP[j].InternalEnergy)*U_TO_TEMP_UNITS*2./3.*1.28 < 5.e5)))) {
                    CellP[j].DtInternalEnergy += dU/dt;
#ifdef ENERGY_BUDGET_DIAGNOSTIC
                    EnergyBudget_MechFB_dE += mf*dU; /* deferred to the kicks; tallied as intended, not as delivered */
#endif
                } else {CellP[j].InternalEnergy += dU; CellP[j].InternalEnergyPred += dU;}
                //CellP[j].InternalEnergy += dU; CellP[j].InternalEnergyPred += dU; /* update internal energy; simpler (old) way to do it - less accurate phase diagrams at high density, however */
            }
            double dKE=LocalGasMechFBInfoTemp[j].KE_injected, dp[3];
            if(dKE != 0 || LocalGasMechFBInfoTemp[j].p_injected[0] != 0 || LocalGasMechFBInfoTemp[j].p_injected[1] != 0 || LocalGasMechFBInfoTemp[j].p_injected[2] != 0 )
            {
                double KE_0=0, p0[3], p2=0, dp2=0, pdp=0; /* define variables for momentum update (the non-trivial update term) */
                for(k=0;k<3;k++) {p0[k]=m0*P[j].Vel[k]/All.cf_atime; dp[k]=LocalGasMechFBInfoTemp[j].p_injected[k]; p2+=p0[k]*p0[k]; dp2+=dp[k]*dp[k]; pdp+=p0[k]*dp[k];} /* define variables */
                KE_0=p2/(2.*m0); dKE=DMAX(-KE_0,dKE); /* limit to retain positive definite kinetic energy */
                double a0=dp2, b0=2.*pdp, c0=p2*dm/m0+2.*mf*dKE, sfac=b0*b0+4.*a0*c0, f0=0; /* assume coupled delta_p = f0*delta_p, and solve for the multiplier f0 that gives the desired total kinetic energy change */
                if(sfac<=0 || !isfinite(sfac)) {if((fabs(a0)<1.e-40) || !isfinite(b0/a0)) {f0=0;} else {f0=-b0/(2.*a0);}} // catches for floating-point error
                    else {if((b0>0) && fabs(4.*a0*c0)<1.e-3*b0*b0) {f0=c0/b0;} // catches for floating-point error
                    else {if(fabs(a0)<1.e-40 || !isfinite(a0)) {f0=0;} else {f0=(-b0+sqrt(b0*b0+4.*a0*c0))/(2.*a0);}}} // catches for floating-point error, if pass all of them, use exact solution for desired KE
                if(f0<0 || !isfinite(f0)) {f0=0;} else {if(f0>1.) {f0=1.;}} /* limit to physical values (should never be an issue but again because of float error it could be) */
                for(k=0;k<3;k++) {
                    double dv = (-dm/mf)*P[j].Vel[k] + f0*(1./mf)*dp[k]*All.cf_atime; /* calculate total momentum change and mass change and therefore final velocity (in code units) */
                    P[j].Vel[k] += dv; CellP[j].VelPred[k] += dv; P[j].dp[k] += f0*dp[k]; /* update velocities */
                }
                force_raise_motion_bound(j);
            }
#ifdef ENERGY_BUDGET_DIAGNOSTIC
            EnergyBudget_MechFB_dE += P[j].Mass * (CellP[j].InternalEnergy + 0.5*P[j].Vel.norm_sq()*All.cf_a2inv) - eb_e0;
#endif
#ifdef SNE_BROADCAST_TIMESTEP /* the next step is chosen from the post-injection signal speed (Durier & Dalla Vecchia 2012) */
            {double vsig_new = 2.*sqrt(CellP[j].soundspeed2_from_u(CellP[j].InternalEnergy)) + (P[j].Vel - sn_v0).norm()/All.cf_atime; if(vsig_new > CellP[j].MaxSignalVel) {CellP[j].MaxSignalVel = vsig_new;}}
#endif
            ndone++; /* note another cell accounted for */
            if(ndone >= N_Gas_Couplings_ThisTask) {break;} /* we have done all cells (note is possible if the same cell is hit many times, N_Gas_Couplings_ThisTask can be much larger than ndone after the full loop. but if its smaller, then we -must- be done with this loop */
        }
    }
    return;
}



/* parent routine which calls all of the mechanical fb loops and verifies coupling, if needed */
void mechanical_fb_calc_toplevel(void)
{
    PRINT_STATUS("Start mechanical feedback computation...");
#ifndef GALSF_USE_SNE_ONELOOP_SCHEME
    /* allocate temporary stucture which will hold the total change, to compare when done to check for non-linear effects if too many cells act at once */
    LocalGasMechFBInfoTemp = (struct temporary_mech_fb_data_tohold *) mymalloc("LocalGasMechFBInfoTemp",N_gas * sizeof(struct temporary_mech_fb_data_tohold)); /* allocate */
    N_Gas_Couplings_ThisTask = 0; /* initialize this to zero [default to assume no coupled feedback] */
    int i; for(i=0;i<N_gas;i++) {if(P[i].Type==0) {memset(&LocalGasMechFBInfoTemp[i], 0, sizeof(struct temporary_mech_fb_data_tohold));}} /* zero it out before loops */
    mechanical_fb_calc(-2); /* compute weights for coupling [first weight-calculation pass] */
#endif
    mechanical_fb_calc(-1); /* compute weights for coupling [second weight-calculation pass] */
    mechanical_fb_calc(0); /* actually do the mechanical feedback coupling */
#ifdef GALSF_FB_FIRE_STELLAREVOLUTION
    mechanical_fb_calc(1); /* additional loop for stellar mass-loss */
#ifdef GALSF_FB_FIRE_RPROCESS
    mechanical_fb_calc(2); /* additional loop for R-process */
#endif
#ifdef GALSF_FB_FIRE_AGE_TRACERS
    mechanical_fb_calc(3); /* additional loop for stellar age tracers */
#endif
#endif
#ifndef GALSF_USE_SNE_ONELOOP_SCHEME
    verify_and_assign_local_mechfb_integrals();
    force_raise_noted_motion_bounds();
    myfree(LocalGasMechFBInfoTemp); /* free the structure */
#endif
}


/* sub-routine which calls each of the relevant loops */
void mechanical_fb_calc(int fb_loop_iteration)
{
    PRINT_STATUS(" ..mechanical feedback loop: iteration %d",fb_loop_iteration);
    #include "../system/code_block_xchange_perform_ops_malloc.h" /* this calls the large block of code which contains the memory allocations for the MPI/OPENMP/Pthreads parallelization block which must appear below */
    loop_iteration = fb_loop_iteration; /* sets the appropriate feedback type for the calls below */
    #include "../system/code_block_xchange_perform_ops.h" /* this calls the large block of code which actually contains all the loops, MPI/OPENMP/Pthreads parallelization */
    #include "../system/code_block_xchange_perform_ops_demalloc.h" /* this de-allocates the memory for the MPI/OPENMP/Pthreads parallelization block which must appear above */
    force_raise_noted_motion_bounds();
    CPU_Step[CPU_SNIIHEATING] += measure_time(); /* collect timings and reset clock for next timing */
}
#include "../system/code_block_xchange_finalize.h" /* de-define the relevant variables and macros to avoid compilation errors and memory leaks */


#ifdef SNE_BROADCAST_TIMESTEP
struct sne_event {double pos[3], v;};
static std::vector<sne_event> SNe_new; /* SNe that went off this step on this rank */
void sne_broadcast_record(Vec3<MyDouble> pos, double v)
{
#ifdef _OPENMP
#pragma omp critical(sne_broadcast_record)
#endif
    {sne_event e = {{pos[0], pos[1], pos[2]}, v}; SNe_new.push_back(e);}
}
/*! collective, after this step's SNe: every gas cell learns when the fastest signal from them can reach it, which caps its next
    step; an inactive cell whose step would outlast that is woken, closing its step now with its pre-SN acceleration. Few SNe go
    off per step, so each cell checks them all. */
void sne_causal_wake(void)
{
    const int nd = (int)(sizeof(sne_event)/sizeof(double));
    int n_loc = (int)SNe_new.size() * nd, n_tot = 0; std::vector<int> counts(NTask), offs(NTask);
    MPI_Allgather(&n_loc, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int t = 0; t < NTask; t++) {offs[t] = n_tot; n_tot += counts[t];}
    if(n_tot == 0) {SNe_new.clear(); return;}
    std::vector<sne_event> ev(n_tot / nd);
    MPI_Allgatherv(SNe_new.data(), n_loc, MPI_DOUBLE, ev.data(), counts.data(), offs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    SNe_new.clear();
    for(int i = 0; i < NumPart; i++)
    {
        if(P[i].Type != 0 || P[i].Mass <= 0) {continue;}
        double t_arr = MAX_REAL_NUMBER, rmin = DMAX(P[i].KernelRadius, MIN_REAL_NUMBER); /* comoving, as are positions; times are physical */
        for(const sne_event &e : ev) {Vec3<double> d = {P[i].Pos[0]-e.pos[0], P[i].Pos[1]-e.pos[1], P[i].Pos[2]-e.pos[2]}; nearest_xyz(d,-1); t_arr = DMIN(t_arr, DMAX(d.norm(), rmin) * All.cf_atime / e.v);}
        if(t_arr < P[i].SNe_ArrivalTime) {P[i].SNe_ArrivalTime = t_arr;}
        if(TimeBinActive[P[i].TimeBin]) {continue;} /* choosing its next step now, under the cap */
        double t_left = (P[i].Ti_begstep + P[i].integertime_step() - All.Ti_Current) * unit_integertime_in_physical(i);
        if(t_left > 0.5 * All.CourantFac * t_arr) {P[i].wakeup = -4; NeedToWakeupParticles_local = 1; wakeup_list_note(i);}
    }
}
#endif

#endif /* GALSF_FB_MECHANICAL */
