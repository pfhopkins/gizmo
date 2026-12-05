#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <string.h>


#include "../declarations/allvars.h"

/* datasets renamed CHEMCOOL -> SGCHEM (2026-10): open the old name when a snapshot predates the rename */
static hid_t open_dataset_or_legacy(hid_t grp, const char *name)
{
    static const char *renamed[][2] = {{"SGChemTracAbund", "ChemcoolTracAbund"}, {"SGChemDustTemp", "ChemcoolDustTemp"}, {"SGChemCoolRates", "ChemcoolCoolRates"}, {"SGChemChemCoolRates", "ChemcoolChemCoolRates"}};
    H5E_auto_t old_func; void *old_client_data; H5Eget_auto(&old_func, &old_client_data); H5Eset_auto(NULL, NULL);
    hid_t d = H5Dopen(grp, name);
    for(size_t k = 0; d < 0 && k < sizeof(renamed) / sizeof(renamed[0]); k++) {if(strcmp(name, renamed[k][0]) == 0) {d = H5Dopen(grp, renamed[k][1]);}}
    H5Eset_auto(old_func, old_client_data);
    return d;
}
#include "../core/proto.h"

/* Particles of each type in the input file whose header was read last. The io_header keeps 32-bit counts because
   the binary formats fix its 256-byte layout, but an HDF5 file can hold more than 2^31 of a type, so the reader
   counts from this 64-bit copy. Only each rank's share has to fit an int, which the MaxPart check enforces. */
static long long npart_in_file[6];
static void npart_in_file_from_binary_header(void) {for(int t = 0; t < 6; t++) {npart_in_file[t] = header.npart[t];}}

/*! This function reads initial conditions that are in the default file format
 * of Gadget, i.e. snapshot files can be used as input files.  However, when a
 * snapshot file is used as input, not all the information in the header is
 * used: THE STARTING TIME NEEDS TO BE SET IN THE PARAMETERFILE.
 * Alternatively, the code can be started with restartflag==2, then snapshots
 * from the code can be used as initial conditions-files without having to
 * change the parameterfile (except for changing the name of the IC file to the snapshot,
 * and ensuring the format tag matches it).  For gas particles, only the internal energy is
 * read, the density and mean molecular weight will be recomputed by the code.
 * When InitGasTemp>0 is given, the gas temperature will be initialzed to this
 * value assuming a mean colecular weight either corresponding to complete
 * neutrality, or full ionization.
 */

/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * in part (adding/removing read items and changing variable units as necessary,
 * changing some parser options, adding run-time flexibility, allowing different
 * input types and structures and compression, updating for modern libraries,
 * and many other under-the-hood changes)
 * by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

void read_ic(char *fname)
{
    long i; int num_files, rest_files, ngroups, gr, filenr, primaryTask, lastTask, groupTaskIterator;
    double u_init, molecular_weight; char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];

    CPU_Step[CPU_MISC] += measure_time();

    NumPart = 0;
    N_gas = 0;
    All.TotNumPart = 0;

    num_files = find_files(fname);

    rest_files = num_files;

    while(rest_files > NTask)
    {
        snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.%d", fname, ThisTask + (rest_files - NTask));
        if(All.ICFormat == 3) {snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.%d.hdf5", fname, ThisTask + (rest_files - NTask));}

        ngroups = NTask / All.NumFilesWrittenInParallel;
        if((NTask % All.NumFilesWrittenInParallel)) {ngroups++;}
        groupTaskIterator = (ThisTask / ngroups) * ngroups;

        for(gr = 0; gr < ngroups; gr++)
        {
            if(ThisTask == (groupTaskIterator + gr)) {read_file(buf, ThisTask, ThisTask);}	/* ok, it's this processor's turn */
            MPI_Barrier(MPI_COMM_WORLD);
        }
        rest_files -= NTask;
    }


    if(rest_files > 0)
    {
        distribute_file(rest_files, 0, 0, NTask - 1, &filenr, &primaryTask, &lastTask);

        if(num_files > 1)
        {
            snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.%d", fname, filenr);
            if(All.ICFormat == 3)
                snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.%d.hdf5", fname, filenr);
        }
        else
        {
            snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s", fname);
            if(All.ICFormat == 3)
                snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.hdf5", fname);
        }

        ngroups = rest_files / All.NumFilesWrittenInParallel;
        if((rest_files % All.NumFilesWrittenInParallel))
            ngroups++;

        for(gr = 0; gr < ngroups; gr++)
        {
            if((filenr / All.NumFilesWrittenInParallel) == gr) {read_file(buf, primaryTask, lastTask);}	/* ok, it's this processor's turn */
            MPI_Barrier(MPI_COMM_WORLD);
        }
    }


    myfree(CommBuffer);


    if(header.flag_ic_info != FLAG_SECOND_ORDER_ICS)
    {
        /* this makes sure that masses are initialized in the case that the mass-block is empty for this particle type */
        for(i = 0; i < NumPart; i++) {if(All.MassTable[P[i].Type] != 0) {P[i].Mass = All.MassTable[P[i].Type];}}
    }

#ifdef INPUT_READ_STELLA_STARS
    {int a = 0; MPI_Allreduce(&IC_StellaStarBlocksAbsent, &a, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD); IC_StellaStarBlocksAbsent = a;} /* set on the reading tasks only */
#endif
#ifdef METALS
    {int cols[6]; MPI_Allreduce(IC_Metallicity_Columns, cols, 6, MPI_INT, MPI_MAX, MPI_COMM_WORLD); for(i=0;i<6;i++) {IC_Metallicity_Columns[i]=cols[i];}} /* set on the reading tasks only */
#endif

    /* zero this out, since various operations in the code will want to change particle
     masses and keeping MassTable fixed won't allow that to happen */
    for(i=0;i<6;i++) All.MassTable[i]=0;


#if defined(SINK_PARTICLES)
#if defined(SINK_SWALLOWGAS) || defined(SINK_WIND_KICK) || defined(SINK_GRAVACCRETION) || defined(SINK_GRAVCAPTURE_GAS) || defined(SINK_SEED_FROM_LOCALGAS)
    if(RestartFlag == 0) {All.MassTable[5] = 0;}
#endif
#endif

#ifdef GALSF
    if(RestartFlag == 0)
    {
        if(All.MassTable[4] == 0 && All.MassTable[0] > 0)
        {
            All.MassTable[0] = 0;
            All.MassTable[4] = 0;
        }
    }
#endif

#if defined(GALSF_FB_MECHANICAL) || defined(GALSF_FB_THERMAL)
    if(RestartFlag == 0)
    {
        All.MassTable[2] = 0;
        All.MassTable[3] = 0;
        All.MassTable[4] = 0;
    }
#endif

    u_init = All.InitGasTemp / ((GAMMA_DEFAULT-1) * U_TO_TEMP_UNITS);

    molecular_weight = 4 / (8 - 5 * (1 - HYDROGEN_MASSFRAC)); /* assume full ionization */
    if(All.InitGasTemp < 1.0e4) {molecular_weight = 4 / (1 + 3 * HYDROGEN_MASSFRAC);} /* assume neutral gas */
#if defined(COOL_LOW_TEMPERATURES) || defined(COOL_GRACKLE)
    if(All.InitGasTemp < 1.0e3 && All.ComovingIntegrationOn==0) {molecular_weight =  1. / ( HYDROGEN_MASSFRAC*0.5 + (1-HYDROGEN_MASSFRAC)/4. + 1./(16.+12.));} /* assume fully molecular [self-consistency requires cooling can handle this, and that this is intended to represent dense gas, not e.g. neutral early-universe gas] */
#endif

    u_init /= molecular_weight;

    All.InitGasU = u_init;

    if(RestartFlag == 0)
    {
        if(All.InitGasTemp > 0)
        {
            for(i = 0; i < N_gas; i++)
            {
                if(ThisTask == 0 && i == 0) // && CellP[i].InternalEnergy == 0)
                    {printf("Initializing u from InitGasTemp : InitGasTemp=%g InitGasU=%g MinEgySpec=%g CellP[0].InternalEnergy=%g\n",
                           All.InitGasTemp,All.InitGasU,All.MinEgySpec,CellP[i].InternalEnergy);}

                CellP[i].InternalEnergy = All.InitGasU;
            }
        }
    }

    for(i = 0; i < N_gas; i++) {CellP[i].InternalEnergyPred = CellP[i].InternalEnergy = DMAX(All.MinEgySpec, CellP[i].InternalEnergy);}
    MPI_Barrier(MPI_COMM_WORLD);
    if(ThisTask == 0) {printf("Reading done. Total number of particles :  %d%09d\n\n", (int) (All.TotNumPart / 1000000000), (int) (All.TotNumPart % 1000000000)); fflush(stdout);}

    CPU_Step[CPU_SNAPSHOT] += measure_time();
}


/* HDF5 converts on read: POS/VEL/MASS go through a double buffer, so double ICs keep full precision and float ICs read bit-identically */
static int read_ic_block_in_double(enum iofields blocknr) {return (All.ICFormat == 3) && (blocknr == IO_POS || blocknr == IO_VEL || blocknr == IO_MASS);}

/*! This function reads out the buffer that was filled with particle data.
 */
void empty_read_buffer(enum iofields blocknr, int offset, int pc, int type)
{
    long n, k; MyInputFloat *fp; MyInputPosFloat *fp_pos; MyIDType *ip; int *ip_int; float *fp_single;
    fp = (MyInputFloat *) CommBuffer;
    fp_pos = (MyInputPosFloat *) CommBuffer;
    if(read_ic_block_in_double(blocknr))
    {
        double *fp_dbl = (double *) CommBuffer;
        if(blocknr == IO_POS) {for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {P[offset + n].Pos[k] = *fp_dbl++;}} for(n = 0; n < pc; n++) {P[offset + n].Type = type;}}
        if(blocknr == IO_VEL) {for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {P[offset + n].Vel[k] = *fp_dbl++;}}}
        if(blocknr == IO_MASS) {for(n = 0; n < pc; n++) {P[offset + n].Mass = *fp_dbl++;}}
        return;
    }
    fp_single = (float *) CommBuffer;
    ip = (MyIDType *) CommBuffer;
    ip_int = (int *) CommBuffer;

    switch(blocknr)
    {
        case IO_POS:		/* positions */
            for(n = 0; n < pc; n++)
                for(k = 0; k < 3; k++)
                {
                    P[offset + n].Pos[k] = *fp_pos++;
                    // P[offset + n].Pos[k] += 0.5*All.BoxSize; /* manually turn on for some ICs */
                }

            for(n = 0; n < pc; n++) {P[offset + n].Type = type;}	/* initialize type here as well */
            break;

        case IO_VEL:		/* velocities */
            for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {P[offset + n].Vel[k] = *fp++;}}
            break;

        case IO_ID:		/* particle ID */
            for(n = 0; n < pc; n++) {P[offset + n].ID = (MyIDType) (*ip++);}
            break;

        case IO_CHILD_ID:		// particle child ID //
            if(RestartFlag == 2 || RestartFlag == 3 || RestartFlag == 4) {for(n = 0; n < pc; n++) {P[offset + n].ID_child_number = *ip++;}} /* RestartFlag 3: group catalogues key on (ID, child); 4: the converted snapshot keeps the keys (STL-451) */
            break;

        case IO_GENERATION_ID:		// particle generation ID //
            if(RestartFlag == 2 || RestartFlag == 3 || RestartFlag == 4) {for(n = 0; n < pc; n++) {P[offset + n].ID_generation = *ip++;}}
            break;

        case IO_KETJU_CHAINID:		// chain of a star: read for a snapshot run of the finders only (a run sets its chains itself) //
#ifdef KETJU_REGULARIZATION
            if(RestartFlag == 3) {for(n = 0; n < pc; n++) {P[offset + n].KetjuChainID = *ip++;}}
#endif
            break;

        case IO_MASS:		/* particle mass */
            for(n = 0; n < pc; n++) {P[offset + n].Mass = *fp++;}
            break;

        case IO_U:			/* temperature */
            for(n = 0; n < pc; n++) {CellP[offset + n].InternalEnergy = *fp++;}
            break;

        case IO_RHO:		/* density */
            for(n = 0; n < pc; n++) {CellP[offset + n].Density = *fp++;}
            break;

        case IO_NE:		/* electron abundance */
#if defined(COOLING) || defined(RT_CHEM_PHOTOION)
#ifndef CHIMES
            for(n = 0; n < pc; n++) {CellP[offset + n].Ne = *fp++;}
#endif
#endif
            break;


        case IO_KERNELRADIUS:		/* gas kernel length */
            for(n = 0; n < pc; n++) {P[offset + n].KernelRadius = *fp++;}
            break;

        case IO_DELAYTIME:
#ifdef GALSF_SUBGRID_WINDS
            for(n = 0; n < pc; n++) {CellP[offset + n].DelayTime = *fp++;}
#endif
            break;

        case IO_AGE:		/* "StellarFormationTime": formation time, except for protostellar-evolution sinks (see io.cc) */
#ifdef GALSF
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
            if(type == 5) {for(n = 0; n < pc; n++) {P[offset + n].ProtoStellarStageStartTime = *fp++;} break;}
#endif
            for(n = 0; n < pc; n++) {P[offset + n].FormationTime = *fp++;}
#endif
            break;

        case IO_GRAINSIZE:
#ifdef GRAIN_FLUID
            for(n = 0; n < pc; n++) {P[offset + n].Grain_Size = *fp++;}
#endif
            break;

        case IO_GRAINTYPE:
#if defined(PIC_MHD)
            for(n = 0; n < pc; n++) {P[offset + n].MHD_PIC_SubType = *ip_int++;}
#endif
            break;

        case IO_Z:			/* Gas and star metallicity */
#ifdef METALS
            for(n = 0; n < pc; n++) {
                int nmax=NUM_METAL_SPECIES;
                if((RestartFlag==2 || RestartFlag==0) && All.ICFormat==3 && header.flag_metals<NUM_METAL_SPECIES && header.flag_metals>0) {nmax=header.flag_metals;} // special clause to catch cases where read-in snapshot did not use all the metals fields we want to read now
                for(k=0;k<nmax;k++) {P[offset + n].Metallicity[k] = *fp++;} // normal read-in
                if(nmax<NUM_METAL_SPECIES) {for(k=nmax;k<NUM_METAL_SPECIES;k++) {P[offset + n].Metallicity[k]=0;}} // any extra fields zero'd
            }
#endif
            break;

       case IO_DUSTCHEMZMET:
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            for(n = 0; n < pc; n++) {
                for(k = 0; k < NUM_ISMDUSTCHEM_ELEMENTS; k++) {CellP[offset + n].ISMDustChem_Dust_Metal[k] = *fp++;} // Get dust fractions
                for(k = 0; k < NUM_ISMDUSTCHEM_SOURCES; k++) {CellP[offset + n].ISMDustChem_Dust_Source[k] = (*fp++) * CellP[offset + n].ISMDustChem_Dust_Metal[0];} // Then get the sources of dust, converting from dust mass fraction to total gas mass fraction
            }
#endif
            break;

        case IO_DUSTCHEMSPECIESMET:
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            for(n = 0; n < pc; n++) {for(k = 0; k < NUM_ISMDUSTCHEM_SPECIES; k++) {CellP[offset + n].ISMDustChem_Dust_Species[k] = *fp++;}} // Get dust species fractions
#endif
            break;

        case IO_ISMDUSTCHEMMOL:    /* gas dust species following Species routines */
#if defined(GALSF_ISMDUSTCHEM_MODEL) && !defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
            for(n = 0; n < pc; n++) {CellP[offset + n].ISMDustChem_MassFractionInDenseMolecular = *fp++; CellP[offset + n].ISMDustChem_C_in_CO = *fp++;}
#endif
            break;

        case IO_DUSTCHEMGRAINBINNUMBERS:
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
            // Need to check whether the number of grain size bins is the same as the snapshot. If not zero extra bins for now and recalcuate them later in the code
            for(n = 0; n < pc; n++) {
                int nmax=NUM_ISMDUSTCHEM_SIZE_BINS;
                for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
                    int kf;
                    for(kf=0;kf<nmax;kf++) { // normal read-in
                        // Grain bin number are stored in special units
                        CellP[offset + n].ISMDustChem_Dust_NumberInBin[k][kf] = (*fp++) * UNIT_GRAIN_NUMBER;
                        if (CellP[offset + n].ISMDustChem_Dust_NumberInBin[k][kf] < 0) {CellP[offset + n].ISMDustChem_Dust_NumberInBin[k][kf] = 0;}
                    } 
                    if(nmax<NUM_ISMDUSTCHEM_SIZE_BINS) {for(kf=nmax;kf<NUM_ISMDUSTCHEM_SIZE_BINS;kf++) {CellP[offset + n].ISMDustChem_Dust_NumberInBin[k][kf]=0;}} // any extra fields zero'd
                }
            }
#endif
            break;

        case IO_DUSTCHEMGRAINBINMASS:
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
            for(n = 0; n < pc; n++) {
                // Check whether the desired number of grain size bins is the same as the snapshot. 
                // If not zero extra bins for now and recalcuate them later in the code.
                int nmax=NUM_ISMDUSTCHEM_SIZE_BINS;
                // The code outputs the bin mass but does not track it directly, instead tracking the bin slope
                // which depends on the bin number, mass, and bin edges. Bin mass is temporarily stored in 
                // the slope field and then the slope is recalculated in Initialize_ISMDustChemEvo_Particle_Variables(, P, CellP)
                for(k=0;k<NUM_ISMDUSTCHEM_SPECIES;k++) {
                    int kf;
                    for(kf=0;kf<nmax;kf++) { // normal read-in
                        CellP[offset + n].ISMDustChem_Dust_SlopeInBin[k][kf] = (*fp++) * UNIT_MASS_IN_CGS;
                        if (CellP[offset + n].ISMDustChem_Dust_SlopeInBin[k][kf] < 0) {CellP[offset + n].ISMDustChem_Dust_SlopeInBin[k][kf] = 0;}
                    } 
                    if(nmax<NUM_ISMDUSTCHEM_SIZE_BINS) {for(kf=nmax;kf<NUM_ISMDUSTCHEM_SIZE_BINS;kf++) {CellP[offset + n].ISMDustChem_Dust_SlopeInBin[k][kf]=0;}} // any extra fields zero'd
                }
            }
#endif
            break;

        case IO_BFLD:		/* Magnetic field */
#ifdef MAGNETIC
            for(n = 0; n < pc; n++)
            {
                for(k = 0; k < 3; k++) {CellP[offset + n].BPred[k] = *fp++;}
                CellP[offset + n].divB = 0;
#ifdef DIVBCLEANING_DEDNER
                CellP[offset + n].Phi = 0;
                CellP[offset + n].PhiPred = 0;
#endif
            }
#endif
            break;

        case IO_SINKMASS:
#ifdef SINK_PARTICLES
            for(n = 0; n < pc; n++) {P[offset + n].Sink_Mass = *fp++;}
#endif
            break;

        case IO_SINKDUSTMASSACC:
#if defined(SINK_PARTICLES) && defined(GRAIN_FLUID)
            for(n = 0; n < pc; n++) {P[offset + n].Sink_Dust_Mass = *fp++;}
#endif
            break;

        case IO_SINK_DIST:
            break;

        case IO_SINK_ANGMOM:
#ifdef SINK_FOLLOW_ACCRETED_ANGMOM
            for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {P[offset + n].Sink_Specific_AngMom[k] = *fp++;}}
#endif
            break;

        case IO_SINKMASSALPHA:
#ifdef SINK_ALPHADISK_ACCRETION
            for(n = 0; n < pc; n++) {P[offset + n].Sink_Mass_Reservoir = *fp++;}
#endif
            break;

        case IO_SINKMDOT:
#ifdef SINK_PARTICLES
            for(n = 0; n < pc; n++) {P[offset + n].Sink_Mdot = *fp++;}
#endif
            break;

        case IO_R_PROTOSTAR:
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
            for(n = 0; n < pc; n++) {P[offset + n].ProtoStellarRadius_inSolar = *fp++;}
#endif
            break;

        case IO_MASS_D_PROTOSTAR:
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
            for(n = 0; n < pc; n++) {P[offset + n].Mass_D = *fp++;}
#endif
            break;

        case IO_ZAMS_MASS:
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
            for(n = 0; n < pc; n++) {P[offset + n].ZAMS_Mass = *fp++;}
#endif
            break;

        case IO_STAGE_PROTOSTAR:
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
            for(n = 0; n < pc; n++) {P[offset + n].ProtoStellarStage = *ip_int++;}
#endif
            break;
            
        case IO_AGE_PROTOSTAR: /* "ProtoStellarAge": the sink's formation time */
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
            for(n = 0; n < pc; n++) {P[offset + n].FormationTime = *fp++;}
#endif
            break;

        case IO_LUM_SINGLESTAR:
#ifdef SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION
            for(n = 0; n < pc; n++) {P[offset + n].StarLuminosity_Solar = *fp++;}

#endif
            break;

        case IO_SINKPROGS:
#ifdef SINK_COUNTPROGS
            for(n = 0; n < pc; n++) {P[offset + n].Sink_CountProgs = *ip_int++;}
#endif
            break;

        case IO_EOSTEMP:
            for(n = 0; n < pc; n++) {CellP[offset + n].Temperature = *fp++;}
            break;

        case IO_EOSABAR:
#ifdef EOS_CARRIES_ABAR
            for(n = 0; n < pc; n++) {CellP[offset + n].Abar = *fp++;}
#endif
            break;

        case IO_EOSCOMP:
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
            for(n = 0; n < pc; n++) {CellP[offset + n].CompositionType = *ip_int++;}
#endif
            break;

        case IO_EOSPHASE:
            break;

        case IO_EOSYE:
#ifdef EOS_CARRIES_YE
            for(n = 0; n < pc; n++) {CellP[offset + n].Ye = *fp++;}
#endif
            break;

        case IO_PARTVEL:
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && ((HYDRO_FIX_MESH_MOTION==1)||(HYDRO_FIX_MESH_MOTION==2)||(HYDRO_FIX_MESH_MOTION==3))
            for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {CellP[offset + n].ParticleVel[k] = *fp++;}}
#endif
            break;


        case IO_RADGAMMA:
#ifdef RADTRANSFER
            for(n = 0; n < pc; n++) {for(k = 0; k < N_RT_FREQ_BINS; k++) {CellP[offset + n].Rad_E_gamma[k] = *fp++;}}
#endif
            break;

        case IO_RAD_OPACITY:
#if defined(RADTRANSFER) && defined(OUTPUT_RT_RAD_OPACITY)
            for(n = 0; n < pc; n++) {for(k = 0; k < N_RT_FREQ_BINS; k++) {CellP[offset + n].Rad_Kappa[k] = *fp++;}}
#endif
            break;

        case IO_RAD_TEMP:
#if defined(RADTRANSFER) && defined(RT_INFRARED)
            for(n = 0; n < pc; n++) {CellP[offset + n].Radiation_Temperature = *fp++;}
#endif
            break;

        case IO_DUST_TEMP:
#if (defined(RADTRANSFER) && defined(RT_INFRARED)) || (defined(OUTPUT_DUST_TEMPERATURE) && (GALSF_FB_FIRE_STELLAREVOLUTION > 2))
            for(n = 0; n < pc; n++) {CellP[offset + n].Dust_Temperature = *fp++;}
#endif
            break;

#ifdef FREEZE_HYDRO_FULL
        case IO_FROZEN_RADMOM_FORCE:
        case IO_FROZEN_RADMOM_INJECTION:
            for(n = 0; n < pc; n++) {
                Vec3<double> &mom = (blocknr == IO_FROZEN_RADMOM_FORCE) ? CellP[offset + n].FrozenRadMom_Force : CellP[offset + n].FrozenRadMom_Injection;
                for(k=0;k<3;k++) {mom[k] = *fp++;}
            }
            break;
#endif

        case IO_RAD_FLUX:
#if defined(RADTRANSFER) && defined(OUTPUT_RT_RAD_FLUX) && defined(RT_EVOLVE_FLUX)
            for(n = 0; n < pc; n++) {
                for(k=0;k<3;k++) {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {CellP[offset + n].Rad_Flux_Pred[kf][k] = fp[N_RT_FREQ_BINS*k + kf];}} // will be corrected back into proper 'conserved variable' code units in rt_set_simple_inits subroutine later
                fp += 3*N_RT_FREQ_BINS;
            }
#endif
            break;
            
        case IO_EDDINGTON_TENSOR:
#if defined(RADTRANSFER) && defined(OUTPUT_EDDINGTON_TENSOR)
            for(n = 0; n < pc; n++) {
                for(k=0;k<6;k++) {int kf; for(kf=0;kf<N_RT_FREQ_BINS;kf++) {CellP[offset + n].ET[kf].data[k] = fp[N_RT_FREQ_BINS*k + kf];}}
                fp += 6*N_RT_FREQ_BINS;
            }
#endif
            break;

            
            
            /* adaptive softening parameters */
        case IO_AGS_HKERN:
#if defined(AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE)
            for(n = 0; n < pc; n++) {P[offset + n].AGS_KernelRadius = *fp++;}
#endif
            break;

        case IO_AGS_ZETA:
#if defined (AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE) && defined(AGS_OUTPUTZETA)
            for(n = 0; n < pc; n++) {P[offset + n].AGS_zeta = *fp++;}
#endif
            break;

        case IO_CHIMES_ABUNDANCES:
#if defined(CHIMES) && !defined(CHIMES_INITIALISE_IN_EQM)
            for (n = 0; n < pc; n++)
            {
    	        allocate_gas_abundances_memory(&(ChimesGasVars[offset + n]), &ChimesGlobalVars);
	            for (k = 0; k < ChimesGlobalVars.totalNumberOfSpecies; k++) {ChimesGasVars[offset + n].abundances[k] = (ChimesFloat) (*fp++);}
#ifdef CHIMES_TURB_DIFF_IONS
                chimes_update_turbulent_abundances(n, 1, P, CellP);
#endif
            }
#endif
            break;

        case IO_COSMICRAY_ENERGY:
#ifdef COSMIC_RAY_FLUID
#ifdef CRFLUID_ALT_SPECTRUM_SPECIALSNAPRESTART
            for(n = 0; n < pc; n++) {CellP[offset + n].CosmicRayEnergy[0] = *fp++;}
#else
            for(n = 0; n < pc; n++) {for(k=0; k<N_CR_PARTICLE_BINS; k++) {CellP[offset + n].CosmicRayEnergy[k] = *fp++;}}
#endif
#endif
            break;

        case IO_COSMICRAY_SLOPES:
#if defined(COSMIC_RAY_FLUID) && defined(CRFLUID_EVOLVE_SPECTRUM)
#if !defined(CRFLUID_ALT_SPECTRUM_SPECIALSNAPRESTART) /* normal behavior - read the same list in that we would use */
            for(n = 0; n < pc; n++) {for(k=0; k<N_CR_PARTICLE_BINS; k++) {CellP[offset + n].CosmicRay_Number_in_Bin[k] = *fp++;}} // NOTE this still contains the SLOPE information; in init.c we convert back to number, our evolved variable!
#endif
#endif
            break;

        case IO_COSMICRAY_ALFVEN:
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            for(n = 0; n < pc; n++) {
                int k2; for(k=0;k<2;k++) {for(k2=0;k2<N_CR_PARTICLE_BINS;k2++) {
                        CellP[offset + n].CosmicRayAlfvenEnergy[k2][k] = fp[N_CR_PARTICLE_BINS*k + k2];}}
                fp += 2*N_CR_PARTICLE_BINS;
            }
#endif
            break;

        case IO_OSTAR:
#ifdef GALSF_SFR_IMF_SAMPLING
             for(n = 0; n < pc; n++) {P[offset + n].IMF_NumMassiveStars = *fp++;}
#endif
            break;

        case IO_DTOSTAR:
#ifdef GALSF_SFR_IMF_SAMPLING_DISTRIBUTE_SF
            for(n = 0; n < pc; n++) {P[offset + n].TimeDistribOfStarFormation = *fp++;}
#endif
            break;

        case IO_STAR_EFFECTIVE_SIZE:
#ifdef GALSF_MERGER_STARCLUSTER_PARTICLES
            for(n = 0; n < pc; n++) {P[offset + n].StarParticleEffectiveSize = *fp++;}
#endif
            break;

        case IO_UNSPMASS:
#if defined(SINK_WIND_SPAWN)
             for(n = 0; n < pc; n++) {P[offset + n].unspawned_wind_mass = *fp++;}
#endif
            break;

        case IO_UNSPJETMASS:
#if defined(SINK_WIND_SPAWN) && defined(SINGLE_STAR_FB_JETS)
             for(n = 0; n < pc; n++) {P[offset + n].unspawned_jet_mass = *fp++;}
#endif
            break;
            
        case IO_TURB_DYNAMIC_COEFF:
#ifdef TURB_DIFF_DYNAMIC
            for (n = 0; n < pc; n++) {CellP[offset + n].TD_DynDiffCoeff = *fp++;}
#endif
            break;

        case IO_SINKRAD:
#ifdef SINK_GRAVCAPTURE_FIXEDSINKRADIUS
            for(n = 0; n < pc; n++) {P[offset + n].SinkRadius = *fp++;}
#endif
            break;

        case IO_SINK_FORM_MASS:
#ifdef SINK_PARTICLES
            for(n = 0; n < pc; n++) {P[offset + n].Sink_Formation_Mass = *fp++;}
#endif
            break;	    
            
        case IO_MOLECULARFRACTION:
#if defined(COOL_MOLECFRAC_NONEQM) & !defined(IO_MOLECFRAC_NOT_IN_ICFILE)
            for (n = 0; n < pc; n++) {CellP[offset + n].MolecularMassFraction_perNeutralH = *fp++;}
#endif
            break;

        case IO_SGCHEM_TRACABUND:
#ifdef SGCHEM
            for(n = 0; n < pc; n++) {for(k = 0; k < TRAC_NUM; k++) {CellP[offset + n].TracAbund[k] = *fp++;}}
#endif
            break;

        case IO_SGCHEM_DUSTTEMP:
#ifdef SGCHEM
            for(n = 0; n < pc; n++) {CellP[offset + n].DustTemp = *fp++;}
#endif
            break;

        case IO_TREE_RAD_PROJECTION:
#if defined(RT_TREECOL_GAS_TARGETS_ONLY) && defined(GALSF_RESOLVEDISM_G0_VARIABLE) /* gas column per pixel */
            for(n = 0; n < pc; n++) {for(k = 0; k < NPIX; k++) {CellP[offset + n].ColumnDensityBins[TREECOL_GAS][k] = *fp++;}}
#endif
            break;

        case IO_SAMPLE_IMF_MSTAR:
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
            for(n = 0; n < pc; n++) {for(k = 0; k < N_STELLAR_MASS; k++) {P[offset + n].MstarSampleIMF[k] = *fp++;}}
#endif
            break;

        case IO_STOCHASTIC_IMF_MSTAR:
#ifdef GALSF_RESOLVEDISM_STOCHASTIC_IMF
            for(n = 0; n < pc; n++) {P[offset + n].Mstar = *fp++;}
#endif
            break;

        case IO_FORMATION_DENSITY:
#if defined(GALSF_RESOLVEDISM_SAMPLE_IMF) || defined(GALSF_RESOLVEDISM_STOCHASTIC_IMF)
            for(n = 0; n < pc; n++) {P[offset + n].FormationDensity = *fp++;}
#endif
            break;

        case IO_SAMPLED_IMF:
#ifdef GALSF_RESOLVEDISM_SAMPLE_IMF
            for(n = 0; n < pc; n++) {P[offset + n].sampled = *ip_int++;}
#endif
            break;

        case IO_STAR_MODEL:
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
            for(n = 0; n < pc; n++) {P[offset + n].StarModel = (signed char) *ip_int++;}
#endif
            break;

        case IO_BIRTH_METALLICITY:
#ifdef GALSF_RESOLVEDISM_STELLAR_TABLES
            for(n = 0; n < pc; n++) {P[offset + n].BirthMetallicity = *fp++;}
#endif
            break;

        case IO_POPIII_STAR:
#ifdef GALSF_RESOLVEDISM_POPIII_STARS
            for(n = 0; n < pc; n++) {P[offset + n].PopIIIStar = (signed char) *fp++;}
#endif
            break;

        case IO_ELEMENT_ABUNDANCE:
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
            /* Read 27-element IC abundances into Metallicity[MET_OF(k)]
             * for k in 0..26.  Met[0] (total Z) computed from Σ metals. */
            for(n = 0; n < pc; n++) {
                double Z_sum = 0;
                for(k = 0; k < NUM_RESOLVEDISM_ELEMENTS; k++) {
                    double val = *fp++;
                    P[offset + n].Metallicity[MET_OF(k)] = val;
                    if(k >= ELEM_C) Z_sum += val;
                }
                P[offset + n].Metallicity[0] = Z_sum;
                P[offset + n].Metallicity[MET_OF(ELEM_H)] = 1.0 - Z_sum - P[offset + n].Metallicity[MET_OF(ELEM_He)]; /* close sum = 1: single-precision snapshots leave ~1e-8 */
            }
#endif
            break;

        case IO_RESOLVEDISM_DUST:
#ifdef GALSF_RESOLVEDISM_DUST
            for(n = 0; n < pc; n++) {for(k = 0; k < NUM_RESOLVEDISM_DUST; k++) {CellP[offset + n].Dust[k] = *fp++;}}
#endif
            break;

        case IO_RESOLVEDISM_G0:
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
            for(n = 0; n < pc; n++) {CellP[offset + n].G0 = *fp++;}
#endif
            break;

        case IO_RESOLVEDISM_G0_LW:
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
            for(n = 0; n < pc; n++) {CellP[offset + n].G0_LW = *fp++;}
#endif
            break;

        case IO_RESOLVEDISM_G0_NUV:
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_NUV_VARIABLE)
            for(n = 0; n < pc; n++) {CellP[offset + n].G0_NUV = *fp++;}
#endif
            break;

        case IO_RESOLVEDISM_G0_OPT:
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_OPT_VARIABLE)
            for(n = 0; n < pc; n++) {CellP[offset + n].G0_OPT = *fp++;}
#endif
            break;

        case IO_RESOLVEDISM_CR_ZETA:
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
            for(n = 0; n < pc; n++) {CellP[offset + n].CR_ionization_rate = *fp++;}
#endif
            break;

        case IO_RESOLVEDISM_UV_LUM:
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
            for(n = 0; n < pc; n++) {P[offset + n].UV_luminosity = *fp++; P[offset + n].PE_luminosity = P[offset + n].UV_luminosity;} /* PE recomputed at the next luminosity update */
#endif
            break;

        case IO_RESOLVEDISM_LW_LUM:
#ifdef GALSF_RESOLVEDISM_G0_VARIABLE
            for(n = 0; n < pc; n++) {P[offset + n].LW_luminosity = *fp++;}
#endif
            break;

        case IO_RESOLVEDISM_LYMAN_Q:
#if defined(GALSF_RESOLVEDISM_G0_VARIABLE) && defined(GALSF_RESOLVEDISM_PHOTOION)
            for(n = 0; n < pc; n++) {P[offset + n].Lyman_photons_per_sec = *fp++;}
#endif
            break;

#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
        case IO_STELLA_STAR_BIRTH_METAL_ORIGIN:
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
            for(n = 0; n < pc; n++) {for(k = 0; k < N_METAL_ORIGIN_SLOTS; k++) {P[offset + n].BirthMetalMassFrom[k] = *fp++;}}
#endif
            break;
#endif

        case IO_RESOLVEDISM_METAL_ORIGIN:
#ifdef GALSF_RESOLVEDISM_FB
            for(n = 0; n < pc; n++) {for(k = 0; k < N_METAL_ORIGIN_SLOTS; k++) {CellP[offset + n].MetalMassFrom[k] = *fp++;}}
#endif
            break;

        case IO_KETJU_FINAL_VEL:
#ifdef KETJU_REGULARIZATION
            for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {P[offset + n].KetjuFinalVel[k] = *fp++;}}
#endif
            break;

        case IO_KETJU_SPIN:
#if defined(KETJU_REGULARIZATION) && defined(KETJU_SINKS)
            for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {P[offset + n].KetjuSpin[k] = *fp++;}}
#endif
            break;

        case IO_WIND_MASS_ACCUM:
#ifdef GALSF_RESOLVEDISM_WINDS
            for(n = 0; n < pc; n++) {P[offset + n].WindMassAccum = *fp++;}
#endif
            break;

        case IO_WIND_MOMENTUM_ACCUM:
#ifdef GALSF_RESOLVEDISM_WINDS
            for(n = 0; n < pc; n++) {P[offset + n].WindMomentumAccum = *fp++;}
#endif
            break;

        case IO_M_CURRENT_OLD:
#ifdef GALSF_RESOLVEDISM_WINDS
            for(n = 0; n < pc; n++) {P[offset + n].M_current_old = *fp++;}
#endif
            break;

        case IO_M_DRAWN_IA:
#ifdef GALSF_RESOLVEDISM_TYPE_IA
            for(n = 0; n < pc; n++) {P[offset + n].M_drawn_Ia = *fp++;}
#endif
            break;

        case IO_LAST_WIND_LOG_AGE:
#ifdef GALSF_RESOLVEDISM_SNAPSHOT_KEEPS_LAST_WIND_AGE
            for(n = 0; n < pc; n++) {P[offset + n].last_wind_log_age = *fp++;}
#endif
            break;

        case IO_NH:        /* neutral hydrogen fraction */
#if defined(RT_CHEM_PHOTOION)
            for(n = 0; n < pc; n++) {CellP[offset + n].HI = *fp++;}
#endif
            break;
            
        case IO_HII:        /* ionized hydrogen abundance */
#if defined(RT_CHEM_PHOTOION)
            for(n = 0; n < pc; n++) {CellP[offset + n].HII = *fp++;}
#endif
            break;
            
        case IO_HeI:        /* neutral Helium */
#if defined(RT_CHEM_PHOTOION_HE)
            for(n = 0; n < pc; n++) {CellP[offset + n].HeI = *fp++;}
#endif
            break;
            
        case IO_HeII:        /* ionized Helium */
#if defined(RT_CHEM_PHOTOION_HE)
            for(n = 0; n < pc; n++) {CellP[offset + n].HeII = *fp++;}
#endif
            break;

        case IO_EOS_STRESS_TENSOR: /* deviatoric stress: element 3*k+kf is S[kf][k], the inverse of the snapshot writer */
#ifdef EOS_ELASTIC
            for(n = 0; n < pc; n++) {for(k = 0; k < 3; k++) {for(int kf = 0; kf < 3; kf++) {CellP[offset + n].Elastic_Stress_Tensor[kf][k] = *fp++;}}}
#endif
            break;


        /* the other input fields (if present) are not needed to define the
             initial conditions of the code */

        case IO_COSMICRAY_KAPPA:
        case IO_AGS_RHO:
        case IO_AGS_QPT:
        case IO_AGS_PSI_RE:
        case IO_AGS_PSI_IM:
        case IO_EOSCS:
        case IO_CBE_MOMENTS:
        case IO_SFR:
        case IO_POT:
        case IO_ACCEL:
        case IO_HYDROACCEL:
        case IO_DTENTR:
        case IO_RAD_ACCEL:
        case IO_CRATE:
        case IO_HRATE:
        case IO_NHRATE:
        case IO_HHRATE:
        case IO_MCRATE:
        case IO_PHRATE:
        case IO_DCRATE:
        case IO_TSTP:
        case IO_IMF:
        case IO_DIVB:
        case IO_ABVC:
        case IO_COOLRATE:
        case IO_AMDC:
        case IO_PHI:
        case IO_GRADPHI:
        case IO_GRADRHO:
        case IO_GRADVEL:
        case IO_GRADMAG:
        case IO_TIDALTENSORPS:
        case IO_PRESSURE:
        case IO_HSMS:
        case IO_ACRB:
        case IO_VSTURB_DISS:
        case IO_VSTURB_DRIVE:
        case IO_grHI:
        case IO_grHII:
        case IO_grHM:
        case IO_grHeI:
        case IO_grHeII:
        case IO_grHeIII:
        case IO_grH2I:
        case IO_grH2II:
        case IO_grDI:
        case IO_grDII:
        case IO_grHDI:
        case IO_TURB_DIFF_COEFF:
        case IO_DYNERROR:
        case IO_DYNERRORDEFAULT:
        case IO_VDIV:
        case IO_VORT:
        case IO_CHIMES_MU:
        case IO_CHIMES_REDUCED:
        case IO_CHIMES_NH:
        case IO_CHIMES_STAR_SIGMA:
        case IO_DENS_AROUND_STAR:
        case IO_DELAY_TIME_HII:
        case IO_CHIMES_FLUX_G0:
        case IO_CHIMES_FLUX_ION:
        case IO_MACHNUM:
        case IO_DUST_TO_GAS:
        case IO_AMBIPOLAR:
        case IO_OHMIC:
        case IO_HALL:
        case IO_SOFT:
        case IO_SHOCKMACHNUM:
            break;


        case IO_LASTENTRY:
            endrun(220);
            break;
    }
}



/*! This function reads a snapshot file and distributes the data it contains
 *  to tasks 'readTask' to 'lastTask'.
 */
void read_file(char *fname, int readTask, int lastTask)
{
    size_t blockmaxlen;
    long long i, n_in_file, n_for_this_task, ntask, pc, offset = 0, task, nall, nread, nstart, npart;
    int blksize1, blksize2, type, bnr, bytes_per_blockelement, nextblock, typelist[6], id_bytes_in_file = sizeof(MyIDType);
    MPI_Status status;
    FILE *fd = 0;
    char label[4], buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    enum iofields blocknr;
    size_t bytes;


    int rank;
    long long pcsum;   /* offset of this slice in the file's dataset: spans every earlier rank's share */
    int n_blocks_zerofilled = 0; /* datasets the code asked for but the file did not have */
    hid_t hdf5_file = 0, hdf5_grp[6], hdf5_dataspace_in_file;
    hid_t hdf5_datatype = 0, hdf5_dataspace_in_memory, hdf5_dataset;
    hsize_t dims[2], count[2], start[2];

    
#define SKIP  {my_fread(&blksize1,sizeof(int),1,fd);}
#define SKIP2  {my_fread(&blksize2,sizeof(int),1,fd);}

    if(ThisTask == readTask)
    {
        if(All.ICFormat == 1 || All.ICFormat == 2)
        {
            if(!(fd = fopen(fname, "r")))
            {
                printf("can't open file `%s' for reading initial conditions.\n", fname);
                endrun(123);
            }


            if(All.ICFormat == 2)
            {
                SKIP;
                my_fread(&label, sizeof(char), 4, fd);
                my_fread(&nextblock, sizeof(int), 1, fd);
                printf("Reading header => '%c%c%c%c' (%d byte)\n", label[0], label[1], label[2], label[3], nextblock);
                SKIP2;
            }

            SKIP;
            my_fread(&header, sizeof(header), 1, fd);
            SKIP2;
            npart_in_file_from_binary_header();

            if(blksize1 != 256 || blksize2 != 256)
            {
                printf("incorrect header format\n");
                fflush(stdout);
                endrun(890);
                /* Probable error is wrong size of fill[] in header file. Needs to be 256 bytes in total. */
            }
        }



        if(All.ICFormat == 3)
        {
            read_header_attributes_in_hdf5(fname);
            hdf5_file = H5Fopen(fname, H5F_ACC_RDONLY, H5P_DEFAULT);
            if(hdf5_file < 0) {printf("can't open file `%s' for reading initial conditions.\n", fname); endrun(123);}
            for(type = 0; type < 6; type++)
            {
                if(npart_in_file[type] > 0)
                {
                    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "/PartType%d", type);
                    hdf5_grp[type] = H5Gopen(hdf5_file, buf);
                    if(hdf5_grp[type] < 0) {printf("no group %s in `%s'.\n", buf, fname); endrun(124);} /* else every block would read as absent and be zero-filled */
                }
            }
        }

        
        for(task = readTask + 1; task <= lastTask; task++)
        {
            MPI_Ssend(&header, sizeof(header), MPI_BYTE, task, TAG_HEADER, MPI_COMM_WORLD);
            MPI_Ssend(npart_in_file, 6, MPI_LONG_LONG, task, TAG_HEADER, MPI_COMM_WORLD);
        }

    }
    else
    {
        MPI_Recv(&header, sizeof(header), MPI_BYTE, readTask, TAG_HEADER, MPI_COMM_WORLD, &status);
        MPI_Recv(npart_in_file, 6, MPI_LONG_LONG, readTask, TAG_HEADER, MPI_COMM_WORLD, &status);
    }

#ifdef INPUT_IN_DOUBLEPRECISION
    if(header.flag_doubleprecision == 0)
    {
        if(ThisTask == 0) {printf("\nProblem: Code compiled with INPUT_IN_DOUBLEPRECISION, but input files are in single precision!\n"); fflush(stdout);}
        endrun(11);
    }
#else
    if(header.flag_doubleprecision)
    {
        if(ThisTask == 0) {printf("\nProblem: Code not compiled with INPUT_IN_DOUBLEPRECISION, but input files are in double precision!\n"); fflush(stdout);}
        endrun(10);
    }
#endif


    if(All.TotNumPart == 0)
    {
        if(header.num_files <= 1)
            for(i = 0; i < 6; i++)
            {
                header.npartTotal[i] = (unsigned int) (npart_in_file[i] & 0xFFFFFFFFLL);
                header.npartTotalHighWord[i] = (unsigned int) (npart_in_file[i] >> 32);
            }

        All.TotN_gas = header.npartTotal[0] + (((long long) header.npartTotalHighWord[0]) << 32);

        for(i = 0, All.TotNumPart = 0; i < 6; i++)
        {
            All.TotNumPart += header.npartTotal[i];
            All.TotNumPart += (((long long) header.npartTotalHighWord[i]) << 32);
        }


        for(i = 0; i < 6; i++) {All.MassTable[i] = header.mass[i];}

        /* The total may be any size, but what a rank holds is indexed with an int, with the tree's node indices
           above the particle range in the same int (hence the INT_MAX/4 ceiling, as for the capacity ceiling).
           Every rank computes the same value, so all stop here together if it does not fit. */
        {
            const double maxpart_wanted = All.PartAllocFactor * (double) balanced_particles_per_rank(All.TotNumPart, NTask);
            const double maxpart_limit = (double) (INT_MAX / 4);
            if(maxpart_wanted > maxpart_limit)
            {
                if(ThisTask == 0)
                {
                    printf("%lld particles over %d ranks need %.0f particle slots per rank (PartAllocFactor=%g), more than a rank "
                           "can index (%.0f). Run on at least %.0f ranks.\n", (long long) All.TotNumPart, NTask, maxpart_wanted,
                           All.PartAllocFactor, maxpart_limit, ceil(maxpart_wanted / maxpart_limit * (double) NTask));
                    fflush(stdout);
                }
                endrun(91581);
            }
        }
        All.MaxPart = (int) (All.PartAllocFactor * balanced_particles_per_rank(All.TotNumPart, NTask));
        All.MaxPartGas = (int) (All.PartAllocFactor * balanced_particles_per_rank(All.TotN_gas, NTask));	/* sets the maximum number of particles that may reside on a processor */
#ifdef ALLOW_IMBALANCED_GASPARTICLELOAD
        All.MaxPartGas = All.MaxPart; // PFH: increasing All.MaxPartGas according to this line can allow better load-balancing in some cases. however it leads to more memory problems
        // (PFH: needed to revert the change -- i.e. INCLUDE the line above: commenting it out, while it improved memory useage, causes some instability in the domain decomposition for
        //   sufficiently irregular trees. overall more stable behavior with the 'buffer', albeit at the expense of memory )
#endif

        set_particle_capacity_ceiling();   /* the capacity above is a starting point, not a bound: refinement
                                              raises it at a domain boundary, up to the ceiling fixed here */

        allocate_memory();
#ifdef GALSF_RESOLVEDISM_PER_PARTICLE_STAR_MODEL
        for(i = 0; i < All.MaxPart; i++) {P[i].StarModel = STAR_MODEL_UNKNOWN;} /* absent datasets read as 0 = unknown; inferred in init() */
#endif

        if(!(CommBuffer = mymalloc("CommBuffer", bytes = comm_buffer_bytes())))
        {
            printf("failed to allocate memory for `CommBuffer' (%g MB).\n", bytes / (1024.0 * 1024.0));
            endrun(2);
        }

        if(RestartFlag >= 2)
        {
            All.Time = All.TimeBegin = header.time;
            set_cosmo_factors_for_current_time();
        }

    }

    if(ThisTask == readTask)
    {
        for(i = 0, n_in_file = 0; i < 6; i++) {n_in_file += npart_in_file[i];}

        long long type_total[6];
        for(i = 0; i < 6; i++) {type_total[i] = (long long) header.npartTotal[i] + (((long long) header.npartTotalHighWord[i]) << 32);}
        printf("\nReading file `%s' on task=%d (contains %lld particles.)\n"
               " ..distributing this file to tasks %d-%d\n"
               "Type 0 (gas):   %12lld  (tot=%15lld) masstab=%g\n"
               "Type 1 (halo):  %12lld  (tot=%15lld) masstab=%g\n"
               "Type 2 (alt):   %12lld  (tot=%15lld) masstab=%g\n"
               "Type 3 (pic):   %12lld  (tot=%15lld) masstab=%g\n"
               "Type 4 (stars): %12lld  (tot=%15lld) masstab=%g\n"
               "Type 5 (sink):  %12lld  (tot=%15lld) masstab=%g\n\n", fname, ThisTask, n_in_file, (int) readTask, (int) lastTask,
               npart_in_file[0], type_total[0], All.MassTable[0], npart_in_file[1], type_total[1], All.MassTable[1],
               npart_in_file[2], type_total[2], All.MassTable[2], npart_in_file[3], type_total[3], All.MassTable[3],
               npart_in_file[4], type_total[4], All.MassTable[4], npart_in_file[5], type_total[5], All.MassTable[5]);
        fflush(stdout);
    }


    ntask = lastTask - readTask + 1;


    /* to collect the gas particles all at the beginning (in case several
     snapshot files are read on the current CPU) we move the collisionless
     particles such that a gap of the right size is created */

    for(type = 0, nall = 0; type < 6; type++)
    {
        n_in_file = npart_in_file[type];
        n_for_this_task = n_in_file / ntask;
        if((ThisTask - readTask) < (n_in_file % ntask)) {n_for_this_task++;}


        if(type == 0)
        {
            if(N_gas + n_for_this_task > All.MaxPartGas)
            {
                printf("Not enough space on task=%d for gas/fluid cells (space for %d, need at least %lld)\n", ThisTask, All.MaxPartGas, N_gas + n_for_this_task);
                fflush(stdout);
                endrun(172);
            }
        }

        nall += n_for_this_task;
    }

    if(NumPart + nall > All.MaxPart)
    {
        printf("Not enough space on task=%d (space for %d, need at least %lld)\n", ThisTask, All.MaxPart, NumPart + nall);
        fflush(stdout);
        endrun(173);
    }

    memmove(&P[N_gas + nall], &P[N_gas], (NumPart - N_gas) * sizeof(struct particle_data));
    nstart = N_gas;


    for(bnr = 0; bnr < 1000; bnr++)
    {
        blocknr = (enum iofields) bnr;
        if(blocknr == IO_LASTENTRY) {break;}
        if(RestartFlag == 5 && blocknr > IO_MASS) {continue;}	/* if we only do power spectra, we don't need to read other blocks beyond the mass */

        if(blockpresent(blocknr))
        {
                /* blocks only for restartflag == 0 */
                if(RestartFlag == 0 && blocknr > IO_U
                   && blocknr != IO_BFLD
#ifdef METALS
                   && !(blocknr == IO_Z && All.ICFormat == 3) /* optional in HDF5 ICs: where present it replaces InitMetallicity */
#endif
#ifdef INPUT_READ_KERNELRADIUS
                   && blocknr != IO_KERNELRADIUS
#endif
#ifdef INPUT_READ_COSMICRAYENERGY
                   && blocknr != IO_COSMICRAY_ENERGY
#endif
#ifdef SGCHEM_KEEP_IC_ABUNDANCES
                   && blocknr != IO_SGCHEM_TRACABUND
#endif
                   /* Temperature is derived output, not input: blockpresent() is keyed off
                    * OUTPUT_TEMPERATURE (implicit for any COOLING run), so this demanded a
                    * Temperature block in the ICs. The HDF5 reader probes with H5Dopen and skips
                    * a missing dataset, but gadget-binary ICs carry no block labels, so absence
                    * cannot be detected and the sequential fread ran off the end of the file
                    * (endrun 778) -- which made every legacy binary IC unreadable, e.g. the MUSIC
                    * zoom ICs behind the FIRE suite. Skip it for the binary formats ONLY, so HDF5
                    * behaviour is untouched; INPUT_READ_TEMPERATURE forces the read regardless. */
#ifdef INPUT_READ_TEMPERATURE
                   && blocknr != IO_EOSTEMP
#else
                   && (blocknr != IO_EOSTEMP || All.ICFormat == 1 || All.ICFormat == 2)
#endif
#ifdef EOS_CARRIES_ABAR
                   && blocknr != IO_EOSABAR
#endif
#ifdef RT_LTE_GREY
                   && blocknr != IO_RADGAMMA /* optional: without it the band starts in LTE with the gas */
#endif
#ifdef EOS_CARRIES_YE
                   && blocknr != IO_EOSYE
#endif
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
                   && blocknr != IO_EOSCOMP
#endif
#ifdef EOS_ELASTIC
                   && blocknr != IO_EOS_STRESS_TENSOR
#endif
#if defined(HYDRO_MESHLESS_FINITE_VOLUME) && ((HYDRO_FIX_MESH_MOTION==1)||(HYDRO_FIX_MESH_MOTION==2)||(HYDRO_FIX_MESH_MOTION==3))
                   && blocknr != IO_PARTVEL
#endif
#if defined(SINK_GRAVCAPTURE_FIXEDSINKRADIUS) && defined(INPUT_READ_SINKPROPS)
                   && blocknr != IO_SINKRAD
#endif
#if defined(SINK_PARTICLES) && defined(INPUT_READ_SINKPROPS)
                   && blocknr != IO_SINK_FORM_MASS
#endif		   
#if defined(CHIMES) && !defined(CHIMES_INITIALISE_IN_EQM)
                   && blocknr != IO_CHIMES_ABUNDANCES
#endif
#ifdef PIC_MHD
                   && blocknr != IO_GRAINTYPE
#endif
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION) && defined(INPUT_READ_SINKPROPS)
                   && blocknr != IO_R_PROTOSTAR
                   && blocknr != IO_MASS_D_PROTOSTAR
                   && blocknr != IO_ZAMS_MASS
                   && blocknr != IO_STAGE_PROTOSTAR
                   && blocknr != IO_AGE_PROTOSTAR
                   && blocknr != IO_LUM_SINGLESTAR
#endif
#if (defined(SINGLE_STAR_SINK_DYNAMICS) || defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)) && defined(INPUT_READ_SINKPROPS)
                   /* the formation time is not only a protostellar-evolution property: eligible_for_hermite()'s
                      settling window keys on it, so a pure-gravity sink build must be able to
                      read a mature age from the IC too. Same gate init.cc uses to preserve the
                      read value for type 5. Absent datasets zero-fill (= formed at t=0). */
                   && blocknr != IO_AGE
#endif
#ifdef INPUT_READ_STELLA_STARS /* Stella single stars placed in the IC keep their state on a regular start */
                   && blocknr != IO_AGE && blocknr != IO_SAMPLE_IMF_MSTAR && blocknr != IO_SAMPLED_IMF && blocknr != IO_BIRTH_METALLICITY
                   && blocknr != IO_FORMATION_DENSITY && blocknr != IO_M_DRAWN_IA && blocknr != IO_LAST_WIND_LOG_AGE && blocknr != IO_POPIII_STAR
                   && blocknr != IO_STAR_MODEL
#endif
                   )
                                continue;	/* ignore all other blocks in initial conditions */


            if(RestartFlag == 0 && (blocknr == IO_GENERATION_ID || blocknr == IO_CHILD_ID)) {continue;}
            if(RestartFlag != 3 && blocknr == IO_KETJU_CHAINID) {continue;}
#if defined(NO_CHILD_IDS_IN_ICS) || defined(ASSIGN_NEW_IDS)
            if(blocknr == IO_GENERATION_ID || blocknr == IO_CHILD_ID) {continue;}
#endif
            if((RestartFlag == 0) && (All.InitGasTemp > 0) && (blocknr == IO_U)) {continue;}
#ifdef EOS_ELASTIC
            if(RestartFlag == 0 && All.ICFormat != 3 && blocknr == IO_EOS_STRESS_TENSOR) {continue;} /* a binary IC does not carry it (the stress starts from zero); every snapshot does */
#endif


#ifdef MHD_B_SET_IN_PARAMS
            if(RestartFlag == 0 && blocknr == IO_BFLD) {continue;}
#endif

#ifdef SUBFIND
            if(RestartFlag == 2 && blocknr == IO_HSMS) {continue;}
#endif

#ifdef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
#ifndef AGS_OUTPUTZETA
            if(blocknr == IO_AGS_ZETA) {continue;}
#endif
#endif
            
#ifdef CRFLUID_ALT_SPECTRUM_SPECIALSNAPRESTART
            if(RestartFlag == 2 && blocknr == IO_COSMICRAY_SLOPES) {continue;}
#if (CRFLUID_ALT_SPECTRUM_SPECIALSNAPRESTART==2)
            if(RestartFlag == 2 && blocknr == IO_COSMICRAY_ENERGY) {continue;}
#endif
#endif

#if !defined(RADTRANSFER)
            if(RestartFlag == 2 && blocknr == IO_RADGAMMA) {continue;}
#endif
#if !(defined(OUTPUT_RT_RAD_OPACITY) && defined(RADTRANSFER))
            if(RestartFlag == 2 && blocknr == IO_RAD_OPACITY) {continue;}
#endif
#if !(defined(RT_INFRARED) && defined(RADTRANSFER))
            if(RestartFlag == 2 && blocknr == IO_RAD_TEMP) {continue;}
#endif
#if !(defined(RT_INFRARED) && defined(RADTRANSFER))
            if(RestartFlag == 2 && blocknr == IO_DUST_TEMP) {continue;}
#endif
#if !(defined(OUTPUT_RT_RAD_FLUX) && defined(RT_EVOLVE_FLUX) && defined(RADTRANSFER))
            if(RestartFlag == 2 && blocknr == IO_RAD_FLUX) {continue;}
#endif
#if !(defined(OUTPUT_EDDINGTON_TENSOR) && defined(RADTRANSFER))
            if(RestartFlag == 2 && blocknr == IO_EDDINGTON_TENSOR) {continue;}
#endif

#if defined(SINGLE_STAR_AND_SSP_HYBRID_MODEL) && defined(SINGLE_STAR_RESTART_FROM_FIRESIM)
            if(RestartFlag == 2 && blocknr == IO_RADGAMMA) {continue;}
            if(RestartFlag == 2 && blocknr == IO_RAD_OPACITY) {continue;}
            if(RestartFlag == 2 && blocknr == IO_RAD_TEMP) {continue;}
            if(RestartFlag == 2 && blocknr == IO_DUST_TEMP) {continue;}
            if(RestartFlag == 2 && blocknr == IO_RAD_FLUX) {continue;}
            if(RestartFlag == 2 && blocknr == IO_EDDINGTON_TENSOR) {continue;}
            if(RestartFlag == 2 && blocknr == IO_OSTAR) {continue;}
            if(RestartFlag == 2 && blocknr == IO_DTOSTAR) {continue;}
            if(RestartFlag == 2 && blocknr == IO_HII) {continue;}
            if(RestartFlag == 2 && blocknr == IO_HeI) {continue;}
            if(RestartFlag == 2 && blocknr == IO_HeII) {continue;}
#endif

#if defined(IO_MOLECFRAC_NOT_IN_ICFILE)
            if(RestartFlag == 2 && blocknr == IO_MOLECULARFRACTION) {continue;}
#endif

#if defined(IO_DUST_NOT_IN_ICFILE)
#if defined(GALSF_ISMDUSTCHEM_MODEL)
            if(RestartFlag == 2 && blocknr == IO_DUST_TO_GAS) {continue;}
            if(RestartFlag == 2 && blocknr == IO_DUSTCHEMZMET) {continue;}
            if(RestartFlag == 2 && blocknr == IO_DUSTCHEMSPECIESMET) {continue;}
            if(RestartFlag == 2 && blocknr == IO_ISMDUSTCHEMMOL) {continue;}
            if(RestartFlag == 2 && blocknr == IO_DCRATE) {continue;}
#if defined(GALSF_ISMDUSTCHEM_GRAINSIZEEVO)
            if(RestartFlag == 2 && blocknr == IO_MACHNUM) {continue;}
            if(RestartFlag == 2 && blocknr == IO_DUSTCHEMGRAINBINNUMBERS) {continue;}
            if(RestartFlag == 2 && blocknr == IO_DUSTCHEMGRAINBINMASS) {continue;}
#endif
#endif
#endif
            
            if(blocknr == IO_HSMS) {continue;}

#ifdef TURB_DIFF_DYNAMIC
            if(RestartFlag == 0 && blocknr == IO_TURB_DYNAMIC_COEFF) {continue;}
#endif

            if(ThisTask == readTask)
            {
                get_dataset_name(blocknr, buf);
                printf("reading block %d (%s)...\n", bnr, buf);
            }

            bytes_per_blockelement = get_bytes_per_blockelement(blocknr, 1);
            if(read_ic_block_in_double(blocknr)) {bytes_per_blockelement = get_values_per_blockelement(blocknr) * sizeof(double);}
#if (CRFLUID_ALT_SPECTRUM_SPECIALSNAPRESTART==1)
            if(RestartFlag == 2 && blocknr == IO_COSMICRAY_ENERGY) {bytes_per_blockelement = (1) * sizeof(MyInputFloat);}
#endif
#ifdef METALS /* some trickery here to enable snapshot-restarts from runs with different numbers of metal species */
            if(blocknr==IO_Z && (RestartFlag==2 || RestartFlag==0) && All.ICFormat==3 && header.flag_metals<NUM_METAL_SPECIES && header.flag_metals>0) {bytes_per_blockelement = (header.flag_metals) * sizeof(MyInputFloat);}
#endif
            blockmaxlen = comm_buffer_bytes() / bytes_per_blockelement;
            npart = get_particles_in_block(blocknr, &typelist[0], npart_in_file);

            if(npart > 0)
            {
                    if(ThisTask == readTask)
                    {
                        if(All.ICFormat == 2)
                        {
                            get_Tab_IO_Label(blocknr, label);
                            find_block(label, fd);
                        }

                        if(All.ICFormat == 1 || All.ICFormat == 2) {
                            SKIP;
                            if (blksize1 == 0) { /* workaround for MUSIC ICs */
                              SKIP2;
                              SKIP;
                            }
                            /* binary IDs are 32-bit (legacy GADGET-2) or 64-bit (LONGIDS, MUSIC, our own binary snapshots): the record length says which */
                            id_bytes_in_file = sizeof(MyIDType);
                            if(blocknr == IO_ID && (unsigned int) blksize1 == (unsigned int) (npart * sizeof(unsigned int))) {id_bytes_in_file = sizeof(unsigned int);}
                        }
                    }

                for(type = 0, offset = 0, nread = 0; type < 6; type++)
                {
                    n_in_file = npart_in_file[type];

                    pcsum = 0;

                    if(typelist[type] == 0)
                    {
                        n_for_this_task = n_in_file / ntask;
                        if((ThisTask - readTask) < (n_in_file % ntask)) {n_for_this_task++;}

                        offset += n_for_this_task;
                    }
                    else
                    {
                        /* Report a dataset this block wants that the file does not have; the read
                           below zero-fills it without comment. That is right for a fresh IC, which
                           carries a few fields and takes the rest from the parameter file. On a
                           snapshot restart it is not: blockpresent() governs both write and read,
                           so a snapshot from the same build has no absences, and one here means a
                           config change, a field added since, or a renamed dataset -- with the
                           zeros reaching the physics. Probed once per (block, type); the read loop
                           below repeats per communication chunk. */
                        if(ThisTask == readTask && All.ICFormat == 3 && n_in_file > 0)
                        {
                            get_dataset_name(blocknr, buf);
                            H5E_auto_t old_func; void *old_client_data;
                            H5Eget_auto(&old_func, &old_client_data); H5Eset_auto(NULL, NULL);
                            hid_t probe = open_dataset_or_legacy(hdf5_grp[type], buf);
                            H5Eset_auto(old_func, old_client_data);
                            if(probe < 0)
                            {
#ifdef GALSF_RESOLVEDISM_METALS_INDIVIDUAL
                                if(blocknr == IO_ELEMENT_ABUNDANCE && (RestartFlag == 2 || RestartFlag == 3))
                                    {printf("PartType%d/%s not in %s: the element slots would read as zeros (pure H, Z = 0) (STL-468)\n", type, buf, fname); endrun(8477);}
#endif
                                n_blocks_zerofilled++;
#ifdef INPUT_READ_STELLA_STARS
                                if(type == 4 && RestartFlag == 0) {IC_StellaStarBlocksAbsent |= (blocknr == IO_AGE) ? 1 : (blocknr == IO_SAMPLE_IMF_MSTAR) ? 2 : (blocknr == IO_BIRTH_METALLICITY) ? 4 : 0;}
#endif
                                if(RestartFlag >= 2)
                                    {printf("WARNING: PartType%d/%s not in %s: %lld values zero-filled\n", type, buf, fname, n_in_file); fflush(stdout);}
                            }
                            else {H5Dclose(probe);}
                        }
                        for(task = readTask; task <= lastTask; task++)
                        {
                            n_for_this_task = n_in_file / ntask;
                            if((task - readTask) < (n_in_file % ntask)) {n_for_this_task++;}

                            if(task == ThisTask)
                                if(NumPart + n_for_this_task > All.MaxPart)
                                {
                                    printf("too many particles. %d %lld %d\n", NumPart, n_for_this_task, All.MaxPart);
                                    endrun(1313);
                                }


                            do
                            {
                                pc = n_for_this_task;
                                if(pc > (int)blockmaxlen) {pc = blockmaxlen;}

                                if(ThisTask == readTask)
                                {
                                    if(All.ICFormat == 1 || All.ICFormat == 2)
                                    {
                                        if(blocknr == IO_ID && id_bytes_in_file == sizeof(unsigned int))
                                        {   /* widen to MyIDType in place, last first so no unread ID is overwritten; memcpy because the two views alias */
                                            my_fread(CommBuffer, sizeof(unsigned int), pc, fd);
                                            for(long long k = pc - 1; k >= 0; k--) {unsigned int id32; memcpy(&id32, (char *) CommBuffer + k * sizeof(unsigned int), sizeof(id32)); ((MyIDType *) CommBuffer)[k] = id32;}
                                        }
                                        else {my_fread(CommBuffer, bytes_per_blockelement, pc, fd);}
                                        nread += pc;
                                    }


                                    if(All.ICFormat == 3 && pc > 0)
                                    {
                                        get_dataset_name(blocknr, buf);
                                        /* suppress HDF5 error messages for optional datasets that may not exist in the file */
                                        H5E_auto_t old_func; void *old_client_data;
                                        H5Eget_auto(&old_func, &old_client_data);
                                        H5Eset_auto(NULL, NULL);
                                        hdf5_dataset = open_dataset_or_legacy(hdf5_grp[type], buf);
                                        H5Eset_auto(old_func, old_client_data);
#ifdef METALS
                                        if(hdf5_dataset >= 0 && blocknr == IO_Z && RestartFlag == 0)
                                        {
                                            hsize_t filedims[2] = {0, 1}; hid_t filespace = H5Dget_space(hdf5_dataset);
                                            int filerank = H5Sget_simple_extent_ndims(filespace), cols_expected = (int) (bytes_per_blockelement / sizeof(MyInputFloat));
                                            if(filerank <= 2) {H5Sget_simple_extent_dims(filespace, filedims, NULL);} else {filedims[1] = 0;}
                                            H5Sclose(filespace);
                                            /* a single column is read as a 1-D dataset, so an (N,1) one does not qualify */
                                            if(filedims[1] != (hsize_t) cols_expected || filerank != (cols_expected == 1 ? 1 : 2))
                                            {
                                                static int warned[6]; /* this runs once per communication chunk */
                                                if(!warned[type]) {printf("IC Metallicity of type %d has shape (N%s%d) where %d column(s) are expected (Header Flag_Metals = %d; a single column must be 1-D): ignoring it\n", type, (filerank == 2 ? "," : "; rank "), (filerank == 2 ? (int) filedims[1] : filerank), cols_expected, header.flag_metals); warned[type] = 1;}
                                                H5Dclose(hdf5_dataset); hdf5_dataset = -1;
                                            }
                                            else {IC_Metallicity_Columns[type] = (int) filedims[1];}
                                        }
#endif
#ifdef STELLA_ORIGIN_LABELS_THROUGH_STARS
                                        if(hdf5_dataset >= 0 && (blocknr == IO_RESOLVEDISM_METAL_ORIGIN || blocknr == IO_STELLA_STAR_BIRTH_METAL_ORIGIN))
                                        { /* label columns of another build (4 without the flag, another STELLA_RECYCLING_GENERATIONS) cannot be read (STL-388) */
                                            hsize_t filedims[2] = {0, 0}; hid_t filespace = H5Dget_space(hdf5_dataset);
                                            int filerank = H5Sget_simple_extent_ndims(filespace); if(filerank == 2) {H5Sget_simple_extent_dims(filespace, filedims, NULL);}
                                            H5Sclose(filespace);
                                            if(filerank != 2 || filedims[1] != (hsize_t) N_METAL_ORIGIN_SLOTS) {printf("snapshot block %s of type %d has %d label columns, this build has %d (STL-388)\n", buf, type, (int) filedims[1], N_METAL_ORIGIN_SLOTS); endrun(1233);}
                                        }
#endif
#if defined(SGCHEM) && defined(SGCHEM_KEEP_IC_ABUNDANCES)
                                        if(blocknr == IO_SGCHEM_TRACABUND && RestartFlag == 0) /* STL-417: the kept abundances must come from the IC, one column per tracked species */
                                        {
                                            if(hdf5_dataset < 0) {printf("SGCHEM_KEEP_IC_ABUNDANCES: the IC has no %s dataset for type %d: the chemistry would start from zero abundances\n", buf, type); endrun(8472);}
                                            hsize_t fdims[2] = {0, 0}; hid_t fspace = H5Dget_space(hdf5_dataset); int frank = H5Sget_simple_extent_ndims(fspace);
                                            if(frank >= 1 && frank <= 2) {H5Sget_simple_extent_dims(fspace, fdims, NULL);}
                                            H5Sclose(fspace);
                                            if(frank != ((TRAC_NUM == 1) ? 1 : 2) || (frank == 2 && fdims[1] != (hsize_t) TRAC_NUM) || fdims[0] != (hsize_t) npart_in_file[type])
                                                {printf("SGCHEM_KEEP_IC_ABUNDANCES: IC dataset %s has rank %d, shape (%llu,%llu); expected (%lld,%d)\n", buf, frank, (unsigned long long) fdims[0], (unsigned long long) fdims[1], (long long) npart_in_file[type], TRAC_NUM); endrun(8473);}
                                        }
#endif

                                      if(hdf5_dataset >= 0)
                                      {
                                        dims[0] = (hsize_t) npart_in_file[type];
                                        dims[1] = get_values_per_blockelement(blocknr);
#if (CRFLUID_ALT_SPECTRUM_SPECIALSNAPRESTART==1)
                                        if(RestartFlag == 2 && blocknr == IO_COSMICRAY_ENERGY) {dims[1] = 1;}
#endif
#ifdef METALS /* some trickery here to enable snapshot-restarts from runs with different numbers of metal species */
                                        if(blocknr==IO_Z && (RestartFlag==2 || RestartFlag==0) && All.ICFormat==3 && header.flag_metals<NUM_METAL_SPECIES && header.flag_metals>0) {dims[1] = header.flag_metals;}
#endif
                                        if(dims[1] == 1) {rank = 1;} else {rank = 2;}
                                        hdf5_dataspace_in_file = H5Screate_simple(rank, dims, NULL);

                                        dims[0] = pc;
                                        hdf5_dataspace_in_memory = H5Screate_simple(rank, dims, NULL);

                                        start[0] = pcsum;
                                        start[1] = 0;

                                        count[0] = pc;
                                        count[1] = get_values_per_blockelement(blocknr);
#if (CRFLUID_ALT_SPECTRUM_SPECIALSNAPRESTART==1)
                                        if(RestartFlag == 2 && blocknr == IO_COSMICRAY_ENERGY) {count[1] = 1;}
#endif
#ifdef METALS /* some trickery here to enable snapshot-restarts from runs with different numbers of metal species */
                                        if(blocknr==IO_Z && (RestartFlag==2 || RestartFlag==0) && All.ICFormat==3 && header.flag_metals<NUM_METAL_SPECIES && header.flag_metals>0) {count[1] = header.flag_metals;}
#endif
                                        pcsum += pc;

                                        H5Sselect_hyperslab(hdf5_dataspace_in_file, H5S_SELECT_SET, start, NULL, count, NULL);

                                        switch(read_ic_block_in_double(blocknr) ? 4 : get_datatype_in_block(blocknr))
                                        {
                                            case 4:
                                                hdf5_datatype = H5Tcopy(H5T_NATIVE_DOUBLE);
                                                break;

                                            case 0:
                                                hdf5_datatype = H5Tcopy(H5T_NATIVE_UINT);
                                                break;

                                            case 1:
#ifdef INPUT_IN_DOUBLEPRECISION
                                                hdf5_datatype = H5Tcopy(H5T_NATIVE_DOUBLE);
#else
                                                hdf5_datatype = H5Tcopy(H5T_NATIVE_FLOAT);
#endif
                                                break;

                                            case 2:
                                                hdf5_datatype = H5Tcopy(H5T_NATIVE_UINT64);
                                                break;

                                            case 3:
#if defined(INPUT_POSITIONS_IN_DOUBLE) || defined(INPUT_IN_DOUBLEPRECISION)
                                                hdf5_datatype = H5Tcopy(H5T_NATIVE_DOUBLE);
#else
                                                hdf5_datatype = H5Tcopy(H5T_NATIVE_FLOAT);
#endif
                                                break;
                                        }

                                        H5Dread(hdf5_dataset, hdf5_datatype, hdf5_dataspace_in_memory, hdf5_dataspace_in_file, H5P_DEFAULT, CommBuffer);
                                        H5Tclose(hdf5_datatype);
                                        H5Sclose(hdf5_dataspace_in_memory);
                                        H5Sclose(hdf5_dataspace_in_file);
                                        H5Dclose(hdf5_dataset);
                                      }
                                      else
                                      {
                                          /* Optional dataset absent from this file. Without this the fill below
                                             would read the PREVIOUS block's bytes still sitting in CommBuffer --
                                             stale-buffer garbage into whatever field this block feeds. Zero it so
                                             an absent block deterministically reads as zero (e.g. reservoirs added
                                             after a snapshot was written restart at zero, not at garbage). */
                                          memset(CommBuffer, 0, ((size_t) bytes_per_blockelement) * pc);
                                      }
                                    }

                                }

                                if(ThisTask == readTask && task != readTask && pc > 0) {MPI_Ssend(CommBuffer, bytes_per_blockelement * pc, MPI_BYTE, task, TAG_PDATA, MPI_COMM_WORLD);}

                                if(ThisTask != readTask && task == ThisTask && pc > 0) {MPI_Recv(CommBuffer, bytes_per_blockelement * pc, MPI_BYTE, readTask, TAG_PDATA, MPI_COMM_WORLD, &status);}

                                if(ThisTask == task)
                                {
                                    empty_read_buffer(blocknr, nstart + offset, pc, type);
                                    offset += pc;
                                }

                                n_for_this_task -= pc;
                            }
                            while(n_for_this_task > 0);
                        }
                    }
                }

                if(ThisTask == readTask)
                {
                        if(All.ICFormat == 1 || All.ICFormat == 2)
                        {
                            SKIP2;
                            if(blksize1 != blksize2)
                            {
                                printf("incorrect block-sizes detected!\n");
                                printf("Task=%d   blocknr=%d  blksize1=%d  blksize2=%d\n", ThisTask, bnr, blksize1, blksize2);
                                if(blocknr == IO_ID) {printf("Possible mismatch of 32bit and 64bit ID's in IC file and GIZMO compilation !\n");}
                                fflush(stdout);
                                endrun(1889);
                            }
                        }
                }
            }
        }
    }

    for(type = 0; type < 6; type++)
    {
        n_in_file = npart_in_file[type];
        n_for_this_task = n_in_file / ntask;
        if((ThisTask - readTask) < (n_in_file % ntask)) {n_for_this_task++;}
        NumPart += n_for_this_task;
        if(type == 0) {N_gas += n_for_this_task;}
    }

    if(ThisTask == readTask)
    {
        if(All.ICFormat == 1 || All.ICFormat == 2) {fclose(fd);}

        if(All.ICFormat == 3)
        {
            /* Repeated after the per-block lines, which scroll past on a big read. At RestartFlag 0
               the count is the whole report: a fresh IC is expected to be missing most blocks. */
            if(n_blocks_zerofilled > 0)
                {printf("%s: %d block(s) absent and zero-filled%s\n", fname, n_blocks_zerofilled,
                        (RestartFlag >= 2) ? " -- see the WARNING lines above" : " (normal for a fresh IC)"); fflush(stdout);}
            for(type = 5; type >= 0; type--) {if(npart_in_file[type] > 0) {H5Gclose(hdf5_grp[type]);}}
            H5Fclose(hdf5_file);
        }

    }

}



/*! This function determines on how many files a given snapshot is distributed.
 */
int find_files(char *fname)
{
    FILE *fd; char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE], buf1[DEFAULT_PATH_BUFFERSIZE_TOUSE]; int dummy;

    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.%d", fname, 0);
    snprintf(buf1, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s", fname);

    if(All.ICFormat == 3)
    {
        snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.%d.hdf5", fname, 0);
        snprintf(buf1, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s.hdf5", fname);
    }

    header.num_files = 0;

    if(ThisTask == 0)
    {
        if((fd = fopen(buf, "r")))
        {
            if(All.ICFormat == 1 || All.ICFormat == 2)
            {
                if(All.ICFormat == 2)
                {
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                }

                my_fread(&dummy, sizeof(dummy), 1, fd);
                my_fread(&header, sizeof(header), 1, fd);
                my_fread(&dummy, sizeof(dummy), 1, fd);
            }
            fclose(fd);

            if(All.ICFormat == 3) {read_header_attributes_in_hdf5(buf);}

        }
    }

    MPI_Bcast(&header, sizeof(header), MPI_BYTE, 0, MPI_COMM_WORLD);

    if(header.num_files > 0) {return header.num_files;}

    if(ThisTask == 0)
    {
        if((fd = fopen(buf1, "r")))
        {
            if(All.ICFormat == 1 || All.ICFormat == 2)
            {
                if(All.ICFormat == 2)
                {
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                    my_fread(&dummy, sizeof(dummy), 1, fd);
                }

                my_fread(&dummy, sizeof(dummy), 1, fd);
                my_fread(&header, sizeof(header), 1, fd);
                my_fread(&dummy, sizeof(dummy), 1, fd);
            }
            fclose(fd);

            if(All.ICFormat == 3) {read_header_attributes_in_hdf5(buf1);}

            header.num_files = 1;
        }
    }

    MPI_Bcast(&header, sizeof(header), MPI_BYTE, 0, MPI_COMM_WORLD);

    if(header.num_files > 0) {return header.num_files;}

    if(ThisTask == 0)
    {
        printf("\nCan't find initial conditions file.");
        printf("neither as '%s'\nnor as '%s'\n", buf, buf1);
        fflush(stdout);
    }

    endrun(0);
    return 0;
}



/*! This function assigns a certain number of files to processors, such that
 *  each processor is exactly assigned to one file, and the number of cpus per
 *  file is as homogenous as possible. The number of files may at most be
 *  equal to the number of processors.
 */
void distribute_file(int nfiles, int firstfile, int firsttask, int lasttask, int *filenr, int *primary_taskID, int *last)
{
    int ntask, filesleft, filesright, tasksleft;

    if(nfiles > 1)
    {
        ntask = lasttask - firsttask + 1;

        filesleft = (int) ((((double) (ntask / 2)) / ntask) * nfiles);
        if(filesleft <= 0)
            filesleft = 1;
        if(filesleft >= nfiles)
            filesleft = nfiles - 1;

        filesright = nfiles - filesleft;

        tasksleft = ntask / 2;

        distribute_file(filesleft, firstfile, firsttask, firsttask + tasksleft - 1, filenr, primary_taskID, last);
        distribute_file(filesright, firstfile + filesleft, firsttask + tasksleft, lasttask, filenr, primary_taskID, last);
    }
    else
    {
        if(ThisTask >= firsttask && ThisTask <= lasttask)
        {
            *filenr = firstfile;
            *primary_taskID = firsttask;
            *last = lasttask;
        }
    }
}




void read_header_attributes_in_hdf5(char *fname)
{
    hid_t hdf5_file, hdf5_headergrp, hdf5_attribute;

    /* a failed open here would leave the previous file's header in place */
    hdf5_file = H5Fopen(fname, H5F_ACC_RDONLY, H5P_DEFAULT);
    if(hdf5_file < 0) {printf("can't open file `%s' for reading initial conditions.\n", fname); endrun(123);}
    hdf5_headergrp = H5Gopen(hdf5_file, "/Header");
    if(hdf5_headergrp < 0) {printf("no group /Header in `%s'.\n", fname); endrun(124);}

    /* Counts are read at 64 bits whatever width the file stores them at, so a file holding more than 2^31
       particles of a type is read whole. The 32-bit header field keeps a copy capped at INT_MAX; the reader
       counts from npart_in_file. */
    hdf5_attribute = H5Aopen_name(hdf5_headergrp, "NumPart_ThisFile");
    H5Aread(hdf5_attribute, H5T_NATIVE_LLONG, npart_in_file);
    H5Aclose(hdf5_attribute);
    for(int t = 0; t < 6; t++) {header.npart[t] = (npart_in_file[t] > INT_MAX) ? INT_MAX : (int) npart_in_file[t];}

    /* The total is a low and a high 32-bit word; a writer that stored the whole count in the low word at 64 bits is
       read correctly too, since both words are read at 64 bits and recombined. */
    unsigned long long total_low[6] = {0,0,0,0,0,0}, total_high[6] = {0,0,0,0,0,0};
    hdf5_attribute = H5Aopen_name(hdf5_headergrp, "NumPart_Total");
    H5Aread(hdf5_attribute, H5T_NATIVE_ULLONG, total_low);
    H5Aclose(hdf5_attribute);

    hdf5_attribute = H5Aopen_name(hdf5_headergrp, "NumPart_Total_HighWord");
    H5Aread(hdf5_attribute, H5T_NATIVE_ULLONG, total_high);
    H5Aclose(hdf5_attribute);
    for(int t = 0; t < 6; t++)
    {
        unsigned long long total = (total_low[t] > 0xFFFFFFFFULL) ? total_low[t] : total_low[t] + (total_high[t] << 32);
        header.npartTotal[t] = (unsigned int) (total & 0xFFFFFFFFULL);
        header.npartTotalHighWord[t] = (unsigned int) (total >> 32);
    }

    hdf5_attribute = H5Aopen_name(hdf5_headergrp, "MassTable");
    H5Aread(hdf5_attribute, H5T_NATIVE_DOUBLE, header.mass);
    H5Aclose(hdf5_attribute);

    hdf5_attribute = H5Aopen_name(hdf5_headergrp, "Time");
    H5Aread(hdf5_attribute, H5T_NATIVE_DOUBLE, &header.time);
    H5Aclose(hdf5_attribute);

    hdf5_attribute = H5Aopen_name(hdf5_headergrp, "NumFilesPerSnapshot");
    H5Aread(hdf5_attribute, H5T_NATIVE_INT, &header.num_files);
    H5Aclose(hdf5_attribute);

    hdf5_attribute = H5Aopen_name(hdf5_headergrp, "Flag_DoublePrecision");
    H5Aread(hdf5_attribute, H5T_NATIVE_INT, &header.flag_doubleprecision);
    H5Aclose(hdf5_attribute);

#ifdef METALS /* some trickery here to enable snapshot-restarts from runs with different numbers of metal species */
    header.flag_metals = 0;
    if(RestartFlag==2 || (RestartFlag==0 && H5Aexists(hdf5_headergrp, "Flag_Metals") > 0)) /* ICs: number of Metallicity columns, 1 = total only */
    {
        hdf5_attribute = H5Aopen_name(hdf5_headergrp, "Flag_Metals");
        H5Aread(hdf5_attribute, H5T_NATIVE_INT, &header.flag_metals);
        H5Aclose(hdf5_attribute);
    }
#endif
    
    /* things that are not part of the header 'structure' we define in-code, but used in the hdf5 headers and wanted for read here, can be read below */
#if defined(SINGLE_STAR_SINK_DYNAMICS) || defined(STARFORGE_GMC_TURBINIT) || defined(SNE_BROADCAST_TIMESTEP)
    if(H5Aexists(hdf5_headergrp, "Mean_Gas_Cell_Mass_Of_Initial_Conditions") > 0) {
        hdf5_attribute = H5Aopen_name(hdf5_headergrp, "Mean_Gas_Cell_Mass_Of_Initial_Conditions");
        H5Aread(hdf5_attribute, H5T_NATIVE_DOUBLE, &All.MeanGasParticleMass); H5Aclose(hdf5_attribute);}
#endif
    if(H5Aexists(hdf5_headergrp, "Minimum_Mass_For_Cell_Merge")) { /* test for existence of this field */
        hdf5_attribute = H5Aopen_name(hdf5_headergrp, "Minimum_Mass_For_Cell_Merge"); /* open it */
        H5Aread(hdf5_attribute, H5T_NATIVE_DOUBLE, &All.MinMassForParticleMerger); H5Aclose(hdf5_attribute);} /* read it and close */
    
#if defined(GALSF) && defined(SINGLE_STAR_SINK_DYNAMICS) && defined(SINK_WIND_SPAWN)
    if(RestartFlag == 2 && H5Aexists(hdf5_headergrp, "Fresh_Sink_ID_Next") > 0) { /* fresh sink IDs handed out before this snapshot */
        unsigned long long holder = 0; hdf5_attribute = H5Aopen_name(hdf5_headergrp, "Fresh_Sink_ID_Next");
        H5Aread(hdf5_attribute, H5T_NATIVE_ULLONG, &holder); H5Aclose(hdf5_attribute); All.FreshSinkIDNext = (MyIDType) holder;}
#endif
    if(H5Aexists(hdf5_headergrp, "Maximum_Mass_For_Cell_Split")) { /* test for existence of this field */
        hdf5_attribute = H5Aopen_name(hdf5_headergrp, "Maximum_Mass_For_Cell_Split"); /* open it */
        H5Aread(hdf5_attribute, H5T_NATIVE_DOUBLE, &All.MaxMassForParticleSplit); H5Aclose(hdf5_attribute);} /* read it and close */

#ifdef SGCHEM_COSMIC_RAYS_ZERO_BEFORE_FIRST_STAR
    if(RestartFlag >= 2 && H5Aexists(hdf5_headergrp, "StarFormationHasSetIn") > 0) { /* on the tasks that read a file; init() makes it the same on all. Absent in older snapshots */
        hdf5_attribute = H5Aopen_name(hdf5_headergrp, "StarFormationHasSetIn");
        H5Aread(hdf5_attribute, H5T_NATIVE_INT, &All.StarFormationHasSetIn); H5Aclose(hdf5_attribute);}
#endif
    /* The file's data are in the code units of the run that wrote it. A snapshot restart continues that run, so
       different units in the parameterfile would silently rescale everything read: stop. Initial conditions may
       be reused on purpose with other units, so there this only warns. Files without the attributes are not checked. */
    {
        const char *unit_name[4] = {"UnitLength_In_CGS", "UnitMass_In_CGS", "UnitVelocity_In_CGS", "UnitMagneticField_In_Gauss"};
        double unit_now[4] = {UNIT_LENGTH_IN_CGS, UNIT_MASS_IN_CGS, UNIT_VEL_IN_CGS, 0};
        int n_units = 3, n_mismatch = 0;
#ifdef MAGNETIC
        unit_now[3] = All.UnitMagneticField_in_gauss; n_units = 4; /* the unit of the MagneticField dataset */
#endif
        for(int k = 0; k < n_units; k++)
        {
            if(H5Aexists(hdf5_headergrp, unit_name[k]) <= 0) {continue;}
            double unit_file = 0; hdf5_attribute = H5Aopen_name(hdf5_headergrp, unit_name[k]); H5Aread(hdf5_attribute, H5T_NATIVE_DOUBLE, &unit_file); H5Aclose(hdf5_attribute);
            if(fabs(unit_file - unit_now[k]) > 1.e-3 * fabs(unit_now[k]))
                {printf("%s: %s: %s = %g in the file header, but %g from the parameterfile\n", (RestartFlag == 2) ? "ERROR" : "WARNING", fname, unit_name[k], unit_file, unit_now[k]); n_mismatch++;}
        }
        if(n_mismatch > 0)
        {
            printf("The file is in different code units than the parameterfile sets: its contents %s.\n", (RestartFlag == 2) ? "would be misread. Fix the parameterfile (or the header attributes, if they are what is wrong)" : "are read as if they were in the parameterfile's units");
            fflush(stdout);
            if(RestartFlag == 2) {endrun(125);}
        }
    }

    H5Gclose(hdf5_headergrp);
    H5Fclose(hdf5_file);
}







/*---------------------- Routine find a block in a snapfile -------------------*/
/*-------- FILE *fd:      File handle -----------------------------------------*/
/*-------- char *label:   4 byte identifyer for block -------------------------*/
/*-------- returns length of block found, -------------------------------------*/
/*-------- the file fd points to starting point of block ----------------------*/
/*-----------------------------------------------------------------------------*/
void find_block(char *label, FILE * fd)
{
    unsigned int blocksize = 0, blksize;
    char blocklabel[5] = { "    " };

#define FBSKIP  {my_fread(&blksize,sizeof(int),1,fd);}

    rewind(fd);

    while(!feof(fd) && blocksize == 0)
    {
        FBSKIP;
        if(blksize != 8)
        {
            printf("Incorrect Format (blksize=%llu)!\n", (unsigned long long)blksize);
            endrun(1891);
        }
        else
        {
            my_fread(blocklabel, 4 * sizeof(char), 1, fd);
            my_fread(&blocksize, sizeof(int), 1, fd);
            /*
             printf("Searching <%c%c%c%c>, found Block <%s> with %d bytes\n",
             label[0],label[1],label[2],label[3],blocklabel,blocksize);
             */
            FBSKIP;
            if(strncmp(label, blocklabel, 4) != 0)
            {
                fseek(fd, blocksize, 1);
                blocksize = 0;
            }
        }
    }
    if(feof(fd))
    {
        printf("Block '%c%c%c%c' not found !\n", label[0], label[1], label[2], label[3]);
        fflush(stdout);
        endrun(1890);
    }
}
