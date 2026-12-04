#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/file.h>
#include <unistd.h>
#include <gsl/gsl_rng.h>

#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../domain/domain.h"

/* Restartfile layout sentinel (see restart()). The magic distinguishes a sentinel from the leading
   bytes of an All struct written by a pre-sentinel binary. */
#define RESTARTFILE_MAGIC 0x52535446u
#if defined(PRECISION_DIET) && (PRECISION_DIET >= 2) && !defined(GALSF_RESOLVEDISM_FB)
#define RESTARTFILE_LAYOUT_VERSION 0x10004u /* float storage of derived P/CellP fields: scripts/restart_convert.py converts older files */
#elif defined(PRECISION_DIET) && (PRECISION_DIET >= 2)
#define RESTARTFILE_LAYOUT_VERSION_STELLA_DIET /* Stella layout below, tagged with the float-storage bit */
#endif
#if defined(GALSF_RESOLVEDISM_FB) && defined(SGCHEM) && defined(COSMIC_RAY_FLUID) && defined(CRFLUID_INJECTION_AT_SHOCKS)
#define RESTARTFILE_LAYOUT_VERSION_STELLA 15u /* + metal ledger, metal-origin ledger and CR clip totals; no gsl stream */
#elif defined(GALSF_RESOLVEDISM_FB) && defined(SGCHEM) && defined(COSMIC_RAY_FLUID)
#define RESTARTFILE_LAYOUT_VERSION_STELLA 14u /* + metal ledger, metal-origin ledger and CR clip totals; no gsl stream */
#elif defined(GALSF_RESOLVEDISM_FB)
#define RESTARTFILE_LAYOUT_VERSION_STELLA 13u /* + metal ledger and metal-origin ledger totals; no gsl stream */
#else
#define RESTARTFILE_LAYOUT_VERSION_STELLA 2u
#endif

#ifndef RESTARTFILE_LAYOUT_VERSION
#ifdef RESTARTFILE_LAYOUT_VERSION_STELLA_DIET
#define RESTARTFILE_LAYOUT_VERSION (0x10000u | RESTARTFILE_LAYOUT_VERSION_STELLA)
#else
#define RESTARTFILE_LAYOUT_VERSION RESTARTFILE_LAYOUT_VERSION_STELLA
#endif
#endif
extern const unsigned int RestartfileLayoutVersion; /* external linkage keeps it in the binary for scripts/restart_convert.py */
#ifdef STELLA_WRITE_STAR_BIRTH_RECORDS
static const unsigned int restart_layout_without_birth_records = RESTARTFILE_LAYOUT_VERSION;
#undef RESTARTFILE_LAYOUT_VERSION
#define RESTARTFILE_LAYOUT_VERSION (restart_layout_without_birth_records | 0x20000u) /* + pending birth records */
#endif
const unsigned int RestartfileLayoutVersion = RESTARTFILE_LAYOUT_VERSION;
struct restart_layout_header {unsigned int magic, layout_version; unsigned long long size_all, size_p, size_cell;};

static FILE *fd;

#ifdef CHIMES 
static ChimesFloat *gasAbundancesBuf;
#endif 

static void in(int *x, int modus);
static void byten(void *x, size_t n, int modus);

int old_MaxPart = 0, new_MaxPart;


/*! This function reads or writes the restart files.
 * Each processor writes its own restart file, with the
 * I/O being done in parallel. To avoid congestion of the disks
 * you can tell the program to restrict the number of files
 * that are simultaneously written to NumFilesWrittenInParallel.
 *
 * If modus>0  the restart()-routine reads, 
 * if modus==0 it writes a restart file. 
 */

/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified heavily
 * (adding/removing read/write items, allowing for different variables
 * to be changed or re-initialized on restarts, and changing variable units,
 * allowing run-time option modifications, rewriting for new libraries,
 * reconfiguring how some memory is structured, etc.)
 * by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

void restart(int modus)
{
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE], buf_bak[DEFAULT_PATH_BUFFERSIZE_TOUSE], buf_mv[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    double save_PartAllocFactor;
    int nprocgroup, primaryTask, groupTask;
    struct global_data_all_processes all_task0;
    int nmulti = DomainSegmentsPerTask, regular_restarts_are_valid = 1, backup_restarts_are_valid = 1;
    

#ifdef CHIMES 
    int partIndex, abunIndex; 
#endif 
    
    if(modus == 0) {sink_ledger_flush();} /* so the sink ledger holds every event up to this restart point */
    if(modus == 0) {force_flush_motion_bounds();} /* top-level bounds raised since this step's flush are still waiting, in process memory only, to reach the other ranks' copies: a resumed run would never deliver them. Collective, like this call */
    if(ThisTask == 0 && modus == 0) // writing re-start files: move old files to .bak
    {
        snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles", All.OutputDir);
        mkdir(buf, 02755);
        int i_Task_iter;
        for(i_Task_iter=0; i_Task_iter<NTask; i_Task_iter++)
        {
            snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d", All.OutputDir, All.RestartFile, i_Task_iter);
            snprintf(buf_bak, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d.bak", All.OutputDir, All.RestartFile, i_Task_iter);
#ifdef IO_REDUNDANT_BACKUP_RESTARTFILE_FREQUENCY
            if( (((int)(CPUThisRun/All.CpuTimeBetRestartFile)) % ((int)IO_REDUNDANT_BACKUP_RESTARTFILE_FREQUENCY)) == 0)
            {
                char buf_bak2[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(buf_bak2, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d.bak2", All.OutputDir, All.RestartFile, i_Task_iter);
                rename(buf_bak,buf_bak2); // move old backup restart files to .bak2 files //
            }
#endif
            rename(buf,buf_bak); // move old restart files to .bak files //
        }
    }
    if(modus == 1) // reading re-start files. make sure to check all the files to read exist!
    {
        int i_Task_iter;
        for(i_Task_iter=0; i_Task_iter<NTask; i_Task_iter++)
        {
            snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d", All.OutputDir, All.RestartFile, i_Task_iter);
            snprintf(buf_bak, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d.bak", All.OutputDir, All.RestartFile, i_Task_iter);
            if(!(fd = fopen(buf, "r"))) {regular_restarts_are_valid=0;} else {fclose(fd);} // check if regular restart exists
            if(!(fd = fopen(buf_bak, "r"))) {backup_restarts_are_valid=0;} else {fclose(fd);} // check if backup restart exists
        }
        if(ThisTask == 0)
        {
            if((regular_restarts_are_valid == 0) && (backup_restarts_are_valid == 0))
            {
                printf("Fatal error. Full set of restart files ('%s' or '%s') not found - check the restarts are uncorrupted and your MPI process number has not changed.\n", buf, buf_bak);
                endrun(7871);
            }
            if((regular_restarts_are_valid == 0) && (backup_restarts_are_valid == 1))
            {
                printf("Default restartfiles ('%s') not found - they are incomplete or corrupted [number of files matching MPI process number not found. But apparently valid set of backup restartfiles ('%s') found. Attempting to use those.\n", buf, buf_bak);
            }
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    
    snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d", All.OutputDir, All.RestartFile, ThisTask);
    if((modus == 1) && (regular_restarts_are_valid == 0) && (backup_restarts_are_valid == 1)) {snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d.bak", All.OutputDir, All.RestartFile, ThisTask);}
    snprintf(buf_bak, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/restartfiles/%s.%d.bak", All.OutputDir, All.RestartFile, ThisTask);
    snprintf(buf_mv, DEFAULT_PATH_BUFFERSIZE_TOUSE, "mv %s %s", buf, buf_bak);
    
    if((NTask < All.NumFilesWrittenInParallel))
    {
        printf("Fatal error.\nNumber of processors must be greater than or equal to `NumFilesWrittenInParallel'.\n");
        endrun(2131);
    }
    
    nprocgroup = NTask / All.NumFilesWrittenInParallel;
    
    if((NTask % All.NumFilesWrittenInParallel))
    {
        nprocgroup++;
    }

  primaryTask = (ThisTask / nprocgroup) * nprocgroup;

  for(groupTask = 0; groupTask < nprocgroup; groupTask++)
    {
      if(ThisTask == (primaryTask + groupTask))	/* ok, it's this processor's turn */
	{
	  if(modus)
	    {
	      if(!(fd = fopen(buf, "r")))
		{
		  if(!(fd = fopen(buf_bak, "r")))
		    {
		      printf("Restart file '%s' nor '%s' found.\n", buf, buf_bak);
		      endrun(7870);
		    }
		}
	    }
	  else
	    {
	      if(!(fd = fopen(buf, "w")))
		{
		  printf("Restart file '%s' cannot be opened.\n", buf);
		  endrun(7878);
		}
	    }


	  save_PartAllocFactor = All.PartAllocFactor;

	  /* Layout sentinel. What follows is a raw byte image of All, P, CellP and a hand-picked list of
	     globals, so any change to those structs or to that list makes older restartfiles unreadable --
	     and without this header they misread silently (every later field shifted) or crash somewhere far
	     downstream. Written first; on read a present-but-different header is a clean, explained abort,
	     and a file without one (pre-sentinel) is read as before. Struct sizes are checked automatically;
	     bump RESTARTFILE_LAYOUT_VERSION whenever a byten() field is added or removed below without a
	     struct size changing. */
	  {
	      struct restart_layout_header hdr = {RESTARTFILE_MAGIC, RESTARTFILE_LAYOUT_VERSION,
	          (unsigned long long) sizeof(struct global_data_all_processes), (unsigned long long) sizeof(struct particle_data), (unsigned long long) sizeof(struct gas_cell_data)};
	      struct restart_layout_header want = hdr;
	      byten(&hdr, sizeof(hdr), modus);
	      if(modus && hdr.magic != want.magic)
		{
		  /* No header: written before the sentinel existed. Its layout cannot be verified, so read it exactly as
		     before -- resuming a run on a newer commit with an unchanged layout is routine and must keep working.
		     Rewind the bytes just consumed; they are the head of All. */
		  fseek(fd, -(long) sizeof(hdr), SEEK_CUR);
		  if(ThisTask == 0) {printf("Restart file '%s' carries no layout header (pre-sentinel binary): layout not verifiable, reading it as before.\n", buf); fflush(stdout);}
		}
	      else if(modus && (hdr.layout_version != want.layout_version || hdr.size_all != want.size_all || hdr.size_p != want.size_p || hdr.size_cell != want.size_cell))
		{
		  printf("Restart file '%s' was written with a different data layout (file/binary: layout version %u/%u, sizeof All %llu/%llu, P %llu/%llu, CellP %llu/%llu). "
			 "Restartfiles are byte images and do not survive changes to these structures: resume with the binary that wrote them, restart from a snapshot, "
			 "or convert the files with scripts/restart_convert.py (e.g. to or from a PRECISION_DIET=2 build).\n",
			 buf, hdr.layout_version, want.layout_version, hdr.size_all, want.size_all, hdr.size_p, want.size_p, hdr.size_cell, want.size_cell);
		  fflush(stdout);
		  endrun(7879);
		}
	  }

	  /* common data  */
	  byten(&All, sizeof(struct global_data_all_processes), modus);

	  if(ThisTask == 0 && modus > 0)
	    all_task0 = All;

	  if(modus > 0 && groupTask == 0)	/* read */
	    {
	      MPI_Bcast(&all_task0, sizeof(struct global_data_all_processes), MPI_BYTE, 0, MPI_COMM_WORLD);
	    }


	  if(modus)		/* read */
	    {
	      if(All.PartAllocFactor != save_PartAllocFactor)
		{
		  old_MaxPart = All.MaxPart;	/* old MaxPart */

		  if(ThisTask == 0)
		    printf("PartAllocFactor changed: %f/%f , adapting bounds ...\n",
			   All.PartAllocFactor, save_PartAllocFactor);

		  All.PartAllocFactor = save_PartAllocFactor;
		  All.MaxPart = (int) (All.PartAllocFactor * balanced_particles_per_rank(All.TotNumPart, NTask));
		  All.MaxPartGas = (int) (All.PartAllocFactor * balanced_particles_per_rank(All.TotN_gas, NTask));
#ifdef ALLOW_IMBALANCED_GASPARTICLELOAD
          All.MaxPartGas = All.MaxPart; // PFH: increasing All.MaxPartGas according to this line can allow better load-balancing in some cases. however it leads to more memory problems
#endif
          new_MaxPart = All.MaxPart;

          /* The run's capacity ceiling was fixed when its initial conditions were read and travels in the
             restart file.  Raising PartAllocFactor past it breaks that, so say so here where the cause is
             obvious rather than at the first domain boundary.  A restart onto more memory does not move the
             ceiling: a run that genuinely needs a larger one starts fresh. */
          if(All.MaxPart > All.MaxPartExpandable)
            {
              if(ThisTask == 0)
                {
                  printf("PartAllocFactor was raised so far that %d particle slots would exceed this run's ceiling of %d, which was fixed when it started. "
                         "Restart with the original value, or start a fresh run at the larger one.\n", All.MaxPart, All.MaxPartExpandable);
                  fflush(stdout);
                }
              endrun(23);
            }

		  save_PartAllocFactor = -1;
		}

	      if(all_task0.Time != All.Time)
		{
		  printf("The restart file on task=%d is not consistent with the one on task=0\n", ThisTask);
		  fflush(stdout);
		  endrun(16);
		}

	      allocate_memory();
	    }

	  in(&NumPart, modus);
	  if(NumPart > All.MaxPart)
	    {
	      printf("it seems you have reduced(!) 'PartAllocFactor' below the value of %g needed to load the restart file.\n", NumPart / (((double) All.TotNumPart) / NTask));
	      printf("fatal error\n");
	      endrun(22);
	    }

	  if(modus)		/* read */
	    {
	      if(old_MaxPart) {All.MaxPart = old_MaxPart;}	/* such that tree is still valid */
	    }


	  /* Particle data  */
	  byten(&P[0], NumPart * sizeof(struct particle_data), modus);

	  in(&N_gas, modus);
	  if(N_gas > 0)
	    {
	      if(N_gas > All.MaxPartGas)
		{
		  printf("GAS: it seems you have reduced(!) 'PartAllocFactor' below the value of %g needed to load the restart file.\n", N_gas / (((double) All.TotN_gas) / NTask));
		  printf("fatal error\n");
		  endrun(222);
		}
	      /* fluid-cell data  */
	      byten(&CellP[0], N_gas * sizeof(struct gas_cell_data), modus);
#ifdef HYDRO_EXACT_PAIR_FLUX_EXCHANGE
	      { /* pair-flux records waiting for the opening kick */
		  long long npf = pairflux_restart_count(); byten(&npf, sizeof(npf), modus);
		  void *pf = pairflux_restart_buffer(modus ? npf : -1); if(npf > 0) {byten(pf, npf * pairflux_record_size(), modus);}
	      }
#endif

#ifdef CHIMES 
	      gasAbundancesBuf = (ChimesFloat *) malloc(N_gas * ChimesGlobalVars.totalNumberOfSpecies * sizeof(ChimesFloat));

	      if (!modus) /* write */
		{
		  /* Read abundance arrays into buffer */
		  for (partIndex = 0; partIndex < N_gas; partIndex++)
		    {
		      for (abunIndex = 0; abunIndex < ChimesGlobalVars.totalNumberOfSpecies; abunIndex++)
                {gasAbundancesBuf[(partIndex * ChimesGlobalVars.totalNumberOfSpecies) + abunIndex] = ChimesGasVars[partIndex].abundances[abunIndex];}
		    }
		}

	      /* Abundance buffer */
	      byten(&gasAbundancesBuf[0], N_gas * ChimesGlobalVars.totalNumberOfSpecies * sizeof(ChimesFloat), modus);
	      /* GasVars */
	      byten(&ChimesGasVars[0], N_gas * sizeof(struct gasVariables), modus);
			  
	      if (modus) /* read */
		{
		  for (partIndex = 0; partIndex < N_gas; partIndex++)
		    {
		      /* Allocate memory for abundance arrays */
		      allocate_gas_abundances_memory(&(ChimesGasVars[partIndex]), &ChimesGlobalVars);
		      
		      /* Read abundances from buffer */
		      for (abunIndex = 0; abunIndex < ChimesGlobalVars.totalNumberOfSpecies; abunIndex++)
                {ChimesGasVars[partIndex].abundances[abunIndex] = gasAbundancesBuf[(partIndex * ChimesGlobalVars.totalNumberOfSpecies) + abunIndex];}

#ifdef CHIMES_TURB_DIFF_IONS 
		      chimes_update_turbulent_abundances(partIndex, 1, P, CellP); 
#endif 
		    }
		}
	      free(gasAbundancesBuf); 
#endif
	    }

	  byten(&SelRnd, sizeof(SelRnd), modus);

#ifdef TURB_DRIVING
      byten(gsl_rng_state(StRng), gsl_rng_size(StRng), modus);
	  byten(&StNModes, sizeof(StNModes), modus);
	  byten(StOUPhases, StNModes*6*sizeof(double),modus);
	  byten(StAmpl, StNModes*sizeof(double),modus);
	  byten(StAka, StNModes*3*sizeof(double),modus);
	  byten(StAkb, StNModes*3*sizeof(double),modus);
	  byten(StMode, StNModes*3*sizeof(double),modus);
	  byten(&StTPrev, sizeof(StTPrev),modus);
#endif

	  /* Cross-step tree-rebuild-request state. These are plain globals (not inside All), so
	     without serializing them a raise pending at dump time vanished on resume: the
	     resume-time decomposition below is conditional on MULTIPLEDOMAINS having changed, so
	     nothing repaired the loss and the resumed run kept walking a condemned/stale tree.
	     NB THIS EXTENDS THE RESTARTFILE FORMAT: files written before this change cannot be
	     resumed by this build (and vice versa). */
	  byten(&TreeReconstructFlag, sizeof(TreeReconstructFlag), modus);
	  byten(&TreeMomentsStaleFlag, sizeof(TreeMomentsStaleFlag), modus);
	  byten(&DomainReconstructFlag, sizeof(DomainReconstructFlag), modus);
#ifdef STELLA_WRITE_STAR_BIRTH_RECORDS
	  {size_t rs_ = stella_birth_records_record_size(), rs_file_ = rs_; byten(&rs_file_, sizeof(rs_file_), modus); /* record size: another build's records cannot be read */
	   if(rs_file_ != rs_) {printf("BIRTH RECORDS: restart file holds records of %zu bytes, this build %zu\n", rs_file_, rs_); endrun(1234);}
	   size_t nb_ = stella_birth_records_restart_bytes(); byten(&nb_, sizeof(nb_), modus);
	   if(nb_ % rs_) {printf("BIRTH RECORDS: restart file holds %zu bytes of records, not a multiple of %zu\n", nb_, rs_); endrun(1235);}
	   byten(stella_birth_records_restart_buffer(nb_), nb_, modus);} /* this rank's records not yet in a birth_records file */
#endif

#ifdef GALSF_RESOLVEDISM_FB
	  /* per-rank cumulative ledger totals (ENERGYinfo, feedback log) */
	  byten(&CumulFeedbackEnergy, sizeof(double), modus);
	  byten(&CumulFeedbackCoupled, sizeof(double), modus);
	  byten(&CumulSFEnergyRemoved, sizeof(double), modus);
	  byten(&CumulFeedbackMass, sizeof(double), modus);
	  byten(&CumulFeedbackMetals, sizeof(double), modus);
	  byten(&CumulMetalYieldToGas, sizeof(CumulMetalYieldToGas), modus);
	  byten(&CumulMetalEjectedFromStars, sizeof(CumulMetalEjectedFromStars), modus);
	  byten(CumulOriginToGas, sizeof(CumulOriginToGas), modus);
	  byten(CumulOriginFromGas, sizeof(CumulOriginFromGas), modus);
#if defined(METALS) && defined(GALSF_RESOLVEDISM_METALS_INDIVIDUAL)
	  byten(CumulElemToGas, sizeof(CumulElemToGas), modus);
	  byten(CumulElemFromStars, sizeof(CumulElemFromStars), modus);
#endif
	  byten(&CumulStarMassFormed, sizeof(double), modus);
	  in(&CumulSNe, modus);
	  in(&CumulAGB, modus);
	  in(&CumulIa, modus);
#ifdef SGCHEM
	  byten(&CumulCoolingEnergyLoss, sizeof(double), modus);
	  byten(&CumulKickFloorEnergy, sizeof(double), modus);
	  byten(&CumulMHDNumEnergy, sizeof(double), modus);
	  byten(&CumulPIHeatErg, sizeof(double), modus);
	  byten(&PIHeatPendingErg, sizeof(double), modus);
	  byten(&PIHeatPendingCells, sizeof(double), modus);
#ifdef COSMIC_RAY_FLUID
	  byten(&CumulCRLossEnergy, sizeof(double), modus);
	  byten(&CumulCRInjectedErg, sizeof(double), modus);
	  byten(&CumulCRClipEnergy, sizeof(double), modus);
#if defined(CRFLUID_INJECTION_AT_SHOCKS) && defined(GALSF_RESOLVEDISM)
	  byten(&CumulCRShockEnergy, sizeof(double), modus);
#endif
#endif
#endif
#endif
	  /* insertions accepted by the standing tree since its build: the rebuild ladder sums this over ranks, so a
	     resume that restarts it at zero rebuilds later than the run it continues. Extends the restartfile format. */
	  byten(&ForceAddElementToTree_CallsSinceBuild, sizeof(ForceAddElementToTree_CallsSinceBuild), modus);

	  /* write flags for active timebins */
	  byten(TimeBinActive, TIMEBINS * sizeof(int), modus);

	  /* now store relevant data for tree */
        in(&Gas_split, modus);
#ifdef GALSF
        in(&Stars_converted, modus);
#endif


	  /* now store relevant data for tree */

	  in(&nmulti, modus);
        in(&NTopleaves, modus);
        in(&NTopnodes, modus);
	  /* nmulti is the segments-per-rank count the stored layout was built with; this build can hold any count up to MULTIPLEDOMAINS */
	  if(modus != 0 && (nmulti < 1 || nmulti > MULTIPLEDOMAINS))
	    {
	      if(ThisTask == 0)
		printf
		  ("Restart files hold %d domain segments per rank, more than this build's MULTIPLEDOMAINS=%d.\nWe will need to discard tree stored in restart files and construct a new one.\n",
		   nmulti, (int) MULTIPLEDOMAINS);

	      /* In this case we must do a new domain decomposition! */
	    }
	  else
	    {

	      if(modus)		/* read */
		{
		  DomainSegmentsPerTask = nmulti;
		  domain_allocate();
		  force_treeallocate((int) (All.TreeAllocFactor * All.MaxPart) + NTopnodes, All.MaxPart);
		}

	      in(&Numnodestree, modus);

	      if(Numnodestree > MaxNodes)
		{
		  printf
		    ("Tree storage: it seems you have reduced(!) 'PartAllocFactor' below the value needed to load the restart file (task=%d). "
		     "Numnodestree=%d  MaxNodes=%d\n", ThisTask, Numnodestree, MaxNodes);
		  endrun(221);
		}

	      byten(Nodes_base, Numnodestree * sizeof(struct NODE), modus);
	      byten(Extnodes_base, Numnodestree * sizeof(struct extNODE), modus);

	      byten(Father, NumPart * sizeof(int), modus);

	      byten(Nextnode, NumPart * sizeof(int), modus);
	      byten(Nextnode + All.MaxPart, NTopnodes * sizeof(int), modus);

	      byten(DomainStartList, NTask * DomainSegmentsPerTask * sizeof(int), modus);
	      byten(DomainEndList, NTask * DomainSegmentsPerTask * sizeof(int), modus);
	      byten(TopNodes, NTopnodes * sizeof(struct topnode_data), modus);
	      byten(DomainTask, NTopnodes * sizeof(int), modus);
	      byten(DomainNodeIndex, NTopleaves * sizeof(int), modus);

	      byten(DomainCorner, 3 * sizeof(double), modus);
	      byten(DomainCenter, 3 * sizeof(double), modus);
	      byten(&DomainLen, sizeof(double), modus);
	      byten(&DomainFac, sizeof(double), modus);

	      if(modus)		/* read */
		{
		  /* Extnodes[].Flag is serialized but GlobFlag, the counter it is compared against, is not.
		     A resume restarts the counter at 0 while nodes keep old markers, so a node could read as
		     already-visited and be skipped by force_update_tree(). Flag is only a within-pass marker, so
		     clearing every Flag is sufficient. Do not seed GlobFlag from max(Flag) instead: entries the
		     build never wrote are uninitialized and can push the counter toward INT_MAX. */
		  int i;
		  for(i = 0; i < Numnodestree; i++) {Extnodes_base[i].Flag = 0;}
		  GlobFlag = 0;
		  /* The loaded tree stands in for a build: arm the motion-bound raises and size their
		     bookkeeping to it, or every raise outside the kick is dropped until the next build. */
		  force_motion_bounds_reset(1);
		}
	    }

	  fclose(fd);
	}
      else			/* wait inside the group */
	{
	  if(modus > 0 && groupTask == 0)	/* read */
	    {
	      MPI_Bcast(&all_task0, sizeof(struct global_data_all_processes), MPI_BYTE, 0, MPI_COMM_WORLD);
	    }
	}

      MPI_Barrier(MPI_COMM_WORLD);
    }


  if(modus != 0)
    {
      /* every rank chose above, from its own file, whether to load the stored tree; the files of one run agree */
      int nmulti_min, nmulti_max;
      MPI_Allreduce(&nmulti, &nmulti_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      MPI_Allreduce(&nmulti, &nmulti_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      if(nmulti_min != nmulti_max)
        {
          if(ThisTask == 0) {printf("Restart files disagree on domain segments per rank (%d to %d): they are not from one run. Stopping.\n", nmulti_min, nmulti_max);}
          endrun(7872);
        }
    }

  if(modus != 0 && (nmulti < 1 || nmulti > MULTIPLEDOMAINS))	/* in this case we must force a domain decomposition */
    {
        if(ThisTask == 0) {printf("Doing extra domain decomposition because the stored layout does not fit MULTIPLEDOMAINS\n"); fflush(stdout);}

      domain_Decomposition(0, 0, 0);
      /* The decomposition only allocates the tree, but the resumed run walks it before anything offers a
         rebuild (the Hermite predictor pass): build it here, as a loaded layout would have provided it. */
      force_treebuild(NumPart, NULL);
      TreeReconstructFlag = 0;
      TreeMomentsStaleFlag = 0;
    }
#ifdef STARS_INTEGRATED_BY_RUMI
  if(modus == 0) {rumi_save_state();} else {rumi_load_state();} /* RUMI++ library state beside GIZMO's */
#endif
}



/* reads/writes n bytes 
 */
void byten(void *x, size_t n, int modus)
{
  if(modus)
    my_fread(x, n, 1, fd);
  else
    my_fwrite(x, n, 1, fd);
}


/* reads/writes one int 
 */
void in(int *x, int modus)
{
  if(modus)
    my_fread(x, 1, sizeof(int), fd);
  else
    my_fwrite(x, 1, sizeof(int), fd);
}
