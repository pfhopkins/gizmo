
#-----------------------------------------------------------------
#
# You might be looking for the compile-time Makefile options of the code...
#
# They have moved to a separate file.
#
# To build the code, do the following:
#
#  (1) Copy the file "Template-Config.sh"  to  "Config.sh"
#
#        cp Template-Config.sh Config.sh 
#
#  (2) Edit "Config.sh" as needed for your application
#
#  (3) Run "make"
#
#
#  New compile-time options should be added to the 
#  file "Template-Config.sh" only. Usually, the should be added
#  there in the disabled/default version.
#
#  "Config.sh" should *not* be checked in to the repository
#
#  Note: It is possible to override the default name of the 
#  Config.sh file, if desired, as well as the name of the
#  executable. For example:
#
#   make  CONFIG=MyNewConf.sh  EXEC=GIZMO
# 
#-----------------------------------------------------------------
#
# You might also be looking for the target system SYSTYPE option
#
# It has also moved to a separate file.
#
# To build the code, do the following:
#
# (A) set the SYSTYPE variable in your .bashrc (or similar file):
#
#        e.g. export SYSTYPE=Magny
# or
#
# (B) set SYSTYPE in Makefile.systype 
#     This file has priority over your shell variable.:
#
#     Uncomment your system in  "Makefile.systype".
#
# If you add an ifeq for a new system below, also add that systype to
# Template-Makefile.systype
#
###########
#
# This file was originally part of the GADGET3 code developed by
#   Volker Springel. The code has been modified
#   substantially by Phil Hopkins (phopkins@caltech.edu) for GIZMO
#   (dealing with new files and filename conventions, libraries, parser, logic)
#
#############

CONFIG   =  Config.sh
PERL     =  /usr/bin/perl

RESULT     := $(shell CONFIG=$(CONFIG) PERL=$(PERL) make -f config-makefile)
CONFIGVARS := $(shell cat GIZMO_config.h)
ifneq (,$(findstring CHEMCOOL,$(CONFIGVARS)))
$(error Config.sh sets a CHEMCOOL option: CHEMCOOL was renamed to SGCHEM (CHEMCOOL_X -> SGCHEM_X, IO_CHEMCOOL_X -> IO_SGCHEM_X, GALSF_CHEMCOOL_X -> GALSF_SGCHEM_X))
endif

HG_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null)
HG_REPO := $(shell git config --get remote.origin.url)
HG_BRANCH := $(shell git rev-parse --abbrev-ref HEAD 2>/dev/null)
# tracked files that differ from the commit (untracked files are not detected)
HG_DIRTY := $(if $(HG_COMMIT),$(shell git diff --quiet HEAD -- . 2>/dev/null || echo "-tracked-dirty"),)
BUILD_HOST := $(or $(HOSTNAME),$(shell hostname 2>/dev/null),unknown-host)
BUILDINFO = "Build on $(BUILD_HOST) by $(USER) from $(HG_BRANCH):$(HG_COMMIT)$(HG_DIRTY) at $(HG_REPO)"
OPT += -DBUILDINFO='$(BUILDINFO)'
OPT += -DGIZMO_SOURCE_DIR='"$(CURDIR)/"'


# initialize some default flags -- these will all get re-written below
CC	= mpicc		# sets the C-compiler (default, will be set for machine below)
CXX	= mpiCC		# sets the C++-compiler (default, will be set for machine below)
FC	= mpif90	# sets the fortran compiler (default, will be set for machine below)
OPTIMIZE = -Wall  -g   # optimization and warning flags (default)
MPICHLIB = -lmpich	# mpi library (arbitrary default, set for machine below)
CHIMESINCL = # default to empty, will only be used below if called
CHIMESLIBS = # default to empty, will only be used below if called
HYPRE_INCL = # hypre library for AMG-preconditioned solver in MG gradient correction
HYPRE_LIBS = # hypre library for AMG-preconditioned solver in MG gradient correction



## read the systype information to use the blocks below for different machines
## precedence: environment SYSTYPE overrides; otherwise ~/.gizmo is checked before Makefile.systype
HOME_GIZMO := $(wildcard $(HOME)/.gizmo)
ifdef SYSTYPE
SYSTYPE := "$(patsubst "%",%,$(SYSTYPE))"
else ifneq ($(HOME_GIZMO),)
include $(HOME_GIZMO)
SYSTYPE := "$(patsubst "%",%,$(SYSTYPE))"
else
include Makefile.systype
endif

ifneq ($(HOME_GIZMO),)
INCL = $(HOME_GIZMO)
else ifeq ($(wildcard Makefile.systype), Makefile.systype)
INCL = Makefile.systype
else
INCL =
endif
FINCL =



#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"Freya")
## Freya (MPA), CPU nodes. Modelled on "Raven-OpenMPI" (same MPCDF module layout), but with plain
## -O2 and no -march so objects built on the login node run on every Freya node type.
## modules: module load gcc/14 openmpi/5.0 gsl/2.7 fftw-mpi/3.3.10 hdf5-serial/1.14.1
CC       =  mpicc
CXX      =  mpicxx -std=c++14
FC       =  mpifort
OPTIMIZE = -g -O2 -Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
GSL_INCL = -I$(GSL_HOME)/include
GSL_LIBS = -L$(GSL_HOME)/lib -Wl,-rpath,$(GSL_HOME)/lib
FFTW_INCL= -I$(FFTW_HOME)/include
FFTW_LIBS= -L$(FFTW_HOME)/lib -Wl,-rpath,$(FFTW_HOME)/lib
HDF5INCL = -I$(HDF5_HOME)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_HOME)/lib -Wl,-rpath,$(HDF5_HOME)/lib -lhdf5 -lz
MPICHLIB =
OPT     += -DHDF5_DISABLE_VERSION_CHECK
endif

ifeq ($(SYSTYPE),"Orion-OpenMPI")
CC       =  mpicc
CXX      =  mpicxx -std=c++14
FC       =  mpifort
OPTIMIZE = -g -O3 -march=native -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
GSL_INCL = -I$(GSL_HOME)/include
GSL_LIBS = -L$(GSL_HOME)/lib
FFTW_INCL= -I$(FFTW_HOME)/include
FFTW_LIBS= -L$(FFTW_HOME)/lib
HDF5INCL = -I$(HDF5_HOME)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_HOME)/lib -lhdf5 -lz
MPICHLIB = -lstdc++
# KETJU: Kokkos 5.0 install (OpenMP + Serial, gcc 13) for the mstar library
KOKKOS_ROOT ?= /u/uli/sw/kokkos/5.0.0-openmp-gcc13
OPT     += -DHDF5_DISABLE_VERSION_CHECK
## modules: module load gcc openmpi gsl hwloc fftw-mpi hdf5-mpi
endif


#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"Trillium")
CC       = mpicc
CXX      = mpicxx
FC       = mpif90
OPTIMIZE = -O3 -funroll-loops -march=native
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
GSL_INCL = -I${EBROOTGSL}/include
GSL_LIBS = -L${EBROOTGSL}/lib -lgsl -lgslcblas
FFTW_INCL= -I${EBROOTFFTWMPI}/include
FFTW_LIBS= -L${EBROOTFFTWMPI}/lib -lfftw3 -lfftw3_omp
MPICHLIB =
HDF5INCL = -I${EBROOTHDF5}/include -DH5_USE_16_API
HDF5LIB  = -L${EBROOTHDF5}/lib -lhdf5 -lz
OPT     += -DUSE_MPI_IN_PLACE -DHDF5_DISABLE_VERSION_CHECK
ifneq (USE_FFTW3, $(findstring USE_FFTW3, $(CONFIGVARS)))
OPT += -DUSE_FFTW3
endif
HYPRE_PATH = /scratch/vasissua/SHIVAN2/gizmo_tests_sfdev/hypre
## Notes [Vasilii Pustovoit], Oct 2026:
##
## Trillium (Alliance Canada / SciNet), 2x AMD EPYC 9655 = 192 cores per node, SLURM. Compute nodes have NO internet.
##
## Modules (load before building AND in the job script):
##    module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 fftw-mpi/3.3.10 gsl/2.7 hdf5/1.14.2
##    (+ python/3.10 for the pytest harness)
##
## hypre (only needed for MHD_MODIFIED_GRADIENT): the only hypre module is a CUDA build, so build hypre 2.32.0 from
## source with the modules above (gizmo_tests_sfdev/build_hypre.sh) and point HYPRE_PATH (above) at the prefix; the
## generic HYPRE_PATH fallback further down adds -I/-L/-rpath/-lHYPRE. Change HYPRE_PATH to your own build.
##
## Downloads (ICs, cooling tables, EOS tables): fetch them on the LOGIN node first (compute nodes are offline);
##    the test harness takes a URL cache for this.
##
#############
## TESTING ##
#############
##
## Test-parameter changes needed:
##   aneos_giant_impact : PartAllocFactor                         2    -> 4
##   forgedinfire       : Max_Memory_Per_MPI_Task_in_MB           5000 -> 16000
##   forgedinfire       : ParticleNumberMemoryImbalance_Limit     1.9  -> 4
##   shu_jets, SN_singlestar, wind_singlestar: call get_cooling_tables() before building/running (data staging:
##     COOL_METAL_LINES_BY_SPECIES otherwise makes GIZMO curl spcool_tables.tgz itself, which fails offline)
##
## Tests: ran 2026-10-16 onwards (full-suite array 2584797, 1 node per test directory, 18000 s per-test timeout),
##    then reruns of the long tests with 192 cores and 22 h (finished a few days later). 315 results counted:
##    PASS 290, XFAIL 9, NOT IMPL 8 (modules not in starforge_dev), UPSTREAM 6, TIMEOUT 2.
##    TIMEOUT: forgedinfire (2 ranks; 22 h) and isodisk[baseline] (GIZMO's default TimeLimitCPU stops
##    at 0.85 x 24 h = 20.4 h at t = 0.084 of 0.5; params do not set TimeLimitCPU).
##    UPSTREAM (potential bugs in upstream code/tests): c_shock[2-4], fire_rtsources[2-2], fire[baseline],
##    rt, read_ic_binary[sensitivity_demands_temperature], rt_closed_box[source-n1e3-8].
##    Long passes: core 23.4 h on 192 cores, hernquist[tidal_ags] 9.5 h.
##    Per-test cores / hours / outcome: see test_reports/PR_DRAFT.md.
endif

#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"CITAstarq")
CC       =  mpicc
CXX      =  mpicxx
FC       =  $(CC)
OPTIMIZE =  -O3 -ffast-math -march=znver3 -mtune=znver3 -funroll-loops -finline-functions -march=native -flto -fno-fat-lto-objects
OPTIMIZE+= -g -Wall # For debugging
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
    OPTIMIZE += -fopenmp   # openmp required compiler flags
endif
GSL_INCL =  -I/cita/modules/gsl/2.7.1/include/gsl
GSL_LIBS =  -L/cita/modules/gsl/2.7.1/lib -lgsl -lgslcblas
FFTW_INCL=  -I/cita/modules/fftw/3.3.10-openmpi-ucx/include
FFTW_LIBS=  -L/cita/modules/fftw/3.3.10-openmpi-ucx/lib -lfftw3
MPICHLIB =
HDF5INCL =  -I/cita/modules/hdf5/1.12.1-ucx/include -DH5_USE_16_API
HDF5LIB  =  -L/cita/modules/hdf5/1.12.1-ucx/lib -lhdf5 -lz
OPT     += -DUSE_MPI_IN_PLACE -DHDF5_DISABLE_VERSION_CHECK
## Notes [Vasilii Pustovoit], Oct 2026:
##
## CITA cluster, queue starq (nodes tpb9x): AMD EPYC 7763 = 128 cores, 1 TB per node.
##  Modules to load, before building AND in the job script:
##    module load gcc/13.2.0 openmpi/4.1.2-ucx gsl/2.7.1 hdf5/1.12.1-ucx fftw/3.3.10-openmpi-ucx
##
## Your .params file should contain MaxMemsize 7500 (otherwise the code grabs a lot of memory/threads).
##
## hypre (only for MHD_MODIFIED_GRADIENT): there is no CITA hypre module. Build hypre 2.32.0 with the modules above
## (--enable-shared --without-superlu --without-openmp) on SHARED storage visible from the compute nodes (NOT
## /home on interactive nodes).
##
## Running:
##    qsub -q starq -l select=1:ncpus=96:mpiprocs=48 -l place=free -l walltime=24:00:00 job.sh
##    job.sh: module load (above); export OMP_NUM_THREADS=2; mpirun -np 48 ./GIZMO p.params
##    Use ONE node for the tests marked below: across 2 starq nodes hernquist[ags] ran ~10^4x slower
##    (t = 1.5 of 118 in 20.4 h; the same run takes 19.5 min on one node), isodisk showed the same.
##
#############
## TESTING ##
#############
##
## Test-parameter changes needed:
##   aneos_giant_impact : PartAllocFactor                         2    -> 4
##   forgedinfire       : Max_Memory_Per_MPI_Task_in_MB           5000 -> 16000
##   forgedinfire       : ParticleNumberMemoryImbalance_Limit     1.9  -> 4
##   shu_jets, SN_singlestar, wind_singlestar: call get_cooling_tables() before building/running (data staging:
##     COOL_METAL_LINES_BY_SPECIES otherwise makes GIZMO curl spcool_tables.tgz itself, which fails offline)
##
## Tests: ran 2026-10-15 -> 2026-10-16 (full suite, 56 cores of a shared node = 28 ranks x 2 OpenMP,
##    1800 s per-test timeout), then reruns of the long tests, 22 h, 2 nodes x 96 = 192 cores, until 2026-10-20.
##    317 results: PASS 294, XFAIL 8, NOT IMPL 8, UPSTREAM 4, TIMEOUT 3.
##    TIMEOUT: forgedinfire (2 ranks fixed by the test, 22 h), core (192 cores, killed at the 24 h walltime, baseline variant at
##    snapshot 8/10), isodisk[baseline] (1 node / 96 cores: TimeLimitCPU stop at 20.9 h, t = 0.141 of 0.5).
##    UPSTREAM: c_shock[2-4], fire_rtsources[2-2], rt, read_ic_binary[sensitivity_demands_temperature].
##    Passes needing long runs: hernquist[tidal_ags] 8.2 h (192 cores), hernquist[ags] 19.5 min (1 node, 96 cores),
##    kh_wengen 2.95 h, shu_jets 2.0 h each, sbcluster 55 min, zeldovich_mhd 26 min.
endif

#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"CITAbob")
CC       =  mpicc
CXX      =  mpicxx
FC       =  $(CC)
OPTIMIZE =  -O3 -ffast-math -march=znver3 -mtune=znver3 -funroll-loops -finline-functions -march=native -flto -fno-fat-lto-objects
OPTIMIZE+= -g -Wall # For debugging
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
    OPTIMIZE += -fopenmp   # openmp required compiler flags
endif
GSL_INCL =  -I/cita/modules/gsl/2.7.1/include/gsl
GSL_LIBS =  -L/cita/modules/gsl/2.7.1/lib -lgsl -lgslcblas
FFTW_INCL=  -I/cita/modules/fftw/3.3.10-openmpi-ucx/include
FFTW_LIBS=  -L/cita/modules/fftw/3.3.10-openmpi-ucx/lib -lfftw3
MPICHLIB =
HDF5INCL =  -I/cita/modules/hdf5/1.12.1-ucx/include -DH5_USE_16_API
HDF5LIB  =  -L/cita/modules/hdf5/1.12.1-ucx/lib -lhdf5 -lz
OPT     += -DUSE_MPI_IN_PLACE -DHDF5_DISABLE_VERSION_CHECK
## Notes [Vasilii Pustovoit], Oct 2026:
##
## CITA cluster, queue greenq (nodes tpb*): 2x Intel Xeon Gold 6130 = 32 cores / 64 hw threads, 128 GB per node.
## Modules to load, before building AND in the job script:
##    module load gcc/13.2.0 openmpi/4.1.2-ucx gsl/2.7.1 hdf5/1.12.1-ucx fftw/3.3.10-openmpi-ucx
##
## Your .params file should contain MaxMemsize 7500 (otherwise the code grabs a lot of memory/threads).
##
## hypre (only for MHD_MODIFIED_GRADIENT): there is no CITA hypre module. Build hypre 2.32.0 with the modules above
## (--enable-shared --without-superlu --without-openmp) on SHARED storage visible from the compute nodes (NOT
## /home on interactive nodes).
##
## Running (greenq lets all users together run at most 384 cores at once; a 6-node job can wait for days):
##    (example) qsub -q greenq -l select=1:ncpus=32:mpiprocs=32 -l place=scatter:excl -l walltime=24:00:00 job.sh
##    job.sh: module load (above); export OMP_NUM_THREADS=2; mpirun --use-hwthread-cpus --oversubscribe -np 32 ./GIZMO p.params
##    Long tests: 6 nodes, select=6:ncpus=32:mpiprocs=16, 96 ranks x 2 OpenMP = 192 cores.
##
#############
## TESTING ##
#############
##
## Test-parameter changes needed:
##   aneos_giant_impact : PartAllocFactor                         2    -> 4
##   forgedinfire       : Max_Memory_Per_MPI_Task_in_MB           5000 -> 16000
##   forgedinfire       : ParticleNumberMemoryImbalance_Limit     1.9  -> 4
##   shu_jets, SN_singlestar, wind_singlestar: call get_cooling_tables() before building/running (data staging:
##     COOL_METAL_LINES_BY_SPECIES otherwise makes GIZMO curl spcool_tables.tgz itself, which fails offline)
##
## Tests: ran 2026-10-15 -> 2026-10-16 (full suite, 1 node = 32 ranks x 2 OpenMP, 1800 s per-test
##    timeout), then reruns of the long tests, 22 h, 6 nodes = 192 cores, until 2026-10-20 (queue time mostly).
##    317 results: PASS 293, XFAIL 8, NOT IMPL 8, UPSTREAM 5, TIMEOUT 3.
##    TIMEOUT: forgedinfire (2 ranks fixed by the test, 22 h), core (192 cores, killed at the 24 h walltime, baseline
##    see test_reports/cita_greenq.md for the variant reached), isodisk[baseline] (GIZMO's default TimeLimitCPU stops it at 20.3 h, t = 0.099 of 0.5;
##    params do not set TimeLimitCPU).
##    UPSTREAM: c_shock[2-4], fire_rtsources[2-2], rt, read_ic_binary[sensitivity_demands_temperature],
##    aneos_giant_impact[2-2] (NaN on Intel CPUs: Riemann solver "failed to find positive pressure").
##    Passes needing long runs on 192 cores: kh_wengen 3.3 h, shu_jets 2.1 h (rad-jets_merge) / 2.0 h (nomerge),
##    hernquist[ewald] 1.3 h, mri 50 min, sbcluster 47 min, blob 22 min, zeldovich_mhd 22 min.
##    Per-test cores / hours / outcome: see test_reports/PR_DRAFT.md.
endif

#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"CITA2")
CC       =  mpicc
CXX      =  mpicxx
FC       =  mpif90
OPTIMIZE =  -O3 -march=native -mtune=native -funroll-loops -finline-functions -flto=auto -fno-fat-lto-objects
OPTIMIZE += -g -Wall
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
    OPTIMIZE += -fopenmp
endif
GSL_INCL =  -I$(GSL_INC)
GSL_LIBS =  -L$(GSL_LIB) -Wl,-rpath,$(GSL_LIB) -lgsl -lgslcblas
FFTW_INCL=  -I$(FFTW_INC)
FFTW_LIBS=  -L$(FFTW_LIB) -Wl,-rpath,$(FFTW_LIB)
MPICHLIB =
HDF5INCL =  -I$(HDF5_INC) -DH5_USE_16_API
HDF5LIB  =  -L$(HDF5_LIB) -Wl,-rpath,$(HDF5_LIB) -lhdf5 -lz
## MHD_MODIFIED_GRADIENT needs hypre: `module load hypre` (OpenHPC 2.33.0; it also loads openblas and
## superlu, which libHYPRE.so needs but does not link itself -> undefined dgemm_/dtrsv_/... otherwise).
ifneq ($(HYPRE_DIR),)
ifeq (MHD_MODIFIED_GRADIENT,$(findstring MHD_MODIFIED_GRADIENT,$(CONFIGVARS)))
HYPRE_INCL = -I$(HYPRE_INC)
HYPRE_LIBS = -L$(HYPRE_LIB) -Wl,-rpath,$(HYPRE_LIB) -lHYPRE \
             -L$(OPENBLAS_LIB) -Wl,-rpath,$(OPENBLAS_LIB) -lopenblas \
             -L$(SUPERLU_LIB) -Wl,-rpath,$(SUPERLU_LIB) -lsuperlu
endif
endif
OPT     += -DUSE_MPI_IN_PLACE
## Notes [Vasilii Pustovoit], Oct 2026:
##
## CITA ricky2 cluster, submit host ricky2, Rocky Linux 9.6, OpenHPC; nodes tpb2xx:
## 2x Intel Xeon Gold 6148 = 40 cores / 80 hw threads (AVX-512), ~189 GB; queues earthq/marsq/jupiterq/...).
## Do NOT run GIZMO or heavy builds on the ricky2 login node: use the queue.
## Modules (before building AND in the job script; OpenHPC gnu14 + openmpi5, Open MPI 5.0.7):
##    module load gnu14 openmpi5 hdf5 fftw gsl hypre
## Python for the test harness: /cita/modules/miniconda/python-3.13.13 (the module pythons break ssl on compute nodes).
##
## Running (1 node = 40 MPI ranks x 2 OpenMP hw threads; OMP_NUM_THREADS=2):
##    (example) qsub -q earthq -l select=1:ncpus=80:mpiprocs=80 -l place=scatter:excl -l walltime=48:00:00 job.sh
##    job.sh: module load (above); export OMP_NUM_THREADS=2; mpirun --use-hwthread-cpus --oversubscribe -np 40 ./GIZMO p.params
##
#############
## TESTING ##
#############
##
## Test-parameter changes needed:
##   aneos_giant_impact : PartAllocFactor                         2    -> 4
##   forgedinfire       : Max_Memory_Per_MPI_Task_in_MB           5000 -> 16000
##   forgedinfire       : ParticleNumberMemoryImbalance_Limit     1.9  -> 4
##   shu_jets, SN_singlestar, wind_singlestar: call get_cooling_tables() before building/running (data staging:
##     COOL_METAL_LINES_BY_SPECIES otherwise makes GIZMO curl spcool_tables.tgz itself, which fails offline)
##
## Tests: ran 2026-10-15 -> 2026-10-16 (full suite, 1 node, 40 ranks x 2 OpenMP, 1800 s per-test
##    timeout), then reruns of the long tests, 22 h, 5 nodes = 200 cores, until 2026-10-20.
##    317 results: PASS 293, XFAIL 8, NOT IMPL 8, UPSTREAM 6, TIMEOUT 2.
##    TIMEOUT: forgedinfire (2 ranks fixed by the test, 22 h) and core (200 cores, killed at the 24 h walltime, 3rd
##    variant at snapshot 9/10).
##    UPSTREAM: c_shock[2-4], fire_rtsources[2-2], rt, read_ic_binary[sensitivity_demands_temperature],
##    aneos_giant_impact[2-2] (NaN on Intel CPUs: Riemann solver "failed to find positive pressure"), isodisk[baseline]
##    (test checks gas-only mass but stars form; total mass conserved to 1.5e-8).
##    The full suite ran without the hypre lines/module; they were added for the MHD_MODIFIED_GRADIENT reruns (all pass).
##    Per-test cores / hours / outcome: see test_reports/PR_DRAFT.md.
endif

ifeq ($(SYSTYPE),"Frontera")
CC       =  mpicc
CXX      =  mpicxx -std=c++17
FC       =  mpif90 -nofor_main
OPTIMIZE = -ggdb -O2 -xCORE-AVX2 -Wno-unknown-pragmas -Wall -Wno-format-security -qopenmp
ifeq (CHIMES,$(findstring CHIMES,$(CONFIGVARS)))
CHIMESINCL = -I$(TACC_SUNDIALS_INC)
CHIMESLIBS = -L$(TACC_SUNDIALS_LIB) -lsundials_cvode -lsundials_nvecserial
endif
## HEALPix vec2pix_ring is now implemented inline in gravity/healpix_utils.h - no external library needed
ifeq (NEED_HEALPIX,$(findstring NEED_HEALPIX,$(CONFIGVARS)))
HEALPIXINCL =
HEALPIXLIBS =
endif
ifeq (MHD_MODIFIED_GRADIENT,$(findstring MHD_MODIFIED_GRADIENT,$(CONFIGVARS)))
HYPRE_VERSION := $(shell ls /opt/homebrew/Cellar/hypre/ 2>/dev/null | sort -V | tail -n 1)
HYPRE_INCL = -I/opt/homebrew/Cellar/hypre/$(HYPRE_VERSION)/include/
HYPRE_LIBS = -L/opt/homebrew/Cellar/hypre/$(HYPRE_VERSION)/lib/ -lHYPRE
endif
MKL_INCL = -I$(TACC_MKL_INC)
MKL_LIBS = -L$(TACC_MKL_LIB) -mkl=sequential
GSL_INCL = -I$(TACC_GSL_INC)
GSL_LIBS = -L$(TACC_GSL_LIB) -lgsl -lgslcblas
FFTW_INCL= -I$(TACC_FFTW3_INC)
FFTW_LIBS= -L$(TACC_FFTW3_LIB)
HDF5INCL = -I$(TACC_HDF5_INC) -DH5_USE_16_API
HDF5LIB  = -L$(TACC_HDF5_LIB) -lhdf5 -lz
MPICHLIB = #
OPT     += -DHDF5_DISABLE_VERSION_CHECK
## compiles with module set: intel/19 impi hdf5 fftw3 gsl valgrind python3
endif


#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"Raven-OpenMPI")
CC       =  mpicc
CXX      =  mpicxx -std=c++14
FC       =  mpifort
OPTIMIZE = -g -O3 -march=native -Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
GSL_INCL = -I$(GSL_HOME)/include
GSL_LIBS = -L$(GSL_HOME)/lib
FFTW_INCL= -I$(FFTW_HOME)/include
FFTW_LIBS= -L$(FFTW_HOME)/lib
HDF5INCL = -I$(HDF5_HOME)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_HOME)/lib -lhdf5 -lz
MPICHLIB =
OPT     += -DHDF5_DISABLE_VERSION_CHECK
## modules: module load gcc openmpi gsl hwloc fftw-mpi hdf5-mpi
endif




#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"ViperGccOpenMPI")
CC       =  mpicc
CXX      =  mpicxx -std=c++14
FC       =  mpifort
OPTIMIZE = -g -O3 -march=znver4 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
GSL_INCL = -I$(GSL_HOME)/include
GSL_LIBS = -L$(GSL_HOME)/lib
FFTW_INCL= -I$(FFTW_HOME)/include
FFTW_LIBS= -L$(FFTW_HOME)/lib
HDF5INCL = -I$(HDF5_HOME)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_HOME)/lib -lhdf5 -lz
MPICHLIB =
OPT     += -DHDF5_DISABLE_VERSION_CHECK
## modules: module load gcc openmpi gsl hwloc fftw-mpi hdf5-mpi
endif


#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"CaltechHPC")
CC       =  mpicc
CXX      =  mpic++
FC       =  mpif90 -nofor_main
OPTIMIZE = -O2 -xCORE-AVX2
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -qopenmp
endif
ifeq (MHD_MODIFIED_GRADIENT,$(findstring MHD_MODIFIED_GRADIENT,$(CONFIGVARS)))
HYPRE_VERSION := $(shell ls /opt/homebrew/Cellar/hypre/ 2>/dev/null | sort -V | tail -n 1)
HYPRE_INCL = -I/opt/homebrew/Cellar/hypre/$(HYPRE_VERSION)/include/
HYPRE_LIBS = -L/opt/homebrew/Cellar/hypre/$(HYPRE_VERSION)/lib/ -lHYPRE
endif
MKL_INCL = -I$(CPATH)
MKL_LIBS = -L$(LIBRARY_PATH) -mkl=sequential
GSL_INCL = -I$(CPATH)
GSL_LIBS = -L$(LIBRARY_PATH)
FFTW_INCL= -I$(CPATH)
FFTW_LIBS= -L$(LIBRARY_PATH)
HDF5INCL = -I$(CPATH) -DH5_USE_16_API
HDF5LIB  = -L$(LIBRARY_PATH) -lhdf5 -lz
MPICHLIB = #
OPT     += -DHDF5_DISABLE_VERSION_CHECK
# Compiles with following modules:   1) intel/20.1    2) hdf5/1.10.1   3) gsl/2.4       4) fftw/3.3.7
endif

#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"BigRed200")
CC       =  cc # For Cray use this instead of mpicc
CXX      =  CC # mpic++
FC       =  $(CC)
OPTIMIZE =  -O2

# Extra compile time warning flags
# OPTIMIZE += -Wall -Wextra -Wuninitialized -Wno-unused-parameter -Wno-unused-function -Wno-sign-conversion -Wno-unused-variable -Wno-unused-but-set-variable

ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -qopenmp
endif
# All the library paths are already setup
MKL_INCL =
MKL_LIBS = -mkl=sequential
GSL_INCL = -I/N/soft/sles15sp6/gsl/gnu/2.8/include
GSL_LIBS = -L/N/soft/sles15sp6/gsl/gnu/2.8/lib
FFTW_INCL=
FFTW_LIBS=
HDF5INCL =
HDF5LIB  = -lhdf5 -lz
MPICHLIB =

# For mpi intel compilers and HDF5
OPT += -DUSE_MPI_IN_PLACE -DH5_USE_16_API -DNO_ISEND_IRECV_IN_DOMAIN -DHDF5_DISABLE_VERSION_CHECK
## modules to load: (August 2025)
## module swap PrgEnv-gnu PrgEnv-intel
## module swap cray-mpich-ucx/9.0.0 cray-mpich-ucx/8.1.32  # currently defaults to a pre-release mpi version
## module load gsl cray-fftw cray-hdf5
## srun --cpus-per-task=$SLURM_CPUS_PER_TASK --ntasks-per-node=$SLURM_NTASKS_PER_NODE --nodes=$SLURM_JOB_NUM_NODES ./GIZMO ./gizmo_parameters.txt
endif

#----------------------------------------------------------------------------------------------
ifeq ($(SYSTYPE),"Expanse")
CC       = mpicc
CXX      = mpicxx
FC       = $(CC)
OPTIMIZE = -Ofast
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -qopenmp
endif
GSL_INCL = -I$(GSLHOME)/include
GSL_LIBS = -L$(GSLHOME)/lib
FFTW_INCL= -I$(FFTWHOME)/include
FFTW_LIBS= -L$(FFTWHOME)/lib
HDF5INCL = -I$(HDF5HOME)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5HOME)/lib -lhdf5 -lz
MPICHLIB = #
OPT     += #
## modules to load
## module load slurm intel openmpi_ib fftw/2.1.5 gsl hdf5
## run job with
## mpirun -v -x LD_LIBRARY_PATH ./GIZMO params.txt
endif

#----------------------------------------------------------------------------------------------
# Environment for building GIZMO on a macbook with libraries installed via homebrew. But note
# that the specific GSL and HDF5 versions are hardcoded here...
ifeq ($(SYSTYPE),"MacBookCellar")
CC       =  mpicc
CXX      =  mpicxx -std=c++17
FC       =  $(CC) #mpifort  ## change this to "mpifort" for packages requiring linking secondary fortran code, currently -only- the helmholtz eos modules do this, so I leave it un-linked for now to save people the compiler headaches
OPTIMIZE = -O3 -funroll-loops -ffast-math -march=native -flto 
OPTIMIZE += -Wno-unused-command-line-argument ## -g -Wall # compiler warnings
ifeq (CHIMES,$(findstring CHIMES,$(CONFIGVARS)))
#CXX     = mpic++
CHIMESINCL = -I/usr/local/include/sundials
CHIMESLIBS = -L/usr/local/lib -lsundials_cvode -lsundials_nvecserial
endif
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include
OPTIMIZE += -L/opt/homebrew/opt/libomp/lib -lomp
endif
ifeq (MHD_MODIFIED_GRADIENT,$(findstring MHD_MODIFIED_GRADIENT,$(CONFIGVARS)))
ifneq (MHD_MODIFIED_GRADIENT_CG_ONLY,$(findstring MHD_MODIFIED_GRADIENT_CG_ONLY,$(CONFIGVARS)))
HYPRE_VERSION := $(shell ls /opt/homebrew/Cellar/hypre/ 2>/dev/null | sort -V | tail -n 1)
HYPRE_INCL = -I/opt/homebrew/Cellar/hypre/$(HYPRE_VERSION)/include/
HYPRE_LIBS = -L/opt/homebrew/Cellar/hypre/$(HYPRE_VERSION)/lib/ -lHYPRE
endif
endif
ifeq (MHD_MODIFIED_GRADIENT_USE_PARDISO,$(findstring MHD_MODIFIED_GRADIENT_USE_PARDISO,$(CONFIGVARS)))
MKL_INCL = -I$(MKLROOT)/include
MKL_LIBS = -L$(MKLROOT)/lib -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl
else
MKL_INCL = #
MKL_LIBS = #
endif
GSL_INCL = -I/opt/homebrew/Cellar/gsl/2.8/include #-I$(PORTINCLUDE)
GSL_LIBS = -L/opt/homebrew/Cellar/gsl/2.8/lib #-L$(PORTLIB)
FFTW_INCL= -I/opt/homebrew/Cellar/fftw/3.3.10_3/include
FFTW_LIBS= -L/opt/homebrew/Cellar/fftw/3.3.10_3/lib
HDF5_VERSION := $(shell ls /opt/homebrew/Cellar/hdf5/ 2>/dev/null | sort -V | tail -n 1)
HDF5INCL = -I/opt/homebrew/Cellar/hdf5/$(HDF5_VERSION)/include -DH5_USE_16_API  #-I$(PORTINCLUDE) -DH5_USE_16_API
HDF5LIB  = -L/opt/homebrew/Cellar/hdf5/$(HDF5_VERSION)/lib -lhdf5 -lz  #-L$(PORTLIB)
MPICHLIB = #
OPT     += -DDISABLE_ALIGNED_ALLOC -DCHIMES_USE_DOUBLE_PRECISION #
endif

#----------------------------------------------------------------------------------------------
# Environment for building GIZMO on a MacBook with a Conda / Miniforge prefix (CONDA_PREFIX).
ifeq ($(SYSTYPE),"MacBookConda")
ifeq ($(strip $(CONDA_PREFIX)),)
$(error MacBookConda requires CONDA_PREFIX to be set to the active Conda/Miniforge environment)
endif
CC       =  mpicc
CXX      =  mpicxx -std=c++17
FC       =  $(CC)
OPTIMIZE = -O3 -funroll-loops -march=native
OPTIMIZE += -Wno-unused-command-line-argument
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -Xpreprocessor -fopenmp -I$(CONDA_PREFIX)/include -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib -lomp
endif
GSL_INCL = -I$(CONDA_PREFIX)/include
GSL_LIBS = -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib
FFTW_INCL= -I$(CONDA_PREFIX)/include
FFTW_LIBS= -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib
HDF5INCL = -I$(CONDA_PREFIX)/include -DH5_USE_16_API
HDF5LIB  = -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib -lhdf5 -lz
MKL_INCL = #
MKL_LIBS = #
MPICHLIB = #
OPT     += -DDISABLE_ALIGNED_ALLOC -DCHIMES_USE_DOUBLE_PRECISION $(OPT_EXTRA)
endif

#----------------------------
ifeq ($(SYSTYPE),"github-ubuntu")
CC       =  mpicc
CXX      =  mpicxx
FC       =  $(CC)
OPTIMIZE = -g -fcommon -O1 -funroll-loops -finline-functions -funswitch-loops -fpredictive-commoning -fgcse-after-reload -fipa-cp-clone  ## optimizations for gcc compilers (1/2)
OPTIMIZE += -ftree-loop-distribute-patterns -fvect-cost-model -ftree-partial-pre   ## optimizations for gcc compilers (2/2)
OPTIMIZE += -g -Wall # compiler warnings
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
ifeq (CHIMES,$(findstring CHIMES,$(CONFIGVARS)))
CXX     = mpic++
CHIMESINCL = -I/usr/include/sundials
CHIMESLIBS = -L/usr/lib -lsundials_cvode -lsundials_nvecserial
endif
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp # openmp required compiler flags
FC       = $(CC)
endif
MKL_INCL = #
MKL_LIBS = #
GSL_INCL = -I/usr/include
GSL_LIBS = -L/usr/lib 
FFTW_INCL= -I/usr/include
FFTW_LIBS= -L/usr/lib
HDF5INCL = -I/usr/include/hdf5/openmpi -DH5_USE_16_API
HDF5LIB  = -L/usr/lib/x86_64-linux-gnu/hdf5/openmpi/ -lhdf5 -lz
MPICHLIB = #
OPT     += -DDISABLE_ALIGNED_ALLOC -DCHIMES_USE_DOUBLE_PRECISION
## to get required packages: sudo apt install libhdf5-openmpi-dev libgsl-dev libopenmpi-dev
endif

#----------------------------
# Should work on any Flatiron institute linux cluster environment: rusty, popeye and linux workstations
ifeq ($(SYSTYPE),"RUSTY")
CC       =   mpicc
ifeq (SOFTDOUBLEDOUBLE,$(findstring SOFTDOUBLEDOUBLE,$(OPT)))
CC       =   mpicxx
endif
FC      = mpifort
OPTIMIZE =  -O3 -ffast-math -funroll-loops -march=native -g -Wall
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
GSL_INCL = -I$(GSL_BASE)/include
GSL_LIBS = -L$(GSL_BASE)/lib -Xlinker -R -Xlinker $(GSL_BASE) -lgsl -lgslcblas
FFTW3_BASE= /mnt/sw/nix/store/bjzkf3pwcw0gy54db19kd4rl0xdiq98s-fftw-3.3.10/.
FFTW_INCL= -I$(FFTW3_BASE)/include
FFTW_LIBS= -L$(FFTW3_BASE)/lib -Xlinker -R -Xlinker $(FFTW3_BASE)/lib
MPICHLIB =
HDF5INCL = -I$(HDF5_BASE)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_BASE)/lib -Xlinker -R -Xlinker $(HDF5_BASE)/lib -lhdf5 -lz
endif


#================================================================================
# Rusty (Flatiron) -- per-architecture systypes.
#
# The generic "RUSTY" systype above uses -march=native, which requires building on
# the same node type you run on. The three blocks below name the target explicitly
# so you can build anywhere (e.g. a workstation or a login node) and still get a
# correctly-tuned binary. Pick the one matching your --constraint.
#
#   systype         --constraint     cores/node   RAM/node   ISA target
#   RUSTY_ROME      rome                128        1.0 TB    znver2  (Zen 2)
#   RUSTY_GENOA     genoa                96        1.5 TB    znver4  (Zen 4)
#   RUSTY_ICELAKE   icelake&cpu          64        1.0 TB    icelake-server
#
# ---- HOW TO RUN (measured 2026-08-02, 2.5e6-cell STARFORGE full-physics box) ----
#
# 1. USE PURE MPI. One rank per core, OPENMP off. Throughput in a fixed wall-clock
#    budget, best config per node type:
#        Genoa  96x1 -> 24 steps      (best absolute AND best per core)
#        Rome  128x1 -> 16 steps
#        Ice    64x1 -> 13 steps
#    Per-core cost (core-seconds/step, lower better): Genoa ~500, Ice ~700, Rome ~1150.
#    Genoa wins outright despite having fewer cores than Rome -- prefer it when free.
#
# 2. HYBRID MPI+OpenMP COSTS YOU THROUGHPUT. Relative to pure MPI on the same node:
#    2 threads/rank is roughly free (Rome ties), then it degrades -- ~1.5-2x slower
#    by 8 threads/rank, ~2.5x by 16. Only go hybrid if you need fewer ranks for
#    memory reasons; 2 threads/rank is the sweet spot if you must.
#
# 3. IF YOU BUILD WITH OPENMP, YOU MUST PASS --cpu-bind=cores TO srun:
#        srun --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores ./GIZMO ...
#    OMP_PROC_BIND/OMP_PLACES are honored only by OpenMP-enabled binaries. Without
#    a per-task cpuset each rank's libgomp independently sees the whole node and
#    pins its threads to the same first N cores, so only N cores of the node do any
#    work while they are R-way oversubscribed. This cost us a factor of 10-49x and
#    is completely silent -- pure-MPI builds are immune, so it masquerades as
#    "OpenMP is slow". Always dump the placement and check it:
#        srun --cpu-bind=cores --label grep Cpus_allowed_list /proc/self/status
#    Every rank must report a DISTINCT cpu list.
#
# 4. SCALE MaxMemSize WITH RANK COUNT. It is per-MPI-process, so a value tuned for
#    128 ranks starves an 8-rank run of the same problem. Budget ~75% of node RAM
#    divided by ranks-per-node.
#
# 5. COMPILERS. Spread is small (~8% end to end): intel-oneapi 2025 was fastest on
#    all three architectures, aocc/5.0 a close second, gcc/13-14 ~5-8% behind.
#    Load a compiler and point the MPI wrappers at it:
#        module load modules gcc/14.2.0 openmpi gsl hdf5/mpi-1.12.3
#        export OMPI_CC=gcc   OMPI_CXX=g++         # gcc
#        export OMPI_CC=clang OMPI_CXX=clang++     # aocc/5.0.0
#        export OMPI_CC=icx   OMPI_CXX=icpx        # intel-oneapi-compilers/2025.0.4
#    NOTE gcc/13.2.0 only resolves under modules/2.3-20240529; load that explicitly
#    or the build and the run will link against different GSL and fail at startup.
#    NOTE icpx at -O2 and above miscompiled the H2 rotational partition sum into an
#    infinite loop (fixed in eos/hydrogen_molecule.cc). If you use the Intel
#    compiler, sanity-check that a run actually advances past the first few steps.
#
# 6. EXTRA FLAGS. Append with OPT_EXTRA, e.g.
#        make SYSTYPE='"RUSTY_GENOA"' OPT_EXTRA="-flto"
#    Later flags win over earlier ones, so this also un-sets defaults:
#        OPT_EXTRA="-O2"                  # drop to -O2
#        OPT_EXTRA="-fno-fast-math"       # disable fast-math entirely
#        OPT_EXTRA="-fno-finite-math-only" # keep fast-math but restore NaN/Inf semantics
#        OPT_EXTRA="-mprefer-vector-width=256"  # avoid AVX-512 downclocking
#================================================================================

#----------------------------
# Rusty AMD Rome (EPYC, Zen 2) -- 128 cores/node, 1 TB. Run: --constraint=rome, 128x1.
ifeq ($(SYSTYPE),"RUSTY_ROME")
CC       =   mpicc
CXX      =   mpicxx
ifeq (SOFTDOUBLEDOUBLE,$(findstring SOFTDOUBLEDOUBLE,$(OPT)))
CC       =   mpicxx
endif
FC       =   mpifort
OPTIMIZE =  -O3 -ffast-math -funroll-loops -march=znver2 -mtune=znver2 -g -Wall $(OPT_EXTRA)
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp   # remember --cpu-bind=cores on srun (see note 3 above)
endif
GSL_INCL = -I$(GSL_BASE)/include
GSL_LIBS = -L$(GSL_BASE)/lib -Xlinker -R -Xlinker $(GSL_BASE) -lgsl -lgslcblas
FFTW3_BASE= /mnt/sw/nix/store/bjzkf3pwcw0gy54db19kd4rl0xdiq98s-fftw-3.3.10/.
FFTW_INCL= -I$(FFTW3_BASE)/include
FFTW_LIBS= -L$(FFTW3_BASE)/lib -Xlinker -R -Xlinker $(FFTW3_BASE)/lib
MPICHLIB =
HDF5INCL = -I$(HDF5_BASE)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_BASE)/lib -Xlinker -R -Xlinker $(HDF5_BASE)/lib -lhdf5 -lz
endif


#----------------------------
# Rusty AMD Genoa (EPYC, Zen 4) -- 96 cores/node, 1.5 TB. Run: --constraint=genoa, 96x1.
# FASTEST OF THE THREE, both in absolute throughput and per core. Prefer this.
# Genoa has AVX-512; if a kernel turns out to be downclock-limited, compare
# OPT_EXTRA="-mprefer-vector-width=256".
ifeq ($(SYSTYPE),"RUSTY_GENOA")
CC       =   mpicc
CXX      =   mpicxx
ifeq (SOFTDOUBLEDOUBLE,$(findstring SOFTDOUBLEDOUBLE,$(OPT)))
CC       =   mpicxx
endif
FC       =   mpifort
OPTIMIZE =  -O3 -ffast-math -funroll-loops -march=znver4 -mtune=znver4 -g -Wall $(OPT_EXTRA)
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp   # remember --cpu-bind=cores on srun (see note 3 above)
endif
GSL_INCL = -I$(GSL_BASE)/include
GSL_LIBS = -L$(GSL_BASE)/lib -Xlinker -R -Xlinker $(GSL_BASE) -lgsl -lgslcblas
FFTW3_BASE= /mnt/sw/nix/store/bjzkf3pwcw0gy54db19kd4rl0xdiq98s-fftw-3.3.10/.
FFTW_INCL= -I$(FFTW3_BASE)/include
FFTW_LIBS= -L$(FFTW3_BASE)/lib -Xlinker -R -Xlinker $(FFTW3_BASE)/lib
MPICHLIB =
HDF5INCL = -I$(HDF5_BASE)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_BASE)/lib -Xlinker -R -Xlinker $(HDF5_BASE)/lib -lhdf5 -lz
endif


#----------------------------
# Rusty Intel Ice Lake -- 64 cores/node, 1 TB. Run: --constraint='icelake&cpu', 64x1.
# NB use 'icelake&cpu': the bare 'icelake' feature also matches the A100/H100 GPU
# nodes, and a CPU-only job should not tie those up.
ifeq ($(SYSTYPE),"RUSTY_ICELAKE")
CC       =   mpicc
CXX      =   mpicxx
ifeq (SOFTDOUBLEDOUBLE,$(findstring SOFTDOUBLEDOUBLE,$(OPT)))
CC       =   mpicxx
endif
FC       =   mpifort
OPTIMIZE =  -O3 -ffast-math -funroll-loops -march=icelake-server -mtune=icelake-server -g -Wall $(OPT_EXTRA)
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp   # remember --cpu-bind=cores on srun (see note 3 above)
endif
GSL_INCL = -I$(GSL_BASE)/include
GSL_LIBS = -L$(GSL_BASE)/lib -Xlinker -R -Xlinker $(GSL_BASE) -lgsl -lgslcblas
FFTW3_BASE= /mnt/sw/nix/store/bjzkf3pwcw0gy54db19kd4rl0xdiq98s-fftw-3.3.10/.
FFTW_INCL= -I$(FFTW3_BASE)/include
FFTW_LIBS= -L$(FFTW3_BASE)/lib -Xlinker -R -Xlinker $(FFTW3_BASE)/lib
MPICHLIB =
HDF5INCL = -I$(HDF5_BASE)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_BASE)/lib -Xlinker -R -Xlinker $(HDF5_BASE)/lib -lhdf5 -lz
endif


#----------------------------
# PSMN (ENS Lyon) - Debian 13, e5-2667v4 nodes
# Compiler: system OpenMPI 5.0.7 (Debian); libs: EasyBuild gompi-2025a toolchain
ifeq ($(SYSTYPE),"PSMN")
CC       =  mpicc
CXX      =  mpicxx
FC       =  mpifort
OPTIMIZE = -O2 -g -Wall -funroll-loops -finline-functions
ifeq (OPENMP,$(findstring OPENMP,$(CONFIGVARS)))
OPTIMIZE += -fopenmp
endif
GSL_INCL = -I/usr/include
GSL_LIBS = -L/usr/lib/x86_64-linux-gnu -Wl,-rpath,/usr/lib/x86_64-linux-gnu -lgsl -lgslcblas
FFTW_BASE= /applis/PSMN/debian13/E5/software/FFTW.MPI/3.3.10-gompi-2025a
FFTW_INCL= -I$(FFTW_BASE)/include
FFTW_LIBS= -L$(FFTW_BASE)/lib -Wl,-rpath,$(FFTW_BASE)/lib
HDF5_BASE= /applis/PSMN/debian13/E5/software/HDF5/1.14.6-gompi-2025a
HDF5INCL = -I$(HDF5_BASE)/include -DH5_USE_16_API
HDF5LIB  = -L$(HDF5_BASE)/lib -Wl,-rpath,$(HDF5_BASE)/lib -lhdf5 -lz
MPICHLIB =
OPT     += -DDISABLE_ALIGNED_ALLOC
endif


#----------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------


#
# different code groups that need to be compiled. the groupings below are
# arbitrary (they will all be added to OBJS and compiled, and if they are
# un-used it should be through use of macro flags in the source code). But
# they are grouped below for the sake of clarity when adding/removing code
# blocks in the future
#
CORE_OBJS =	core/main.o core/accel.o core/timestep.o core/init.o file_io/restart.o file_io/io.o \
			core/predict.o declarations/global.o core/begrun.o core/run.o declarations/allvars.o \
			file_io/read_ic.o domain/domain.o core/driftfac.o core/kicks.o mesh/ngb.o \
			compile_time_info.o mesh/merge_split.o \
			core/transport_subcycle.o core/energy_step_trace.o

SYSTEM_OBJS =   system/system.o \
				system/allocate.o \
				system/mymalloc.o \
				system/parallel_sort.o \
                system/peano.o \
                system/parallel_sort_special.o \
                system/mpi_util.o \
                system/pinning.o

GRAVITY_OBJS  = gravity/forcetree.o \
                gravity/ewald_xy.o \
                gravity/forcetree_update.o \
                gravity/gravtree.o \
				gravity/cosmology.o \
				gravity/potential.o \
				gravity/pm_periodic.o \
                gravity/pm_nonperiodic.o \
                gravity/longrange.o \
                gravity/ags_rkern.o \
                gravity/star_direct_gravity.o

HYDRO_OBJS = 	hydro/hydro_toplevel.o \
				hydro/pair_flux_exchange.o \
				hydro/density.o \
				hydro/gradients.o \
				hydro/mg_gradient_correction.o \
				turb/dynamic_diffusion.o \
				turb/dynamic_diffusion_velocities.o \
				turb/turb_driving.o \
				turb/turb_powerspectra.o

EOSCOOL_OBJS =  cooling/cooling.o \
				cooling/grackle.o \
				cooling/simple_chemistry.o \
				eos/eos.o \
				eos/hydrogen_molecule.o \
				eos/cosmic_ray_fluid/cosmic_ray_alfven.o \
				eos/cosmic_ray_fluid/cosmic_ray_utilities.o \
				solids/elastic_physics.o \
				solids/grain_physics.o \
				solids/ism_dust_chemistry.o

STARFORM_OBJS = galaxy_sf/sfr_eff.o \
                galaxy_sf/stellar_evolution.o \
                galaxy_sf/mechanical_fb.o \
                galaxy_sf/thermal_fb.o \
                galaxy_sf/radfb_local.o \
                galaxy_sf/dm_dispersion_rkern.o

SINK_OBJS = sinks/sink.o \
            sinks/sink_util.o \
            sinks/sink_environment.o \
            sinks/sink_feed.o \
            sinks/sink_swallow_and_kick.o \
            sinks/sink_ledger.o

RHD_OBJS =  radiation/rt_utilities.o \
			radiation/rt_CGmethod.o \
			radiation/rt_source_injection.o \
			radiation/rt_chem.o \
			radiation/rt_dust_opacity.o 

FOF_OBJS =	structure/fof.o \
			structure/hbt/hbt_key_mpi.o \
			structure/hbt/hbt_catalogue.o \
			structure/hbt/hbt_catalogue_mpi.o \
			structure/hbt/hbt_subfind.o \
			structure/subcluster/subcluster_gizmo.o \
			structure/subcloud/subcloud_gizmo.o \
			structure/subfind/subfind.o \
			structure/subfind/subfind_vars.o \
			structure/subfind/subfind_collective.o \
			structure/subfind/subfind_serial.o \
			structure/subfind/subfind_so.o \
			structure/subfind/subfind_cont.o \
			structure/subfind/subfind_distribute.o \
			structure/subfind/subfind_findlinkngb.o \
			structure/subfind/subfind_nearesttwo.o \
			structure/subfind/subfind_loctree.o \
			structure/subfind/subfind_potential.o \
			structure/subfind/subfind_density.o \
			structure/twopoint.o \
			structure/lineofsight.o

MISC_OBJS = sidm/cbe_integrator.o \
			sidm/dm_fuzzy.o \
			sidm/sidm_core.o

## hypre, for MHD_MODIFIED_GRADIENT's AMG-preconditioned solver. mg_gradient_correction.cc
## includes HYPRE.h unless MHD_MODIFIED_GRADIENT_CG_ONLY or _USE_PARDISO is set, and there is no
## hypre module on Rusty (nor one bundled with petsc), so fall back to a local build --
## scripts/build_hypre_rusty.sh makes one. Only fills in when no systype block above already set a
## path, so the homebrew prefixes stay intact. Gated on the same flags as the include: HYPRE_LIBS
## goes on every link line, and Apple ld rejects -R, so an ungated fallback breaks every macOS build.
ifeq (MHD_MODIFIED_GRADIENT,$(findstring MHD_MODIFIED_GRADIENT,$(CONFIGVARS)))
ifeq (,$(findstring MHD_MODIFIED_GRADIENT_CG_ONLY,$(CONFIGVARS))$(findstring MHD_MODIFIED_GRADIENT_USE_PARDISO,$(CONFIGVARS)))
ifeq ($(strip $(HYPRE_INCL)),)
ifeq ($(strip $(HYPRE_PATH)),)
HYPRE_PATH := $(HOME)/opt/hypre
endif
HYPRE_INCL = -I$(HYPRE_PATH)/include
HYPRE_LIBS = -L$(HYPRE_PATH)/lib -L$(HYPRE_PATH)/lib64 -Xlinker -R -Xlinker $(HYPRE_PATH)/lib -Xlinker -R -Xlinker $(HYPRE_PATH)/lib64 -lHYPRE
endif
endif
endif

## BUILD_UNOPTIMIZED (Config.sh): append -O0, which overrides the systype's level since the last -O wins.
## Unoptimized codegen keeps loop variables in memory, so OpenMP data-sharing bugs that register
## promotion hides at -O1 and above become visible.
ifeq (BUILD_UNOPTIMIZED,$(findstring BUILD_UNOPTIMIZED,$(CONFIGVARS)))
OPTIMIZE += -O0
endif

## name of executable and optimizations
EXEC   = GIZMO
OPTIONS = $(OPTIMIZE) $(OPT)

.DEFAULT_GOAL := $(EXEC)

ifeq (JACO,$(findstring JACO,$(CONFIGVARS)))
JACO_MODEL := $(strip $(shell grep '^\#define JACO' GIZMO_config.h | awk '{print $$3}'))
ifeq ($(JACO_MODEL),)
JACO_MODEL := wind_comparison
endif
JACO_GENERATED = cooling/jaco_eos.cc cooling/microphysics_func_jac.cc cooling/microphysics_func_jac.h cooling/jaco_interp.h
EOSCOOL_OBJS += cooling/jaco.o cooling/jaco_eos.o cooling/microphysics_func_jac.o
endif

## combine all the objects above
OBJS  = $(CORE_OBJS) $(SYSTEM_OBJS) $(GRAVITY_OBJS) $(HYDRO_OBJS) \
		$(EOSCOOL_OBJS) $(STARFORM_OBJS) $(SINK_OBJS) $(RHD_OBJS) \
		$(FOF_OBJS) $(MISC_OBJS)

## fortran recompiler block
FOPTIONS = $(OPTIMIZE) $(FOPT)
FOBJS =

## include files needed at compile time for the above objects
INCL    += 	declarations/allvars.h \
			core/proto.h \
			gravity/forcetree.h \
			gravity/myfftw3.h \
			domain/domain.h \
			system/myqsort.h \
			mesh/kernel.h \
			eos/eos.h \
			sinks/sink.h \
			structure/fof.h \
			structure/hbt/hbt_key.h \
			structure/hbt/hbt_key_mpi.h \
			structure/hbt/hbt_catalogue.h \
			structure/hbt/hbt_catalogue_core.h \
			structure/hbt/hbt_catalogue_mpi.h \
			structure/hbt/hbt_unbind_core.h \
			structure/hbt/hbt_kernel_gizmo.h \
			structure/hbt/hbt_history_core.h \
			structure/hbt/hbt_tree_potential.h \
			structure/hbt/hbt_group_core.h \
			structure/subcluster/subcluster_core.h \
			structure/subcluster/subcluster_search.h \
			structure/subcluster/subcluster_track.h \
			structure/subcluster/subcluster_io.h \
			structure/subcluster/subcluster_gizmo.h \
			structure/subcloud/subcloud_core.h \
			structure/subcloud/subcloud_track.h \
			structure/subcloud/subcloud_io.h \
			structure/subcloud/subcloud_run.h \
			structure/subcloud/subcloud_gizmo.h \
			galaxy_sf/baryon_cycle.h \
			structure/subfind/subfind.h \
			cooling/cooling.h \
			Makefile

ifeq (JACO,$(findstring JACO,$(CONFIGVARS)))
INCL += cooling/microphysics_func_jac.h cooling/jaco_interp.h
JACO_PYTHON ?= python3
$(JACO_GENERATED): $(CONFIG)
	$(JACO_PYTHON) -m jaco.codegen.gizmo.gizmo $(JACO_MODEL) --language c --ext .cc --output-dir cooling
endif


## now we add special cases dependent on compiler flags. normally we would
##  include the files always, and simply use the in-file compiler variables
##  to determine whether certain code is compiled [this allows us to take
##  advantage of compiler logic, and makes it easier for the user to
##  always specify what they want]. However special cases can arise, if e.g.
##  there are certain special libraries needed, or external compilers, for
##  certain features

# helmholtz eos routines need special treatment here because they are written
#  in fortran and call the additional fortran compilers and linkers. these could
#  be written to always compile and just be ignored, but then the large majority
#  of cases that -don't- need the fortran linker would always have to go
#  through these additional compilation options and steps (and this 
#  can cause additional problems on some machines). so we sandbox it here.
ifeq (EOS_HELMHOLTZ,$(findstring EOS_HELMHOLTZ,$(CONFIGVARS)))
OBJS    += eos/eos_interface.o
INCL    += eos/helmholtz/helm_wrap.h
FOBJS   += eos/helmholtz/helm_impl.o eos/helmholtz/helm_wrap.o
FINCL   += eos/helmholtz/helm_const.dek eos/helmholtz/helm_implno.dek eos/helmholtz/helm_table_storage.dek eos/helmholtz/helm_vector_eos.dek
endif

ifeq (EOS_ANEOS,$(findstring EOS_ANEOS,$(CONFIGVARS)))
OBJS    += eos/aneos.o
INCL    += eos/aneos.h
endif

# chimes files are treated as special for now because they require special external libraries (e.g. sundials) that are otherwise not
#   used anywhere else in the code, and have not had their macro logic cleaned up to allow appropriate compilation without chimes flags enabled
ifeq (CHIMES,$(findstring CHIMES,$(CONFIGVARS)))
OBJS    += cooling/chimes/chimes.o cooling/chimes/chimes_cooling.o cooling/chimes/init_chimes.o cooling/chimes/rate_equations.o cooling/chimes/update_rates.o
INCL    += cooling/chimes/chimes_interpol.h cooling/chimes/chimes_proto.h cooling/chimes/chimes_vars.h
endif

# sgchem non-equilibrium chemistry: C++ backend by default (no .F files); SGCHEM_FORTRAN selects the legacy Fortran backend
ifneq (,$(findstring SGCHEM_CXX,$(CONFIGVARS)))
$(error C++ is now the default; drop SGCHEM_CXX (use SGCHEM_FORTRAN for the legacy backend))
endif
ifeq (SGCHEM,$(findstring SGCHEM,$(CONFIGVARS)))
OBJS    += cooling/sgchem/sgchem.o cooling/sgchem/chem_interface.o
INCL    += cooling/sgchem/chem_interface.h
ifeq (SGCHEM_FORTRAN,$(findstring SGCHEM_FORTRAN,$(CONFIGVARS)))
FOBJS   += cooling/sgchem/coolinmo.o cooling/sgchem/cheminmo.o cooling/sgchem/spline.o cooling/sgchem/cool_func.o cooling/sgchem/photoinit_ism.o \
           cooling/sgchem/dvode.o cooling/sgchem/evolve_abundances.o cooling/sgchem/rate_eq_simple.o cooling/sgchem/rate_eq_ulli.o \
           cooling/sgchem/rate_eq_mol.o cooling/sgchem/rate_eq_nl99.o cooling/sgchem/rate_eq_gong17.o \
           cooling/sgchem/jac.o cooling/sgchem/cool_util.o \
           cooling/sgchem/const_rates.o cooling/sgchem/validate_rates.o cooling/sgchem/calc_photo.o cooling/sgchem/calc_temp.o \
           cooling/sgchem/compute_gamma.o cooling/sgchem/wss_z_collis.o
endif

# C++/CVODE chemistry backend (cooling/sgchem/cxx/): the SGCHEM default.
# Init, tables and solve are C++; no .F object and no Fortran runtime is linked.
# With SGCHEM_FORTRAN the Fortran DVODE path above is built instead.
#
# SUNDIALS: point SUNDIALS_DIR at a local static build (CVODE >= 6.x).  Build it
# once with:
#   cmake -DCMAKE_INSTALL_PREFIX=<prefix> -DBUILD_SHARED_LIBS=OFF \
#         -DEXAMPLES_ENABLE_C=OFF <sundials-src> && make install
# Default below is a stable copy (headers + the 6 static libs) of the tree
# built for the Gate-2 benchmark (SUNDIALS 6.7.0, gcc; original build tree:
# /orion/ptmp/uli/orion/fb_tests/_sgchem_cxx_build/sundials/).
ifneq (SGCHEM_FORTRAN,$(findstring SGCHEM_FORTRAN,$(CONFIGVARS)))
SUNDIALS_DIR ?= $(firstword $(wildcard $(or $(STELLA_DEPS_PREFIX),$(HOME)/.stella-deps)/sundials-* /orion/ptmp/uli/orion/fb_tests/_sundials/install))
ifeq ($(strip $(SUNDIALS_DIR)),)
$(error SGCHEM C++ backend requires SUNDIALS (CVODE >= 6.x): set SUNDIALS_DIR or install under ~/.stella-deps/sundials-*)
endif
SUNDIALS_LIBDIR := $(firstword $(wildcard $(SUNDIALS_DIR)/lib64 $(SUNDIALS_DIR)/lib))
SUNDIALS_INCL = -I$(SUNDIALS_DIR)/include
SUNDIALS_LIBS = -L$(SUNDIALS_LIBDIR) -lsundials_cvode -lsundials_nvecserial \
                -lsundials_sunmatrixdense -lsundials_sunlinsoldense \
                -lsundials_sunnonlinsolnewton -lsundials_generic
# These are kept OUT of $(OBJS) and given their own recipe below: SUNDIALS'
# sundials_context.hpp uses std::make_unique, so they need -std=c++14, while
# most SYSTYPE blocks pin the rest of GIZMO to -std=c++11.  Compiling only
# these files at c++14 avoids silently changing the standard for the whole
# build (c++14 is appended after the SYSTYPE -std, and the last -std wins).
# Wildcarded on purpose: cooling/sgchem/cxx/ is under active development
# (Gate 3 is porting the leaf kernels), so a hand-maintained list goes stale and
# fails at LINK time with undefined cxx_* references rather than at parse time.
# chem_backend_fortran.cc / chem_backend_c_api.cc bind the Fortran COMMONs: golden harness only
CHEMCXX_OBJS = $(patsubst %.cc,%.o,$(filter-out cooling/sgchem/cxx/chem_backend_fortran.cc cooling/sgchem/cxx/chem_backend_c_api.cc,$(wildcard cooling/sgchem/cxx/*.cc)))
INCL    += $(wildcard cooling/sgchem/cxx/*.h)
endif
endif

# resolved ISM star formation / feedback modules
ifeq (GALSF_RESOLVEDISM,$(findstring GALSF_RESOLVEDISM,$(CONFIGVARS)))
OBJS    += galaxy_sf/stellar_properties_resolvedism.o
OBJS    += galaxy_sf/resolvedism_fb.o
OBJS    += galaxy_sf/resolvedism_fb_thermal.o
OBJS    += galaxy_sf/resolvedism_fb_momentum.o
OBJS    += galaxy_sf/resolvedism_photoion.o
endif

# dust evolution for resolved ISM
ifeq (GALSF_RESOLVEDISM_DUST,$(findstring GALSF_RESOLVEDISM_DUST,$(CONFIGVARS)))
ifeq (EXPERIMENTAL_DUST_HU_MODEL,$(findstring EXPERIMENTAL_DUST_HU_MODEL,$(CONFIGVARS)))
OBJS    += galaxy_sf/resolvedism_dust_hu.o
else
OBJS    += galaxy_sf/resolvedism_dust.o
endif
endif

# stellar evolution tables for single-star feedback
# GALSF_RESOLVEDISM_HYBRID_DEFAULTS sets GALSF_RESOLVEDISM_STELLAR_TABLES in precompiler_logic.h
ifneq (,$(findstring GALSF_RESOLVEDISM_STELLAR_TABLES,$(CONFIGVARS))$(findstring GALSF_RESOLVEDISM_HYBRID_DEFAULTS,$(CONFIGVARS)))
OBJS    += galaxy_sf/resolvedism_stellar_tables.o
endif

# expanded IMF sampling
# GALSF_RESOLVEDISM_HYBRID_DEFAULTS sets GALSF_RESOLVEDISM_SAMPLE_IMF in precompiler_logic.h
ifneq (,$(findstring GALSF_RESOLVEDISM_SAMPLE_IMF,$(CONFIGVARS))$(findstring GALSF_RESOLVEDISM_HYBRID_DEFAULTS,$(CONFIGVARS)))
OBJS    += galaxy_sf/resolvedism_imf_sampling.o
endif
ifeq (STELLA_WRITE_STAR_BIRTH_RECORDS,$(findstring STELLA_WRITE_STAR_BIRTH_RECORDS,$(CONFIGVARS)))
OBJS    += galaxy_sf/stella_birth_records.o
endif

# Stella stellar + SGCHEM tables are an installed dependency, not built or fetched by make: install them once with
# scripts/get_stella_tables.sh (or `make stella_tables`) and give their location by StellarTablesFile / SGCHEMTablesDir.

# KETJU regularized integrator for BH and stellar dynamics.  MSTAR (ketju-integrator: the C++/Kokkos library, with its C
# interface header, GIZMO's data model) is a separate install found at KETJU_PATH, not part of this repository and never
# fetched by make (https://github.com/pfhopkins/gizmo/issues/112).  There is no pinned commit: scripts/get_stella_deps.sh
# installs the latest commit of branch $(KETJU_BRANCH) under $(STELLA_DEPS_PREFIX) (~/.stella-deps), in a directory named
# by the branch and the Kokkos install, and records the commit in ketju.stamp there (--update moves it to the newest);
# make and the run log print that commit.  Set KETJU_PATH (environment, Makefile.systype block or make line) to use another.
ifeq (KETJU_REGULARIZATION,$(findstring KETJU_REGULARIZATION,$(CONFIGVARS)))
KETJU_REPO   ?= https://github.com/Ulli1991/ketju-integrator.git
KETJU_BRANCH ?= main
KOKKOS_ROOT ?= $(error KETJU_REGULARIZATION: set KOKKOS_ROOT to a Kokkos install, e.g. make KOKKOS_ROOT=<prefix>)
KOKKOS_LIBS ?= -L$(KOKKOS_ROOT)/lib64 -L$(KOKKOS_ROOT)/lib -lkokkoscontainers -lkokkoscore -ldl -fopenmp
STELLA_DEPS_PREFIX ?= $(HOME)/.stella-deps
ifeq ($(strip $(KETJU_PATH)),)
KETJU_PATH := $(STELLA_DEPS_PREFIX)/ketju-$(KETJU_BRANCH)-kokkos-$(shell printf '%s' '$(KOKKOS_ROOT)' | cksum | cut -d' ' -f1)
endif
KETJU_OK = $(and $(wildcard $(KETJU_PATH)/include/mstar/mstar.hpp),$(wildcard $(KETJU_PATH)/include/ketju_integrator/ketju_integrator.h),$(wildcard $(KETJU_PATH)/lib/libmstar.a $(KETJU_PATH)/lib64/libmstar.a))
# the MSTAR commit of the install (ketju.stamp of scripts/get_stella_deps.sh; an install of your own has none)
KETJU_COMMIT := $(shell sed -n 's/^commit: //p' $(KETJU_PATH)/ketju.stamp 2> /dev/null | head -1)
OBJS    += galaxy_sf/ketju_coupling.o galaxy_sf/stella_star_mergers.o
ifeq ($(MAKECMDGOALS),ketju-path)
# the setup script asks make where KETJU goes and which compiler and Kokkos to build it with
ketju-path:
	@echo "KETJU_PATH='$(KETJU_PATH)'"; echo "KETJU_REPO='$(KETJU_REPO)'"; echo "KETJU_BRANCH='$(KETJU_BRANCH)'"; echo "KETJU_COMMIT='$(KETJU_COMMIT)'"
	@echo "KETJU_KOKKOS='$(KOKKOS_ROOT)'"; echo "KETJU_CXX='$(firstword $(CXX))'"; echo "KETJU_OK='$(if $(KETJU_OK),1,0)'"
else
$(if $(KETJU_OK),,$(error KETJU: no install (include/mstar/mstar.hpp, include/ketju_integrator/ketju_integrator.h, lib/libmstar.a) at KETJU_PATH=$(KETJU_PATH); run scripts/get_stella_deps.sh))
ifeq ($(MAKELEVEL),0)
$(info KETJU: MSTAR commit $(if $(KETJU_COMMIT),$(KETJU_COMMIT),unknown (no ketju.stamp)) from $(KETJU_PATH))
endif
endif
KETJU_INCL = -I$(KETJU_PATH)/include -DKETJU_MSTAR_COMMIT='"$(if $(KETJU_COMMIT),$(KETJU_COMMIT),unknown)"'
KETJU_INCL += -DSTELLA_KOKKOS_VERSION='"$(shell sed -n 's/^set(PACKAGE_VERSION "\([^"]*\)")/\1/p' $(wildcard $(KOKKOS_ROOT)/lib*/cmake/Kokkos/KokkosConfigVersion.cmake) | head -1) ($(KOKKOS_ROOT))"'
# the C++/Kokkos MSTAR library mstar::mstar; the C structs of ketju_integrator.h stay GIZMO's data model
OBJS    += galaxy_sf/ketju_mstar_kokkos.o
KETJU_LIBS = -L$(KETJU_PATH)/lib -L$(KETJU_PATH)/lib64 -lmstar $(KOKKOS_LIBS) -lstdc++
KETJU_LIB_DEP =
else
KETJU_INCL =
KETJU_LIBS =
endif

# RUMI++ collisional N-body library integrating the Type-4 stars (STARS_INTEGRATED_BY_RUMI): RUMI_LIB_DIR is an install
# (-DBUILD_RUMI_LIBRARY=ON) whose rumi-lib.mk holds the include and link flags of its Kokkos backend (OpenMP, CUDA or HIP).
# There is no pinned commit: by default RUMI_LIB_DIR is the install scripts/get_stella_deps.sh --rumi makes from the latest
# commit of branch $(RUMI_BRANCH) (with MSTAR from the latest $(KETJU_BRANCH) of ketju-integrator), named by the branch and the
# Kokkos install; rumi.stamp there records both commits, and make and the run log print the library id.
ifeq (STARS_INTEGRATED_BY_RUMI,$(findstring STARS_INTEGRATED_BY_RUMI,$(CONFIGVARS)))
RUMI_REPO   ?= https://github.com/Ulli1991/rumi-cpp.git
RUMI_BRANCH ?= main
STELLA_DEPS_PREFIX ?= $(HOME)/.stella-deps
ifeq ($(strip $(RUMI_LIB_DIR)),)
$(if $(strip $(KOKKOS_ROOT)),,$(error STARS_INTEGRATED_BY_RUMI: set RUMI_LIB_DIR, or KOKKOS_ROOT for the default install of scripts/get_stella_deps.sh --rumi))
RUMI_LIB_DIR := $(STELLA_DEPS_PREFIX)/rumi-$(RUMI_BRANCH)-kokkos-$(shell printf '%s' '$(KOKKOS_ROOT)' | cksum | cut -d' ' -f1)
endif
ifeq ($(MAKECMDGOALS),rumi-path)
rumi-path:
	@echo "RUMI_LIB_DIR='$(RUMI_LIB_DIR)'"; echo "RUMI_REPO='$(RUMI_REPO)'"; echo "RUMI_BRANCH='$(RUMI_BRANCH)'"; echo "RUMI_KOKKOS='$(KOKKOS_ROOT)'"
	@echo "RUMI_OK='$(if $(wildcard $(RUMI_LIB_DIR)/rumi-lib.mk),1,0)'"
endif
endif
ifeq (STARS_INTEGRATED_BY_RUMI,$(findstring STARS_INTEGRATED_BY_RUMI,$(CONFIGVARS)))
ifneq ($(filter-out clean rumi-path,$(MAKECMDGOALS))$(if $(MAKECMDGOALS),,all),)
$(if $(wildcard $(RUMI_LIB_DIR)/rumi-lib.mk),,$(error STARS_INTEGRATED_BY_RUMI: no RUMI++ install at RUMI_LIB_DIR=$(RUMI_LIB_DIR); run scripts/get_stella_deps.sh --rumi or set RUMI_LIB_DIR))
include $(RUMI_LIB_DIR)/rumi-lib.mk
# interface check: the installed librumi.a must embed the API version rumi_coupling.cc is written for
RUMI_LIB_ID := $(shell strings $(RUMI_LIB_DIR)/lib/librumi.a 2>/dev/null | grep -m1 '^RUMI_LIB_ID ')
RUMI_LIB_API := $(patsubst api=%,%,$(filter api=%,$(RUMI_LIB_ID)))
RUMI_COUPLING_API := $(shell sed -n 's/^\#define RUMI_COUPLING_API_VERSION *\([0-9]*\).*/\1/p' galaxy_sf/rumi_coupling.cc)
ifneq ($(RUMI_LIB_API),$(RUMI_COUPLING_API))
$(error STARS_INTEGRATED_BY_RUMI: $(RUMI_LIB_DIR)/lib/librumi.a has RUMI++ interface version '$(RUMI_LIB_API)' ($(RUMI_LIB_ID)), galaxy_sf/rumi_coupling.cc expects '$(RUMI_COUPLING_API)': rebuild RUMI++ at the matching version)
endif
$(info RUMI++ library: $(RUMI_LIB_ID))
RUMI_STAMP := $(strip $(shell sed -n 's/^\(commit\|mstar\|branch\): /\1=/p' $(RUMI_LIB_DIR)/rumi.stamp 2> /dev/null | tr '\n' ' '))
ifeq ($(MAKELEVEL),0)
$(info RUMI++ install: $(or $(RUMI_STAMP),no rumi.stamp (an install not made by scripts/get_stella_deps.sh)))
endif
RUMI_LIB_INCL += -DRUMI_LIB_ID_MK='"$(RUMI_LIB_ID)"'
RUMI_KOKKOS_LIBDIR := $(patsubst %/libkokkoscore.a,%,$(firstword $(filter %libkokkoscore.a,$(RUMI_LIB_LIBS))))
RUMI_LIB_INCL += -DSTELLA_KOKKOS_VERSION='"$(shell sed -n 's/^set(PACKAGE_VERSION "\([^"]*\)")/\1/p' $(wildcard $(RUMI_KOKKOS_LIBDIR)/cmake/Kokkos/KokkosConfigVersion.cmake) | head -1) ($(RUMI_KOKKOS_LIBDIR))"'
RUMI_LIB_INCL += -DRUMI_INSTALL_STAMP='"$(or $(RUMI_STAMP),no rumi.stamp)"'
ifeq ($(RUMI_LIB_MPI),ON)
RUMI_LIB_INCL += -DRUMI_LIB_HAS_MPI
endif
RUMI_LIB_DEP = $(RUMI_LIB_DIR)/lib/librumi.a
else
RUMI_LIB_INCL =
RUMI_LIB_LIBS =
endif
OBJS    += galaxy_sf/rumi_coupling.o galaxy_sf/stella_star_mergers.o
else
RUMI_LIB_INCL =
RUMI_LIB_LIBS =
endif

# a reinstalled RUMI++ library recompiles the coupling (it embeds the library's id) and relinks
galaxy_sf/rumi_coupling.o: $(RUMI_LIB_DEP) $(if $(RUMI_LIB_DEP),$(wildcard $(RUMI_LIB_DIR)/rumi.stamp))

# HEALPix library for the RT_USE_TREECOL_FOR_NH angular column bins
ifeq (NEED_HEALPIX,$(findstring NEED_HEALPIX,$(CONFIGVARS)))
HEALPIXINCL =
HEALPIXLIBS =
endif

# if grackle libraries are installed they must be a shared library as defined here
ifeq (COOL_GRACKLE,$(findstring COOL_GRACKLE,$(CONFIGVARS)))
OPTIONS += -DCONFIG_BFLOAT_8
GRACKLEINCL =
GRACKLELIBS = -lgrackle
else
GRACKLEINCL =
GRACKLELIBS =
endif

# linking libraries (includes machine-dependent options above)
CFLAGS = $(OPTIONS) $(GSL_INCL) $(FFTW_INCL) $(HDF5INCL) \
         $(GRACKLEINCL) $(CHIMESINCL) $(HEALPIXINCL) $(KETJU_INCL) $(RUMI_LIB_INCL) $(SUNDIALS_INCL) $(HYPRE_INCL) $(MKL_INCL)



# one annoying thing here is the FFTW libraries, since they are named differently depending on
#  whether they are compiled in different precision levels, or with different parallelization options, so we
#  have to have a big block here 'sorting them out'.
#
fftw_on_key = # default to 'off'
ifeq (PMGRID,$(findstring PMGRID, $(CONFIGVARS)))
  fftw_on_key = yes # needed for this module
endif
ifeq (TURB_DRIVING_SPECTRUMGRID,$(findstring TURB_DRIVING_SPECTRUMGRID, $(CONFIGVARS)))
  fftw_on_key = yes  # needed for this module
endif
FFTW_LIBNAMES = # default to 'off'
ifdef fftw_on_key
ifeq (DOUBLEPRECISION_FFTW,$(findstring DOUBLEPRECISION_FFTW,$(CONFIGVARS)))  # test for double precision libraries
  FFTW_LIBNAMES = -lfftw3_mpi -lfftw3 # double-precision libraries
else
  FFTW_LIBNAMES = -lfftw3f_mpi -lfftw3f # single-precision libraries
endif
endif


LIBS = $(HDF5LIB) -g $(MPICHLIB) $(GSL_LIBS) -lgsl -lgslcblas \
	   $(FFTW_LIBS) $(FFTW_LIBNAMES) -lm $(GRACKLELIBS) $(CHIMESLIBS) $(HEALPIXLIBS) $(KETJU_LIBS) $(RUMI_LIB_LIBS) $(SUNDIALS_LIBS) $(HYPRE_LIBS) $(MKL_LIBS)

FFLAGS = $(FOPTIONS) -Icooling/sgchem

# if we have Fortran objects (e.g. SGCHEM, EOS_HELMHOLTZ), link with FC; otherwise use CXX
ifneq ($(FOBJS),)
$(EXEC): $(OBJS) $(CHEMCXX_OBJS) $(FOBJS) | $(KETJU_LIB_DEP)
	$(FC) $(OPTIMIZE) $(OBJS) $(CHEMCXX_OBJS) $(FOBJS) $(LIBS) -o $(EXEC)
else
$(EXEC): $(OBJS) $(CHEMCXX_OBJS) | $(KETJU_LIB_DEP)
	$(CXX) $(OPTIMIZE) $(OBJS) $(CHEMCXX_OBJS) $(LIBS) -o $(EXEC)
endif

$(OBJS): %.o: %.cc $(INCL) $(CONFIG) compile_time_info.cc
	$(CXX) $(CFLAGS) -c $< -o $@

# SGCHEM C++ backend sources: same compiler and flags, plus -std=c++14 (SUNDIALS)
$(CHEMCXX_OBJS): %.o: %.cc $(INCL) $(CONFIG) compile_time_info.cc
	$(CXX) $(CFLAGS) -std=c++14 -I. -c $< -o $@

$(FOBJS): %.o: %.F
	$(FC) $(FOPTIONS) -I. -Icooling/sgchem -c $< -o $@

.PHONY: stella_tables
stella_tables:
	@./scripts/get_stella_tables.sh $(STELLA_TABLES_PREFIX)

# every object depends on compile_time_info.cc, so an edit to precompiler_logic.h rebuilds them all
compile_time_info.cc: $(CONFIG) declarations/precompiler_logic.h Template_Config.sh file_io/prepare-config.perl
	$(PERL) file_io/prepare-config.perl $(CONFIG)

clean:
	rm -f $(OBJS) $(CHEMCXX_OBJS) $(FOBJS) $(EXEC)
# CHEMCXX_OBJS is empty with SGCHEM_FORTRAN or without SGCHEM, so clean it explicitly:
# otherwise objects left over from a C++-backend build survive a clean
# made without it (harmless -- they are not linked -- but stale).
	rm -f cooling/sgchem/cxx/*.o *.oo *.c~ compile_time_info.cc GIZMO_config.h
	rm -f cooling/jaco_eos.cc cooling/microphysics_func_jac.cc cooling/microphysics_func_jac.h cooling/jaco_interp.h


