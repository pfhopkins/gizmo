/* Mass checkpoints (OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS): at fixed places in the step (LEDGER_STEP) the mass rows are summed exactly
   (ledger_mass_rows) and rank 0 writes a line of mass_balance_steps.txt when a row changed since the previous checkpoint by more than
   1e-14 of the total mass (metal rows: of the total metal mass), when a term was not finite, at the first checkpoint and at every
   snapshot; a change happened between the checkpoint of its line and the one before. With TEST_MASS_BALANCE_LINE_AT_EVERY_CHECKPOINT
   every checkpoint writes its line. No stop poll. Call numbers count from 0 in each run, also after a restart. */
#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"  /* before allvars.h */
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
#error "OUTPUT_MASS_BALANCE_STEP_CHECKPOINTS sums the particles on the host; device builds are not supported yet"
#endif

static const char *mb_names[LEDGER_MASS_NROWS] = {"M_gas_Msun", "M_stars_Msun", "M_other_Msun",
#if LEDGER_MASS_NROWS == 5
    "MZ_gas_Msun", "MZ_stars_Msun",
#endif
};

void ledger_step_checkpoint(const char *tag, int force) /* collective: from places every rank reaches */
{
    static double last[LEDGER_MASS_NROWS], wall = 0;
    static long long calls = 0;
    static FILE *fd = NULL;
    double val[LEDGER_MASS_NROWS], d[LEDGER_MASS_NROWS], tot[2] = {0, 0}, t0 = MPI_Wtime(); long long nonfinite = 0;
    if(!ledger_mass_rows(val, &nonfinite)) {calls++; return;}
    wall += MPI_Wtime() - t0;
    int log_it = force || (calls == 0) || (nonfinite > 0);
#ifdef TEST_MASS_BALANCE_LINE_AT_EVERY_CHECKPOINT
    log_it = 1;
#endif
    for(int k = 0; k < LEDGER_MASS_NROWS; k++) {d[k] = (calls > 0) ? val[k] - last[k] : 0; tot[k >= 3] += val[k];}
    for(int k = 0; k < LEDGER_MASS_NROWS; k++) {if(fabs(d[k]) > 1.0e-14 * tot[k >= 3]) {log_it = 1;}}
    if(nonfinite > 0) {printf("mass checkpoint %s: %lld non-finite mass terms left out\n", tag, nonfinite);}
    if(log_it)
    {
        if(!fd)
        {
            char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE];
            if(snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%smass_balance_steps.txt", All.OutputDir) >= DEFAULT_PATH_BUFFERSIZE_TOUSE) {printf("ledger: output path too long for mass_balance_steps.txt\n"); endrun(78204); return;}
            if(!(fd = fopen(buf, (RestartFlag == 0) ? "w" : "a"))) {printf("ledger: cannot open '%s'\n", buf); endrun(78204); return;}
            fseek(fd, 0, SEEK_END);
            if(ftell(fd) == 0)
            {
                fprintf(fd, "# mass rows at checkpoints, their change since the previous checkpoint [Msun], non-finite terms left out, seconds rank 0 spent in checkpoints\n# call step tag time");
                for(int k = 0; k < LEDGER_MASS_NROWS; k++) {fprintf(fd, " %s", mb_names[k]);}
                for(int k = 0; k < LEDGER_MASS_NROWS; k++) {fprintf(fd, " d%s", mb_names[k]);}
                fprintf(fd, " nonfinite wall_s\n");
            }
        }
        fprintf(fd, "%lld %lld %s %.17g", calls, (long long) All.NumCurrentTiStep, tag, All.Time);
        for(int k = 0; k < LEDGER_MASS_NROWS; k++) {fprintf(fd, " %.17g", val[k]);}
        for(int k = 0; k < LEDGER_MASS_NROWS; k++) {fprintf(fd, " %+.17g", d[k]);}
        fprintf(fd, " %lld %.3e\n", nonfinite, wall); fflush(fd);
    }
    for(int k = 0; k < LEDGER_MASS_NROWS; k++) {last[k] = val[k];}
    calls++;
}
#endif
