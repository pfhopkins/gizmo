/* Standalone MPI + Kokkos test driver for Engine 2 (ml_deploy_engine).
 * Build with -DML_NEURAL_POTENTIAL -DML_ENGINE_ENABLE_SELF_TESTS against ml_engine.o + ml_deploy_engine.o
 * on either Horizon_CPU (OpenMP Kokkos, zero cudart) or Horizon_GPU (CUDA Kokkos, GB200). */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <cstdio>

#include "ml_engine.h"
#include "ml_deploy_engine.h"
#ifdef ML_SUPERSTEP
#include "ml_superstep.h"
#endif

/* Minimal GIZMO symbol stubs for standalone unit-test builds (-DGIZMO_ML_STANDALONE_TEST). */
int ThisTask = 0;
int NTask    = 1;
void timing_breakdown_register_instance(const Kokkos::DefaultExecutionSpace &) {}
struct global_data_all_processes;
extern "C" void gizmo_register_all_device_mirror(struct global_data_all_processes *) {}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    Kokkos::initialize(argc, argv);

    ml_engine_init();
    bool ok = ml_deploy_self_test_all(MPI_COMM_WORLD);
#ifdef ML_SUPERSTEP
    if(ok) {ok = ml_superstep_self_test_all(MPI_COMM_WORLD);}
    ml_superstep_finalize();
#endif
    ml_engine_finalize();

    Kokkos::finalize();
    if(ThisTask == 0) {
        printf("TEST_ML_DEPLOY_ENGINE_EXIT=%d\n", ok ? 0 : 1);
        fflush(stdout);
    }
    MPI_Finalize();
    return ok ? 0 : 1;
}
