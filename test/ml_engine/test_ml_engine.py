"""Unit & integration verification suite for the SSOT device-resident async Kokkos ML engine
(src/ml/ml_engine.{h,cc}):
  1. Exact analytic forward-mode derivatives (grad Phi and symmetric Hess Phi) vs central FD.
  2. Exact on-device reverse-mode batched Adam convergence on a 3D non-axisymmetric triaxial
     potential + double-buffered non-blocking publication + clean Kokkos finalize.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

CPP_HARNESS = r"""
#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <Kokkos_Core.hpp>

#define ML_NEURAL_POTENTIAL
#include "ml/ml_engine.h"

/* Minimal stubs for GIZMO globals used by ml_engine.cc */
int ThisTask = 0;
int NTask = 1;
void timing_breakdown_register_instance(const Kokkos::DefaultExecutionSpace &) {}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    Kokkos::initialize(argc, argv);

    /* 1. Exact analytic autodiff self-test (grad & Hess vs central finite differences) */
    double max_g_err = 0.0, max_h_err = 0.0;
    ml_engine_self_test_autodiff(max_g_err, max_h_err);
    printf("AUTODIFF max_grad_err=%.3e max_hess_err=%.3e\n", max_g_err, max_h_err);
    if(!(max_g_err < 1.0e-8) || !(max_h_err < 1.0e-6)) {
        fprintf(stderr, "FAIL: autodiff error too large\n");
        Kokkos::finalize();
        MPI_Finalize();
        return 1;
    }

    /* 2. On-device async Adam training on a 3D non-axisymmetric triaxial potential:
     *    Phi(u) = -1 / sqrt(0.25 + u_x^2 + 1.5*u_y^2 + 2.0*u_z^2) + 0.15*(u_x^2 - u_y^2)
     *    a(u) = -grad Phi(u) (exact conservative non-axisymmetric force field!). */
    ml_engine_init();
    const int N = 600;
    std::vector<MLForceSample> samps(N);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto rand_u = [&rng]() -> double {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    };
    for(int k = 0; k < N; k++) {
        const double ux = 0.9 * rand_u();
        const double uy = 0.9 * rand_u();
        const double uz = 0.9 * rand_u();
        const double q = 0.25 + ux * ux + 1.5 * uy * uy + 2.0 * uz * uz;
        const double inv_q32 = 1.0 / (q * sqrt(q));
        samps[k].u[0] = ux;
        samps[k].u[1] = uy;
        samps[k].u[2] = uz;
        samps[k].a_target[0] = -(ux * inv_q32) - 0.30 * ux;
        samps[k].a_target[1] = -(1.5 * uy * inv_q32) + 0.30 * uy;
        samps[k].a_target[2] = -(2.0 * uz * inv_q32);
        samps[k].weight = 1.0;
    }

    const double ctr[3] = {0.0, 0.0, 0.0};
    const double vctr[3] = {0.0, 0.0, 0.0};
    const double a0[3] = {0.0, 0.0, 0.0};
    bool ok = ml_engine_submit_async_train(0, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                           /*n_adam_steps=*/800, /*lr=*/0.02, /*holdout_tol=*/0.10,
                                           /*warm_start=*/false);
    if(!ok) {
        fprintf(stderr, "FAIL: submit_async_train returned false\n");
        ml_engine_finalize();
        Kokkos::finalize();
        MPI_Finalize();
        return 2;
    }
    ml_engine_wait_for_train();

    MLNeuralPotential model{};
    bool valid = ml_engine_get_active_model_host(0, model);
    printf("TRAIN valid=%d gen=%d holdout_rel_err=%.4f\n", valid ? 1 : 0, model.generation, model.holdout_rel_err);
    if(!valid || !(model.holdout_rel_err < 0.05)) {
        fprintf(stderr, "FAIL: neural potential did not converge below 5%% holdout error (got %.4f)\n",
                model.holdout_rel_err);
        ml_engine_finalize();
        Kokkos::finalize();
        MPI_Finalize();
        return 3;
    }

    /* 3. Verify warm-start refinement further tightens or preserves holdout accuracy */
    ok = ml_engine_submit_async_train(0, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                      /*n_adam_steps=*/400, /*lr=*/0.008, /*holdout_tol=*/0.10,
                                      /*warm_start=*/true);
    ml_engine_wait_for_train();
    MLNeuralPotential model2{};
    valid = ml_engine_get_active_model_host(0, model2);
    printf("WARM_START valid=%d gen=%d holdout_rel_err=%.4f\n", valid ? 1 : 0, model2.generation, model2.holdout_rel_err);
    if(!valid || model2.generation != 2 || !(model2.holdout_rel_err < 0.05)) {
        fprintf(stderr, "FAIL: warm-start refinement failed\n");
        ml_engine_finalize();
        Kokkos::finalize();
        MPI_Finalize();
        return 4;
    }

    ml_engine_finalize();
    Kokkos::finalize();
    MPI_Finalize();
    return 0;
}
"""


def test_ml_engine_autodiff_and_async_training(tmp_path):
    """Compile and run standalone Kokkos unit test for src/ml/ml_engine.{h,cc}."""
    src_dir = REPO_ROOT / "src"
    driver = tmp_path / "test_ml_engine_driver.cc"
    driver.write_text(CPP_HARNESS)
    exe = tmp_path / "test_ml_engine_bin"

    # Build directly with mpicxx + Kokkos (mirrors GIZMO's own Kokkos compile flags on macOS/Linux)
    cmd = [
        "mpicxx", "-std=c++20", "-O3",
        "-Xpreprocessor", "-fopenmp",
        "-I/opt/homebrew/opt/libomp/include",
        "-L/opt/homebrew/opt/libomp/lib", "-lomp",
        "-I/opt/homebrew/opt/kokkos/include",
        "-L/opt/homebrew/opt/kokkos/lib",
        f"-I{src_dir}",
        "-DML_NEURAL_POTENTIAL",
        str(driver),
        str(src_dir / "ml" / "ml_engine.cc"),
        "-lkokkoscore", "-lkokkoscontainers", "-lm",
        "-o", str(exe),
    ]
    r_build = subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True)
    assert r_build.returncode == 0, f"Build failed:\n{r_build.stderr}"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    r_run = subprocess.run(
        ["mpirun", "-np", "1", str(exe)],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60,
    )
    assert r_run.returncode == 0, f"Run failed:\n{r_run.stdout}\n{r_run.stderr}"
    print("\n" + r_run.stdout)
    assert "AUTODIFF" in r_run.stdout
    assert "TRAIN valid=1 gen=1" in r_run.stdout
    assert "WARM_START valid=1 gen=2" in r_run.stdout
    assert "ML_ENGINE summary: async_jobs=2 busy_skips=0 published=2 rejected=0 adam_steps=1200" in r_run.stdout
