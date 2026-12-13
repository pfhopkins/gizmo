"""Unit & integration verification suite for the SSOT device-resident async Kokkos ML engine
(src/ml/ml_engine.{h,cc}):
  1. Exact analytic forward-mode derivatives (grad Phi and symmetric Hess Phi) vs central FD.
  2. Exact on-device reverse-mode batched Adam convergence on a 3D non-axisymmetric triaxial
     potential + double-buffered non-blocking publication + persistent candidate warm-start.
  3. Per-slot device isolation across multiple slots.
  4. Multi-rank (2 MPI ranks) idle-GPU task queue dispatch (`ml_engine_enqueue_train_task` +
     `ml_engine_dispatch_idle_tasks`), cross-rank broadcast install, and rank-asymmetric finalize.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

CPP_HARNESS = r"""
#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include <vector>
#include <Kokkos_Core.hpp>

/* Minimal GIZMO symbol stubs required by ml_engine.cc in standalone unit mode */
int ThisTask = 0;
int NTask = 1;
void timing_breakdown_register_instance(const Kokkos::DefaultExecutionSpace &) {}
#include "ml/ml_engine.h"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &ThisTask);
    MPI_Comm_size(MPI_COMM_WORLD, &NTask);
    Kokkos::initialize(argc, argv);

    /* Synthetic 3D non-axisymmetric triaxial Plummer + quadrupole potential samples */
    const int N = 320;
    std::vector<MLForceSample> samps(N);
    uint64_t rng = 0xDEADBEEFCAFE1234ULL;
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

    int local_rc = 0;
    if(ThisTask == 0) {
        /* 1. Verify exact analytic forward-mode grad and Hess vs central finite differences */
        double g_err = 1.0, h_err = 1.0;
        ml_engine_self_test_autodiff(g_err, h_err);
        printf("AUTODIFF max_grad_err=%.3e max_hess_err=%.3e\n", g_err, h_err);
        if(!(g_err < 1e-8) || !(h_err < 1e-7)) {
            fprintf(stderr, "FAIL: autodiff parity exceeded tolerance\n");
            local_rc = 1;
        }

        /* 2. Train on-device neural potential asynchronously on triaxial 3D field */
        if(local_rc == 0) {
            bool ok = ml_engine_submit_async_train(0, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                                   /*n_adam_steps=*/800, /*lr=*/0.02, /*holdout_tol=*/0.10,
                                                   /*warm_start=*/false);
            ml_engine_wait_for_train();
            MLNeuralPotential model{};
            bool valid = ok && ml_engine_get_active_model_host(0, model);
            printf("TRAIN valid=%d gen=%d holdout_rel_err=%.4f\n", valid ? 1 : 0, model.generation, model.holdout_rel_err);
            if(!valid || !(model.holdout_rel_err < 0.05)) {local_rc = 2;}
        }

        /* 3. Verify warm-start refinement */
        if(local_rc == 0) {
            bool ok = ml_engine_submit_async_train(0, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                                   /*n_adam_steps=*/400, /*lr=*/0.008, /*holdout_tol=*/0.10,
                                                   /*warm_start=*/true);
            ml_engine_wait_for_train();
            MLNeuralPotential model2{};
            bool valid = ok && ml_engine_get_active_model_host(0, model2);
            printf("WARM_START valid=%d gen=%d holdout_rel_err=%.4f\n", valid ? 1 : 0, model2.generation, model2.holdout_rel_err);
            if(!valid || model2.generation != 2 || !(model2.holdout_rel_err < 0.05)) {local_rc = 3;}
        }

        /* 4. Verify persistent candidate warm-start across rejected 60-step chunks + per-slot isolation */
        if(local_rc == 0) {
            bool slot1_pub = false;
            int slot1_chunks = 0;
            MLNeuralPotential model_s1{};
            for(int c = 1; c <= 12 && !slot1_pub; c++) {
                bool ok = ml_engine_submit_async_train(1, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                                       /*n_adam_steps=*/60, /*lr=*/0.02, /*holdout_tol=*/0.15,
                                                       /*warm_start=*/false);
                if(!ok) {local_rc = 4; break;}
                ml_engine_wait_for_train();
                slot1_chunks = c;
                slot1_pub = ml_engine_get_active_model_host(1, model_s1);
            }
            printf("PERSIST_CAND published=%d chunks=%d holdout_rel_err=%.4f\n",
                   slot1_pub ? 1 : 0, slot1_chunks, model_s1.holdout_rel_err);
            if(!slot1_pub || slot1_chunks < 2 || !(model_s1.holdout_rel_err <= 0.15)) {local_rc = 5;}
        }
        if(local_rc == 0) {
            int abuf = -1;
            auto dev_pub = ml_engine_get_active_models_device(abuf);
            auto h_pub = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dev_pub);
            printf("DEV_SLOTS slot0_gen=%d slot1_gen=%d\n", h_pub(0).generation, h_pub(1).generation);
            if(h_pub(0).generation != 2 || h_pub(1).generation != 1) {local_rc = 6;}
        }
    }

    /* 5. Multi-rank idle-GPU task queue dispatch + cross-rank broadcast install + asymmetric finalize */
    MLNeuralPotential bcast_m{};
    if(ThisTask == 0 && local_rc == 0) {
        ml_engine_enqueue_train_task(2, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                     /*n_adam_steps=*/600, /*lr=*/0.02, /*holdout_tol=*/0.10,
                                     /*warm_start=*/false);
        int n_disp = 0;
        bool pub2 = false;
        for(int q = 0; q < 16 && !pub2; q++) {
            const int ph = (q == 0) ? ML_IDLE_PHASE_TREEWAIT : ML_IDLE_PHASE_DOMAIN;
            if(ml_engine_dispatch_idle_tasks(ph)) {
                n_disp++;
                ml_engine_wait_for_train();
                pub2 = ml_engine_get_active_model_host(2, bcast_m);
            } else {
                break;
            }
        }
        printf("IDLE_QUEUE disp=%d pub2=%d err=%.4f\n", n_disp, pub2 ? 1 : 0, bcast_m.holdout_rel_err);
        if(n_disp < 1 || !pub2) {local_rc = 7;}
    }
    MPI_Bcast(&bcast_m, (int)sizeof(MLNeuralPotential), MPI_BYTE, 0, MPI_COMM_WORLD);
    if(ThisTask != 0) {
        ml_engine_install_broadcast_model(2, bcast_m);
        MLNeuralPotential chk{};
        bool ok_r = ml_engine_get_active_model_host(2, chk);
        if(!ok_r || chk.generation != bcast_m.generation || fabs(chk.holdout_rel_err - bcast_m.holdout_rel_err) > 1e-12) {
            local_rc = 8;
        } else {
            printf("RANK_SYNC rank=%d gen=%d ok=1\n", ThisTask, chk.generation);
        }
    }

    int global_rc = 0;
    MPI_Allreduce(&local_rc, &global_rc, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    ml_engine_finalize();
    Kokkos::finalize();
    MPI_Finalize();
    return global_rc;
}
"""


def _detect_kokkos_omp_flags():
    """Discover Kokkos and OpenMP include/lib flags portably (macOS Homebrew or Linux/HPC)."""
    flags = []
    if sys.platform == "darwin":
        omp_prefix = os.environ.get("LIBOMP_ROOT", "/opt/homebrew/opt/libomp")
        flags += ["-Xpreprocessor", "-fopenmp"]
        if os.path.isdir(f"{omp_prefix}/include"):
            flags += [f"-I{omp_prefix}/include", f"-L{omp_prefix}/lib", "-lomp"]
        kokkos_prefix = os.environ.get("KOKKOS_ROOT", "/opt/homebrew/opt/kokkos")
        if os.path.isdir(f"{kokkos_prefix}/include"):
            flags += [f"-I{kokkos_prefix}/include", f"-L{kokkos_prefix}/lib"]
    else:
        flags += ["-fopenmp"]
        kokkos_prefix = os.environ.get("KOKKOS_ROOT", "")
        if kokkos_prefix and os.path.isdir(f"{kokkos_prefix}/include"):
            flags += [f"-I{kokkos_prefix}/include", f"-L{kokkos_prefix}/lib"]
    return flags


def test_ml_engine_autodiff_and_async_training():
    """Compile and run 2-rank Kokkos unit test for src/ml/ml_engine.{h,cc} (no /tmp output)."""
    src_dir = REPO_ROOT / "src"
    run_dir = Path(tempfile.mkdtemp(prefix="_run_tmp_ml_engine_", dir=str(Path(__file__).resolve().parent)))
    try:
        driver = run_dir / "test_ml_engine_driver.cc"
        driver.write_text(CPP_HARNESS)
        exe = run_dir / "test_ml_engine_bin"

        cmd = (
            ["mpicxx", "-std=c++20", "-O3"]
            + _detect_kokkos_omp_flags()
            + [
                f"-I{src_dir}",
                "-DML_DEEP_ORBIT",
                "-DML_NEURAL_POTENTIAL",
                str(driver),
                str(src_dir / "ml" / "ml_engine.cc"),
                "-lkokkoscore", "-lkokkoscontainers", "-lm",
                "-o", str(exe),
            ]
        )
        r_build = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True)
        assert r_build.returncode == 0, f"Build failed:\n{r_build.stderr}"

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        r_run = subprocess.run(
            ["mpirun", "-np", "2", str(exe)],
            cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=60,
        )
        assert r_run.returncode == 0, f"Run failed:\n{r_run.stdout}\n{r_run.stderr}"
        print("\n" + r_run.stdout)
        assert "AUTODIFF" in r_run.stdout
        assert "TRAIN valid=1 gen=1" in r_run.stdout
        assert "WARM_START valid=1 gen=2" in r_run.stdout
        assert "PERSIST_CAND published=1" in r_run.stdout
        assert "IDLE_QUEUE disp=" in r_run.stdout and "pub2=1" in r_run.stdout
        assert "RANK_SYNC rank=1 gen=1 ok=1" in r_run.stdout
        assert "idle_disp=" in r_run.stdout and "idle_disp=0" not in r_run.stdout
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
