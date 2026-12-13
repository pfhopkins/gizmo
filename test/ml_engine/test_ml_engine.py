"""Unit & integration verification suite for the SSOT device-resident async Kokkos ML engine
(src/ml/ml_engine.{h,cc}):
  1. Exact analytic forward-mode derivatives (grad Phi and symmetric Hess Phi) + MLVectorMLP
     reverse-mode parameter gradients (both ABS and REL Huber loss) vs central FD.
  2. Exact on-device reverse-mode batched Adam convergence on a 3D non-axisymmetric triaxial
     potential + double-buffered non-blocking publication + persistent candidate warm-start.
  3. Per-slot device isolation across multiple slots.
  4. General vector/flux MLP (6D -> 4D) async training, holdout gating, and eval_dev parity.
  5. Relative-weighted Huber loss (ML_LOSS_HUBER_REL) vs absolute (ML_LOSS_HUBER_ABS) on a
     multi-decade (100x) radial force dynamic range.
  6. Priority + aging + conservative p25 duration-budgeted idle-GPU scheduler (tiny-window
     refusal, high-priority-first dispatch without starvation) and rank-asymmetric finalize.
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
        /* 1. Verify exact analytic forward-mode grad/Hess AND vector MLP param gradients vs FD */
        double g_err = 1.0, h_err = 1.0, vg_err = 1.0;
        ml_engine_self_test_autodiff(g_err, h_err);
        ml_engine_self_test_vector_autodiff(vg_err);
        printf("AUTODIFF max_grad_err=%.3e max_hess_err=%.3e vec_param_err=%.3e\n", g_err, h_err, vg_err);
        if(!(g_err < 1e-8) || !(h_err < 1e-7) || !(vg_err < 1e-8)) {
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

        /* 5. General vector/flux MLP (6D -> 4D) with non-identity normalization + eval_dev + shape-changing warm-start */
        if(local_rc == 0) {
            const int NV = 320;
            const double xm[ML_VEC_MAX_IN] = {1.5, -0.5, 2.0, 0.25, -1.0, 0.75, 0.0, 0.0};
            const double xs[ML_VEC_MAX_IN] = {2.0,  1.5, 0.8, 1.2,   2.5, 0.9,  1.0, 1.0};
            const double ym[ML_VEC_MAX_OUT] = {10.0, -5.0, 2.0, 0.5};
            const double ys[ML_VEC_MAX_OUT] = {3.0,   2.0, 4.0, 1.5};
            auto raw_target = [&](const double xr[6], double yr[4]) {
                double xh[6];
                for(int d = 0; d < 6; d++) {xh[d] = (xr[d] - xm[d]) / xs[d];}
                const double yh0 = sin(xh[0] + 0.5 * xh[1]) + 0.3 * xh[2] * xh[3];
                const double yh1 = cos(xh[2] - 0.4 * xh[4]) - 0.25 * xh[0] * xh[5];
                const double yh2 = 0.6 * xh[1] * xh[4] + 0.4 * tanh(xh[3] + xh[5]);
                const double yh3 = 0.5 * (xh[0] - xh[2]) + 0.35 * xh[4] * xh[5];
                yr[0] = ys[0] * yh0 + ym[0];
                yr[1] = ys[1] * yh1 + ym[1];
                yr[2] = ys[2] * yh2 + ym[2];
                yr[3] = ys[3] * yh3 + ym[3];
            };
            std::vector<MLVectorSample> vsamps(NV);
            for(int k = 0; k < NV; k++) {
                double xr[6], yr[4];
                for(int d = 0; d < 6; d++) {
                    const double xh = 0.8 * rand_u();
                    vsamps[k].x[d] = xh;
                    xr[d] = xs[d] * xh + xm[d];
                }
                vsamps[k].x[6] = 0.0; vsamps[k].x[7] = 0.0;
                raw_target(xr, yr);
                for(int o = 0; o < 4; o++) {vsamps[k].y[o] = (yr[o] - ym[o]) / ys[o];}
                vsamps[k].weight = 1.0;
            }
            bool ok = ml_engine_submit_async_vector_train(0, 6, 4, vsamps.data(), NV, xm, xs, ym, ys,
                                                          /*n_adam_steps=*/600, /*lr=*/0.02, /*holdout_tol=*/0.15,
                                                          /*warm_start=*/false, ML_LOSS_HUBER_REL);
            ml_engine_wait_for_train();
            MLVectorMLP vmod{};
            bool valid = ok && ml_engine_get_active_vector_host(0, vmod);
            /* Evaluate eval_dev() on 64 independent unseen raw-space test points */
            double eval_num = 0.0, eval_den = 0.0;
            for(int t = 0; t < 64; t++) {
                double xr[6], yr[4], yp[4];
                for(int d = 0; d < 6; d++) {xr[d] = xm[d] + xs[d] * (0.75 * rand_u());}
                raw_target(xr, yr);
                vmod.eval_dev(xr, yp);
                double r2 = 0.0, y2 = 0.0;
                for(int o = 0; o < 4; o++) {
                    const double dr = (yp[o] - yr[o]) / ys[o];
                    const double yn = (yr[o] - ym[o]) / ys[o];
                    r2 += dr * dr; y2 += yn * yn;
                }
                eval_num += sqrt(r2); eval_den += sqrt(y2);
            }
            const double eval_dev_err = eval_num / std::max(eval_den, 1e-12);
            /* Verify shape-changing warm_start=true on same vec_slot=0 resets cleanly */
            std::vector<MLVectorSample> vs_small(64);
            for(int k = 0; k < 64; k++) {
                for(int d = 0; d < 4; d++) {vs_small[k].x[d] = 0.5 * rand_u();}
                vs_small[k].y[0] = 0.6 * vs_small[k].x[0] - 0.2 * vs_small[k].x[1];
                vs_small[k].y[1] = 0.4 * vs_small[k].x[2] + 0.3 * vs_small[k].x[3];
                vs_small[k].weight = 1.0;
            }
            const double xm2[ML_VEC_MAX_IN] = {0}, xs2[ML_VEC_MAX_IN] = {1,1,1,1,1,1,1,1};
            const double ym2[ML_VEC_MAX_OUT] = {0}, ys2[ML_VEC_MAX_OUT] = {1,1,1,1};
            bool ok_sc = ml_engine_submit_async_vector_train(0, 4, 2, vs_small.data(), 64, xm2, xs2, ym2, ys2,
                                                             /*n_adam_steps=*/120, /*lr=*/0.02, /*holdout_tol=*/0.20,
                                                             /*warm_start=*/true, ML_LOSS_HUBER_ABS);
            ml_engine_wait_for_train();
            MLVectorMLP vmod2{};
            bool valid_sc = ok_sc && ml_engine_get_active_vector_host(0, vmod2) && vmod2.d_in == 4 && vmod2.d_out == 2;
            printf("VEC_TRAIN valid=%d gen=%d holdout_rel_err=%.4f eval_dev_err=%.4f shape_chg_ok=%d\n",
                   valid ? 1 : 0, vmod.generation, vmod.holdout_rel_err, eval_dev_err, valid_sc ? 1 : 0);
            if(!valid || vmod.generation != 1 || !(vmod.holdout_rel_err < 0.12) || !(eval_dev_err < 0.12) || !valid_sc) {local_rc = 7;}
        }

        /* 6. Multi-decade radial force dynamic range: ML_LOSS_HUBER_REL vs ML_LOSS_HUBER_ABS
         * Trained on the SAME slot (identical Xavier seed) and scored on an independent held-out outer set. */
        if(local_rc == 0) {
            const int NM = 360, NT = 120;
            std::vector<MLForceSample> msamps(NM), mtest(NT);
            auto gen_radial = [&](MLForceSample &dst) {
                const double log_r = log(0.12) + (log(1.5) - log(0.12)) * (0.5 * (rand_u() + 1.0));
                const double r = exp(log_r);
                double nx = rand_u(), ny = rand_u(), nz = rand_u();
                const double nn = sqrt(nx*nx + ny*ny + nz*nz) + 1e-12;
                nx /= nn; ny /= nn; nz /= nn;
                const double ux = r * nx, uy = r * ny, uz = r * nz;
                const double inv_s3 = 1.0 / pow(r*r + 0.09, 1.5);
                dst.u[0] = ux; dst.u[1] = uy; dst.u[2] = uz;
                dst.a_target[0] = -ux * inv_s3;
                dst.a_target[1] = -uy * inv_s3;
                dst.a_target[2] = -uz * inv_s3;
                dst.weight = 1.0;
            };
            for(int k = 0; k < NM; k++) {gen_radial(msamps[k]);}
            for(int k = 0; k < NT; k++) {gen_radial(mtest[k]);}
            const double ctr_a[3] = {0.0, 0.0, 0.0};
            const double ctr_b[3] = {100.0, 0.0, 0.0}; /* far center guarantees fresh identical Xavier init on slot 3 */
            ml_engine_submit_async_train(3, msamps.data(), NM, ctr_a, vctr, a0, 1.0, 1.0,
                                         /*n_adam_steps=*/900, /*lr=*/0.02, /*holdout_tol=*/0.99,
                                         /*warm_start=*/false, ML_LOSS_HUBER_ABS);
            ml_engine_wait_for_train();
            MLNeuralPotential m_abs{}, m_rel{};
            bool ok_a = ml_engine_get_active_model_host(3, m_abs);
            ml_engine_submit_async_train(3, msamps.data(), NM, ctr_b, vctr, a0, 1.0, 1.0,
                                         /*n_adam_steps=*/900, /*lr=*/0.02, /*holdout_tol=*/0.99,
                                         /*warm_start=*/false, ML_LOSS_HUBER_REL);
            ml_engine_wait_for_train();
            bool ok_r = ml_engine_get_active_model_host(3, m_rel);
            double outer_err_abs = 0.0, outer_err_rel = 0.0;
            int n_out = 0;
            for(int k = 0; k < NT; k++) {
                const double r = sqrt(mtest[k].u[0]*mtest[k].u[0] + mtest[k].u[1]*mtest[k].u[1] + mtest[k].u[2]*mtest[k].u[2]);
                if(r < 0.8) {continue;}
                double p = 0.0, ga[3], gr[3];
                m_abs.eval_phi_grad_u(mtest[k].u, p, ga);
                m_rel.eval_phi_grad_u(mtest[k].u, p, gr);
                const double amag = sqrt(mtest[k].a_target[0]*mtest[k].a_target[0] + mtest[k].a_target[1]*mtest[k].a_target[1] + mtest[k].a_target[2]*mtest[k].a_target[2]);
                const double ea = sqrt(pow(-ga[0]-mtest[k].a_target[0],2)+pow(-ga[1]-mtest[k].a_target[1],2)+pow(-ga[2]-mtest[k].a_target[2],2)) / amag;
                const double er = sqrt(pow(-gr[0]-mtest[k].a_target[0],2)+pow(-gr[1]-mtest[k].a_target[1],2)+pow(-gr[2]-mtest[k].a_target[2],2)) / amag;
                outer_err_abs += ea;
                outer_err_rel += er;
                n_out++;
            }
            outer_err_abs /= std::max(1, n_out);
            outer_err_rel /= std::max(1, n_out);
            printf("LOSS_REL_VS_ABS ok_a=%d ok_r=%d outer_abs=%.4f outer_rel=%.4f\n",
                   ok_a ? 1 : 0, ok_r ? 1 : 0, outer_err_abs, outer_err_rel);
            if(!ok_a || !ok_r || !(outer_err_rel < outer_err_abs) || !(outer_err_rel < 0.25)) {local_rc = 8;}
        }

        /* 7. Priority + aging + conservative p25 duration-budgeted idle-GPU scheduler */
        if(local_rc == 0) {
            /* Record 5 tiny TIMESTEP windows (~0 ms) -> p25 budget must refuse dispatch */
            for(int w = 0; w < 5; w++) {
                ml_engine_idle_window_begin(ML_IDLE_PHASE_TIMESTEP);
                ml_engine_idle_window_end(ML_IDLE_PHASE_TIMESTEP);
            }
            ml_engine_enqueue_train_task(2, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                         /*n_adam_steps=*/50, /*lr=*/0.02, /*holdout_tol=*/0.99,
                                         /*warm_start=*/false, ML_LOSS_HUBER_ABS, /*priority=*/0.5);
            bool tiny_disp = ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);
            printf("BUDGET_REFUSE tiny_disp=%d\n", tiny_disp ? 1 : 0);
            if(tiny_disp) {local_rc = 9;}

            /* Enqueue a higher-priority vector task with EQUAL step count (50); verify it runs on dispatch #1
             * before the lower-priority potential task, and that both finish cleanly. */
            const int NV2 = 64;
            std::vector<MLVectorSample> vs2(NV2);
            for(int k = 0; k < NV2; k++) {
                vs2[k].x[0] = 0.5 * rand_u(); vs2[k].x[1] = 0.5 * rand_u();
                vs2[k].y[0] = 0.5 * vs2[k].x[0] - 0.3 * vs2[k].x[1];
                vs2[k].weight = 1.0;
            }
            const double xm[ML_VEC_MAX_IN] = {0}, xs[ML_VEC_MAX_IN] = {1,1,1,1,1,1,1,1};
            const double ym[ML_VEC_MAX_OUT] = {0}, ys[ML_VEC_MAX_OUT] = {1,1,1,1};
            ml_engine_enqueue_vector_task(1, 2, 1, vs2.data(), NV2, xm, xs, ym, ys,
                                          /*n_adam_steps=*/50, /*lr=*/0.03, /*holdout_tol=*/0.25,
                                          /*warm_start=*/false, ML_LOSS_HUBER_ABS, /*priority=*/4.0);
            bool vec_done = false, pot_done = false;
            int vec_done_step = -1, pot_done_step = -1;
            int n_disp = 0;
            for(int q = 1; q <= 16 && !(vec_done && pot_done); q++) {
                if(!ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_EXPLICIT)) {break;}
                n_disp++;
                ml_engine_wait_for_train();
                MLVectorMLP vm{};
                MLNeuralPotential pm{};
                if(!vec_done && ml_engine_get_active_vector_host(1, vm)) {vec_done = true; vec_done_step = q;}
                if(!pot_done && ml_engine_get_active_model_host(2, pm))  {pot_done = true; pot_done_step = q;}
            }
            printf("IDLE_SCHED disp=%d vec_done=%d(@%d) pot_done=%d(@%d)\n",
                   n_disp, vec_done ? 1 : 0, vec_done_step, pot_done ? 1 : 0, pot_done_step);
            if(!vec_done || !pot_done || vec_done_step != 1 || pot_done_step != 2) {local_rc = 10;}
        }

        /* 7b. Backend contract + pluggable optimizers (SGD_MOMENTUM & RMSPROP) + 3rd family (MLHaloSurrogate) via async idle queue */
        if(local_rc == 0) {
            bool bk_ok = ml_backend_is_available(ML_BACKEND_NATIVE_KOKKOS) &&
                        !ml_backend_is_available(ML_BACKEND_ONNX) &&
                        !ml_backend_is_available(ML_BACKEND_LIBTORCH);
            const int NV3 = 96;
            std::vector<MLVectorSample> vs3(NV3);
            for(int k = 0; k < NV3; k++) {
                vs3[k].x[0] = 0.6 * rand_u(); vs3[k].x[1] = 0.6 * rand_u();
                vs3[k].y[0] = 0.7 * vs3[k].x[0] - 0.4 * vs3[k].x[1];
                vs3[k].weight = 1.0;
            }
            const double xm[ML_VEC_MAX_IN] = {0}, xs[ML_VEC_MAX_IN] = {1,1,1,1,1,1,1,1};
            const double ym[ML_VEC_MAX_OUT] = {0}, ys[ML_VEC_MAX_OUT] = {1,1,1,1};
            ml_engine_submit_async_vector_train(2, 2, 1, vs3.data(), NV3, xm, xs, ym, ys,
                                                250, 0.05, 0.15, false, ML_LOSS_HUBER_ABS, ML_OPT_SGD_MOMENTUM);
            ml_engine_wait_for_train();
            ml_engine_submit_async_vector_train(3, 2, 1, vs3.data(), NV3, xm, xs, ym, ys,
                                                250, 0.01, 0.15, false, ML_LOSS_HUBER_ABS, ML_OPT_RMSPROP);
            ml_engine_wait_for_train();
            MLVectorMLP m_sgd{}, m_rms{};
            bool ok_sgd = ml_engine_get_active_vector_host(2, m_sgd);
            bool ok_rms = ml_engine_get_active_vector_host(3, m_rms);

            /* Async MLHaloSurrogate fit via ml_engine_enqueue_halo_task + dispatch_idle_tasks */
            const int NH = 96 + 32;
            std::vector<MLHaloSample> hs(NH);
            const double r_min = 0.2, r_max = 4.0, a_pl = 0.7;
            for(int k = 0; k < NH; k++) {
                const double r = exp(log(r_min) + (log(r_max) - log(r_min)) * (0.5 * (rand_u() + 1.0)));
                double nx = rand_u(), ny = rand_u(), nz = rand_u();
                const double nn = sqrt(nx*nx + ny*ny + nz*nz) + 1e-12;
                nx /= nn; ny /= nn; nz /= nn;
                hs[k].dx[0] = r * nx; hs[k].dx[1] = r * ny; hs[k].dx[2] = r * nz;
                const double d = r * r + a_pl * a_pl;
                hs[k].phi = -1.0 / sqrt(d);
                const double fac = 1.0 / (d * sqrt(d));
                hs[k].a[0] = -hs[k].dx[0] * fac;
                hs[k].a[1] = -hs[k].dx[1] * fac;
                hs[k].a[2] = -hs[k].dx[2] * fac;
                hs[k].weight = 1.0;
            }
            ml_engine_enqueue_halo_task(0, hs.data(), 96, 32, ctr, a0, r_min, r_max, 0.03, 0.08, 5.0);
            bool disp_h = ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_EXPLICIT);
            ml_engine_wait_for_train();
            MLHaloSurrogate hm{};
            bool ok_h = disp_h && ml_engine_get_active_halo_host(0, hm);
            int hbuf = -1;
            auto dev_h = ml_engine_get_active_halos_device(hbuf);
            auto h_dev_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dev_h);
            bool ok_h_dev = (h_dev_h(0).valid == 1 && h_dev_h(0).generation == 1);
            printf("EXT_ENGINE bk=%d sgd=%d(%.4f) rms=%d(%.4f) halo=%d(a_med=%.5f,dev=%d)\n",
                   bk_ok ? 1 : 0, ok_sgd ? 1 : 0, m_sgd.holdout_rel_err,
                   ok_rms ? 1 : 0, m_rms.holdout_rel_err,
                   ok_h ? 1 : 0, hm.holdout_a_med, ok_h_dev ? 1 : 0);
            if(!bk_ok || !ok_sgd || !ok_rms || !ok_h || !ok_h_dev || !(hm.holdout_a_med < 0.005)) {local_rc = 15;}
        }
    }

    /* 8. Cross-rank broadcast install + non-owner readback + rank-asymmetric finalize */
    MLNeuralPotential bcast_m{};
    if(ThisTask == 0 && local_rc == 0) {
        if(!ml_engine_get_active_model_host(2, bcast_m)) {local_rc = 11;}
    }
    MPI_Bcast(&bcast_m, (int)sizeof(MLNeuralPotential), MPI_BYTE, 0, MPI_COMM_WORLD);
    if(ThisTask != 0) {
        ml_engine_install_broadcast_model(2, bcast_m);
        MLNeuralPotential chk{};
        bool ok_r = ml_engine_get_active_model_host(2, chk);
        if(!ok_r || chk.generation != bcast_m.generation || fabs(chk.holdout_rel_err - bcast_m.holdout_rel_err) > 1e-12) {
            local_rc = 12;
        } else {
            printf("RANK_SYNC rank=%d gen=%d ok=1\n", ThisTask, chk.generation);
        }
    }

    /* 9. Restart serialization round-trip (rank 0 saves GML2 with all 3 families -> rank 1 loads + parity) */
    const char *ckpt_path = "ml_engine_state.bin";
    double ref_pred_p[3] = {0,0,0};
    double ref_pred_v[2] = {0,0};
    double ref_pred_h[3] = {0,0,0};
    const double test_u[3] = {0.25, -0.35, 0.15};
    const double test_x[4] = {0.3, -0.2, 0.1, -0.4};
    const double test_hx[3] = {0.6, -0.5, 0.4};
    if(ThisTask == 0 && local_rc == 0) {
        MLNeuralPotential mp0{};
        MLVectorMLP mv0{};
        MLHaloSurrogate mh0{};
        if(ml_engine_get_active_model_host(0, mp0) && ml_engine_get_active_vector_host(0, mv0) &&
           ml_engine_get_active_halo_host(0, mh0)) {
            double phi_tmp = 0.0, T_tmp[3][3];
            mp0.eval_phi_grad_u(test_u, phi_tmp, ref_pred_p);
            mv0.eval_dev(test_x, ref_pred_v);
            mh0.eval_phi_a_T_dev(test_hx, phi_tmp, ref_pred_h, T_tmp);
        }
        FILE *fd = fopen(ckpt_path, "wb");
        bool ok_s = fd && ml_engine_save_state(fd);
        if(fd) {fclose(fd);}
        if(!ok_s) {local_rc = 13;}
    }
    MPI_Bcast(ref_pred_p, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(ref_pred_v, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(ref_pred_h, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    if(ThisTask != 0 && local_rc == 0) {
        FILE *fd = fopen(ckpt_path, "rb");
        bool ok_l = fd && ml_engine_load_state(fd);
        if(fd) {fclose(fd);}
        MLNeuralPotential rp{};
        MLVectorMLP rv{};
        MLHaloSurrogate rh{};
        bool has_p = ok_l && ml_engine_get_active_model_host(0, rp);
        bool has_v = ok_l && ml_engine_get_active_vector_host(0, rv);
        bool has_h = ok_l && ml_engine_get_active_halo_host(0, rh);
        /* Verify host AND device published predictions match rank 0 bit-for-bit across all 3 families (Codex P2-1) */
        double gp[3] = {0,0,0}, gd[3] = {0,0,0}, yv[2] = {0,0}, yvd[2] = {0,0}, ah[3] = {0,0,0}, ahd[3] = {0,0,0};
        double phi_tmp = 0.0, T_tmp[3][3];
        if(has_p) {rp.eval_phi_grad_u(test_u, phi_tmp, gp);}
        if(has_v) {rv.eval_dev(test_x, yv);}
        if(has_h) {rh.eval_phi_a_T_dev(test_hx, phi_tmp, ah, T_tmp);}
        int abuf_r = -1;
        auto h_pub_r  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ml_engine_get_active_models_device(abuf_r));
        auto h_vpub_r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ml_engine_get_active_vectors_device(abuf_r));
        auto h_hpub_r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ml_engine_get_active_halos_device(abuf_r));
        if(h_pub_r(0).valid)  {h_pub_r(0).eval_phi_grad_u(test_u, phi_tmp, gd);}
        if(h_vpub_r(0).valid) {h_vpub_r(0).eval_dev(test_x, yvd);}
        if(h_hpub_r(0).valid) {h_hpub_r(0).eval_phi_a_T_dev(test_hx, phi_tmp, ahd, T_tmp);}
        const double pred_err = fabs(gp[0]-ref_pred_p[0]) + fabs(gp[1]-ref_pred_p[1]) + fabs(gp[2]-ref_pred_p[2])
                              + fabs(gd[0]-ref_pred_p[0]) + fabs(gd[1]-ref_pred_p[1]) + fabs(gd[2]-ref_pred_p[2])
                              + fabs(yv[0]-ref_pred_v[0]) + fabs(yv[1]-ref_pred_v[1])
                              + fabs(yvd[0]-ref_pred_v[0]) + fabs(yvd[1]-ref_pred_v[1])
                              + fabs(ah[0]-ref_pred_h[0]) + fabs(ah[1]-ref_pred_h[1]) + fabs(ah[2]-ref_pred_h[2])
                              + fabs(ahd[0]-ref_pred_h[0]) + fabs(ahd[1]-ref_pred_h[1]) + fabs(ahd[2]-ref_pred_h[2]);

        /* Verify 1-byte corruption is rejected fail-closed AND preserves prior loaded state */
        FILE *fc = fopen(ckpt_path, "r+b");
        bool corrupt_rejected = false;
        if(fc) {
            fseek(fc, 32, SEEK_SET);
            int b = fgetc(fc);
            if(b != EOF) {
                fseek(fc, 32, SEEK_SET);
                fputc(b ^ 0xFF, fc);
            }
            fclose(fc);
            FILE *fr = fopen(ckpt_path, "rb");
            corrupt_rejected = (fr != nullptr) && !ml_engine_load_state(fr);
            if(fr) {fclose(fr);}
        }
        MLNeuralPotential rp_after{};
        bool state_preserved = ml_engine_get_active_model_host(0, rp_after) && rp_after.generation == rp.generation;
        double f_ms = 0.0, s_ms = 0.0;
        ml_engine_get_cost_model_ms(f_ms, s_ms);
        printf("RESTART_IO ok_l=%d has_p=%d(gen=%d) has_v=%d(d=%dx%d) has_h=%d pred_err=%.2e corrupt_rej=%d preserved=%d cost_ms=(%.3f,%.3f)\n",
               ok_l ? 1 : 0, has_p ? 1 : 0, rp.generation, has_v ? 1 : 0, rv.d_in, rv.d_out, has_h ? 1 : 0,
               pred_err, corrupt_rejected ? 1 : 0, state_preserved ? 1 : 0, f_ms, s_ms);
        if(!ok_l || !has_p || rp.generation != 2 || !has_v || rv.d_in != 4 || rv.d_out != 2 || !has_h ||
           !(pred_err < 1e-13) || !corrupt_rejected || !state_preserved) {
            local_rc = 14;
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
        assert "VEC_TRAIN valid=1 gen=1" in r_run.stdout and "shape_chg_ok=1" in r_run.stdout
        assert "LOSS_REL_VS_ABS ok_a=1 ok_r=1" in r_run.stdout
        assert "BUDGET_REFUSE tiny_disp=0" in r_run.stdout
        assert "IDLE_SCHED disp=2 vec_done=1(@1) pot_done=1(@2)" in r_run.stdout
        assert "EXT_ENGINE bk=1 sgd=1" in r_run.stdout and "rms=1" in r_run.stdout and "halo=1" in r_run.stdout
        assert "RANK_SYNC rank=1 gen=1 ok=1" in r_run.stdout
        assert "RESTART_IO ok_l=1 has_p=1(gen=2) has_v=1(d=4x2) has_h=1" in r_run.stdout
        assert "corrupt_rej=1 preserved=1" in r_run.stdout
        assert "idle_disp=" in r_run.stdout and "idle_disp=0" not in r_run.stdout
        assert "budget_skips=1" in r_run.stdout
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
