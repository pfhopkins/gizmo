"""Unit & integration verification suite for the device-resident async Kokkos ML engine
(src/ml/ml_engine.{h,cc}):
  1. Exact analytic forward-mode derivatives (grad Phi and symmetric Hess Phi) vs central FD.
  2. Exact on-device reverse-mode batched Adam convergence on a 3D non-axisymmetric triaxial
     potential + double-buffered non-blocking publication + persistent candidate warm-start.
  3. Per-slot device isolation across multiple slots.
  4. Relative-weighted Huber loss (ML_LOSS_HUBER_REL) vs absolute (ML_LOSS_HUBER_ABS) on a
     multi-decade (100x) radial force dynamic range.
  5. Priority + aging + conservative p25 duration-budgeted idle-GPU scheduler (tiny-window
     refusal, high-priority-first dispatch without starvation), pluggable optimizers
     (SGD_MOMENTUM & RMSPROP), cross-rank sync, and checksummed restart round-trip.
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
        /* 1. Verify exact analytic forward-mode grad/Hess AND generic modular autodiff + registry vs FD */
        double g_err = 1.0, h_err = 1.0;
        ml_engine_self_test_autodiff(g_err, h_err);
        double gg_err = 1.0, gh_err = 1.0, gpg_err = 1.0, gphys_err = 1.0;
        bool gen_ok = ml_engine_self_test_generic_autodiff(gg_err, gh_err, gpg_err, gphys_err);
        /* Verify registry positive + negative (fail-closed) cases */
        ml_engine_reset_registry();
        MlOperatorSpec op_a{};
        snprintf(op_a.name, sizeof(op_a.name), "conservative_pot");
        op_a.n_slots = 16;
        op_a.arch.in_dim = 3; op_a.arch.raw_out_dim = 1;
        op_a.arch.val_target_dim = 0; op_a.arch.grad_target_dim = 3;
        op_a.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
        op_a.arch.n_layers = 3;
        op_a.arch.layers[0] = {ML_LAYER_DENSE, 3, 16, ML_ACT_TANH, 0, 0, 0, 0};
        op_a.arch.layers[1] = {ML_LAYER_RESIDUAL, 16, 16, ML_ACT_SILU, 0, 0, 0, 0};
        op_a.arch.layers[2] = {ML_LAYER_DENSE, 16, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
        op_a.loss = {ML_LOSS_HUBER_REL, 1.0, 0.1, 0.0, 1.0};
        int id_a = ml_engine_register_operator(op_a, false);
        MlOperatorSpec op_bad_val = op_a;
        snprintf(op_bad_val.name, sizeof(op_bad_val.name), "bad_val_weight");
        op_bad_val.loss.val_weight = 1.0; /* val_target_dim == 0 -> must reject */
        int id_bad1 = ml_engine_register_operator(op_bad_val, false);
        int id_dup  = ml_engine_register_operator(op_a, false); /* duplicate name -> must reject */
        MlOperatorSpec op_b{};
        snprintf(op_b.name, sizeof(op_b.name), "sym_tensor_op");
        op_b.n_slots = 16;
        op_b.arch.in_dim = 4; op_b.arch.raw_out_dim = 6; op_b.arch.val_target_dim = 6;
        op_b.arch.head_kind = ML_HEAD_SYMMETRIC_TENSOR;
        op_b.arch.n_layers = 2;
        op_b.arch.layers[0] = {ML_LAYER_DENSE, 4, 16, ML_ACT_GELU_TANH, 0, 0, 0, 0};
        op_b.arch.layers[1] = {ML_LAYER_DENSE, 16, 6, ML_ACT_LINEAR, 0, 0, 0, 0};
        op_b.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
        int id_b = ml_engine_register_operator(op_b, false);
        MlOperatorSpec op_nan = op_b;
        snprintf(op_nan.name, sizeof(op_nan.name), "nan_weight");
        op_nan.n_slots = 1;
        op_nan.loss.val_weight = NAN; /* tested BEFORE capacity is full so loss-weight validation runs */
        int id_nan = ml_engine_register_operator(op_nan, false);
        const int n_full_16 = ML_MAX_SLOTS_TOTAL / 16;
        const int rem_slots = ML_MAX_SLOTS_TOTAL % 16;
        const int n_fill_ops = n_full_16 + (rem_slots > 0 ? 1 : 0);
        bool fill_ok = (id_a == 0 && id_b == 1 && n_full_16 >= 2);
        for(int fi = 2; fi < n_full_16; fi++) {
            MlOperatorSpec op_f = op_b;
            snprintf(op_f.name, sizeof(op_f.name), "cap_fill_op_%d", fi);
            op_f.n_slots = 16;
            if(ml_engine_register_operator(op_f, false) != fi) {fill_ok = false;}
        }
        if(rem_slots > 0) {
            MlOperatorSpec op_r = op_b;
            snprintf(op_r.name, sizeof(op_r.name), "cap_fill_rem");
            op_r.n_slots = rem_slots;
            if(ml_engine_register_operator(op_r, false) != n_full_16) {fill_ok = false;}
        }
        MlOperatorSpec op_over = op_b;
        snprintf(op_over.name, sizeof(op_over.name), "slot_overflow");
        op_over.n_slots = 1; /* ML_MAX_SLOTS_TOTAL + 1 -> must reject */
        int id_over = ml_engine_register_operator(op_over, false);
        MlOperatorSpec op_intmax = op_b;
        snprintf(op_intmax.name, sizeof(op_intmax.name), "slot_intmax");
        op_intmax.n_slots = 2147483647; /* INT_MAX overflow -> must reject */
        int id_intmax = ml_engine_register_operator(op_intmax, false);
        bool reg_ok = (fill_ok && id_bad1 == -1 && id_dup == -1 &&
                       id_over == -1 && id_intmax == -1 && id_nan == -1 &&
                       ml_engine_num_operators() == n_fill_ops);
        ml_engine_reset_registry();
        printf("AUTODIFF max_grad_err=%.3e max_hess_err=%.3e\n", g_err, h_err);
        printf("GENERIC_AUTODIFF ok=%d reg=%d g=%.3e h=%.3e pg=%.3e phys=%.3e\n",
               gen_ok ? 1 : 0, reg_ok ? 1 : 0, gg_err, gh_err, gpg_err, gphys_err);
        if(!(g_err < 1e-8) || !(h_err < 1e-7) || !gen_ok || !reg_ok) {
            fprintf(stderr, "FAIL: autodiff or registry parity exceeded tolerance\n");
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

        /* 5. Multi-decade radial force dynamic range: ML_LOSS_HUBER_REL vs ML_LOSS_HUBER_ABS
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

            /* Enqueue a higher-priority potential task on slot 4 with EQUAL step count (50); verify it runs
             * on dispatch #1 before the lower-priority slot 2 task, and that both finish cleanly. */
            ml_engine_enqueue_train_task(4, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                         /*n_adam_steps=*/50, /*lr=*/0.02, /*holdout_tol=*/0.99,
                                         /*warm_start=*/false, ML_LOSS_HUBER_ABS, /*priority=*/4.0);
            bool hi_done = false, lo_done = false;
            int hi_done_step = -1, lo_done_step = -1;
            int n_disp = 0;
            for(int q = 1; q <= 16 && !(hi_done && lo_done); q++) {
                if(!ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_EXPLICIT)) {break;}
                n_disp++;
                ml_engine_wait_for_train();
                MLNeuralPotential pm_hi{}, pm_lo{};
                if(!hi_done && ml_engine_get_active_model_host(4, pm_hi)) {hi_done = true; hi_done_step = q;}
                if(!lo_done && ml_engine_get_active_model_host(2, pm_lo)) {lo_done = true; lo_done_step = q;}
            }
            printf("IDLE_SCHED disp=%d hi_done=%d(@%d) lo_done=%d(@%d)\n",
                   n_disp, hi_done ? 1 : 0, hi_done_step, lo_done ? 1 : 0, lo_done_step);
            if(!hi_done || !lo_done || hi_done_step != 1 || lo_done_step != 2) {local_rc = 10;}
        }

        /* 7b. Backend contract + pluggable optimizers (SGD_MOMENTUM & RMSPROP) on MLNeuralPotential */
        if(local_rc == 0) {
            bool bk_ok = ml_backend_is_available(ML_BACKEND_NATIVE_KOKKOS) &&
                        !ml_backend_is_available(ML_BACKEND_ONNX) &&
                        !ml_backend_is_available(ML_BACKEND_LIBTORCH);
            ml_engine_submit_async_train(5, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                         400, 0.05, 0.25, false, ML_LOSS_HUBER_ABS, ML_OPT_SGD_MOMENTUM);
            ml_engine_wait_for_train();
            ml_engine_submit_async_train(6, samps.data(), N, ctr, vctr, a0, 1.0, 1.0,
                                         400, 0.01, 0.25, false, ML_LOSS_HUBER_ABS, ML_OPT_RMSPROP);
            ml_engine_wait_for_train();
            MLNeuralPotential m_sgd{}, m_rms{};
            bool ok_sgd = ml_engine_get_active_model_host(5, m_sgd);
            bool ok_rms = ml_engine_get_active_model_host(6, m_rms);
            printf("EXT_ENGINE bk=%d sgd=%d(%.4f) rms=%d(%.4f)\n",
                   bk_ok ? 1 : 0, ok_sgd ? 1 : 0, m_sgd.holdout_rel_err,
                   ok_rms ? 1 : 0, m_rms.holdout_rel_err);
            if(!bk_ok || !ok_sgd || !ok_rms) {local_rc = 15;}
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

    /* 9. Restart serialization round-trip (rank 0 saves GML1/v2 -> rank 1 loads + parity) */
    const char *ckpt_path = "ml_engine_state.bin";
    double ref_pred_p[3] = {0,0,0};
    const double test_u[3] = {0.25, -0.35, 0.15};
    if(ThisTask == 0 && local_rc == 0) {
        MLNeuralPotential mp0{};
        if(ml_engine_get_active_model_host(0, mp0)) {
            double phi_tmp = 0.0;
            mp0.eval_phi_grad_u(test_u, phi_tmp, ref_pred_p);
        }
        FILE *fd = fopen(ckpt_path, "wb");
        bool ok_s = fd && ml_engine_save_state(fd);
        if(fd) {fclose(fd);}
        if(!ok_s) {local_rc = 13;}
    }
    MPI_Bcast(ref_pred_p, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    if(ThisTask != 0 && local_rc == 0) {
        FILE *fd = fopen(ckpt_path, "rb");
        bool ok_l = fd && ml_engine_load_state(fd);
        if(fd) {fclose(fd);}
        MLNeuralPotential rp{};
        bool has_p = ok_l && ml_engine_get_active_model_host(0, rp);
        double gp[3] = {0,0,0}, gd[3] = {0,0,0};
        double phi_tmp = 0.0;
        if(has_p) {rp.eval_phi_grad_u(test_u, phi_tmp, gp);}
        int abuf_r = -1;
        auto h_pub_r  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ml_engine_get_active_models_device(abuf_r));
        if(h_pub_r(0).valid)  {h_pub_r(0).eval_phi_grad_u(test_u, phi_tmp, gd);}
        const double pred_err = fabs(gp[0]-ref_pred_p[0]) + fabs(gp[1]-ref_pred_p[1]) + fabs(gp[2]-ref_pred_p[2])
                              + fabs(gd[0]-ref_pred_p[0]) + fabs(gd[1]-ref_pred_p[1]) + fabs(gd[2]-ref_pred_p[2]);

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
        printf("RESTART_IO ok_l=%d has_p=%d(gen=%d) pred_err=%.2e corrupt_rej=%d preserved=%d cost_ms=(%.3f,%.3f)\n",
               ok_l ? 1 : 0, has_p ? 1 : 0, rp.generation,
               pred_err, corrupt_rejected ? 1 : 0, state_preserved ? 1 : 0, f_ms, s_ms);
        if(!ok_l || !has_p || rp.generation != 2 ||
           !(pred_err < 1e-13) || !corrupt_rejected || !state_preserved) {
            local_rc = 14;
        }
    }

    /* 10. S0-05 collective data-plane, disjoint split, reader leases, & preflight self-test */
    {
        bool s05_ok = ml_engine_self_test_s05_dataplane(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("S05_DATAPLANE ok=%d\n", s05_ok ? 1 : 0);}
        if(!s05_ok && local_rc == 0) {local_rc = 17;}
    }

    /* 11. S0-06 128-task DAG runtime, anti-starvation coalescing, & contention self-test */
    {
        bool s06_ok = ml_engine_self_test_s06_dag(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("S06_DAG ok=%d\n", s06_ok ? 1 : 0);}
        if(!s06_ok && local_rc == 0) {local_rc = 18;}
    }

    /* 11b. S0-06 deliberate ~5 ms secondary-stream overrun contention trace */
    {
        double bg_ms = 0.0, scoped_ms = 0.0, global_ms = 0.0;
        bool c_ok = ml_engine_self_test_s06_contention(MPI_COMM_WORLD, &bg_ms, &scoped_ms, &global_ms);
        if(ThisTask == 0) {
            printf("S06_CONTENTION ok=%d bg_ms=%.3f scoped_fg_ms=%.3f global_fg_ms=%.3f\n",
                   c_ok ? 1 : 0, bg_ms, scoped_ms, global_ms);
        }
        if(!c_ok && local_rc == 0) {local_rc = 22;}
    }

    /* 12. S0-07 tail-aware admission gates (5 positive-failure tests) + GML2 collective restart */
    {
        bool s07_ok = ml_engine_self_test_s07_gates_and_gml2(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("S07_GATES_GML2 ok=%d\n", s07_ok ? 1 : 0);}
        if(!s07_ok && local_rc == 0) {local_rc = 19;}
    }

    /* 13. S0-08 team-tiled SMEM 2-operator end-to-end training, holdout gating, & device parity */
    {
        bool s08_ok = ml_engine_self_test_s08_team_kernels(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("S08_TEAM_KERNELS ok=%d\n", s08_ok ? 1 : 0);}
        if(!s08_ok && local_rc == 0) {local_rc = 20;}
    }

    /* 14. S0-09 built-in 3-operator end-to-end test (op0 353 params + op1 330 params + op2 compact 35 params,
     *     empty-rank gather, strict 2.0*P capacity gate, DAG train, collective publish, & MlModelLease readback) */
    {
        bool s09_ok = ml_engine_register_builtin_operators(MPI_COMM_WORLD) &&
                      ml_engine_register_builtin_operators(MPI_COMM_WORLD) &&
                      (ml_engine_num_operators() == 3) &&
                      (ml_engine_builtin_op_neural_potential() == 0) &&
                      (ml_engine_builtin_op_orbit_flow() == 1) &&
                      (ml_engine_builtin_op_neural_potential_compact() == 2);
        MlOperatorSpec sp0{}, sp1{}, sp2{};
        if(s09_ok) {
            s09_ok = ml_engine_get_operator_spec(0, sp0) &&
                     ml_engine_get_operator_spec(1, sp1) &&
                     ml_engine_get_operator_spec(2, sp2) &&
                     (sp0.arch.n_params == 353u) && (sp1.arch.n_params == 330u) && (sp2.arch.n_params == 35u) &&
                     (sp0.n_slots == 16) && (sp1.n_slots == 16) && (sp2.n_slots == 16) &&
                     ml_engine_alloc_generic_pools();
        }
        /* Verify exact zero-padded compact-potential embedding parity vs ml_eval_conservative_grad_hess */
        if(s09_ok) {
            double w_cmp[35];
            for(int p = 0; p < 35; p++) {w_cmp[p] = 0.25 * sin(0.7 * (double)(p + 1));}
            MLNeuralPotential nn_cmp{};
            if(!ml_unpack_compact_potential_to_mlp(w_cmp, 35u, 4, 3, nn_cmp.w)) {s09_ok = false;}
            else {
                const double uq[3] = {0.31, -0.42, 0.27};
                double p1 = 0.0, g1[3] = {0,0,0}, H1[3][3] = {{0}};
                double p2 = 0.0, g2[3] = {0,0,0}, H2[3][3] = {{0}};
                double ba[10 * 16], bb[10 * 16];
                nn_cmp.eval_phi_grad_hess_u(uq, p1, g1, H1);
                ml_eval_conservative_grad_hess(sp2.arch, w_cmp, nullptr, uq, p2, g2, H2, ba, bb);
                if(!std::isfinite(p1) || !std::isfinite(p2) ||
                   !std::isfinite(g1[0]) || !std::isfinite(g1[1]) || !std::isfinite(g1[2]) ||
                   !std::isfinite(g2[0]) || !std::isfinite(g2[1]) || !std::isfinite(g2[2]) ||
                   fabs(p1 - p2) > 1e-13 || fabs(g1[0] - g2[0]) > 1e-13 ||
                   fabs(g1[1] - g2[1]) > 1e-13 || fabs(g1[2] - g2[2]) > 1e-13) {s09_ok = false;}
                for(int r1 = 0; r1 < 3; r1++) {
                    for(int r2 = 0; r2 < 3; r2++) {
                        if(!std::isfinite(H1[r1][r2]) || !std::isfinite(H2[r1][r2]) ||
                           fabs(H1[r1][r2] - H2[r1][r2]) > 1e-12) {s09_ok = false;}
                    }
                }
            }
        }
        /* Exercise op1 (orbit_flow_residual, slot 0 owned by rank 0) with empty rank 1 collective gather */
        const uint64_t ep9 = ml_engine_pack_topology_epoch(1, 2);
        const int N9 = 850; /* n_train = 680 >= 2.0 * 330 = 660 */
        auto sync_s09 = [](bool ok_loc) -> bool {
            int loc_i = ok_loc ? 1 : 0, glob_i = 0;
            MPI_Allreduce(&loc_i, &glob_i, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            return glob_i != 0;
        };
        s09_ok = sync_s09(s09_ok);
        if(s09_ok) {
            if(ThisTask == 0) {
                uint64_t rng = 0x777712345678ULL;
                auto ru = [&rng]() -> double {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
                };
                std::vector<double> rec((size_t)N9 * 14);
                std::vector<uint64_t> keys((size_t)N9);
                for(int i = 0; i < N9; i++) {
                    double *r = rec.data() + (size_t)i * 14;
                    const double x0 = 0.6*ru(), x1 = 0.6*ru(), x2 = 0.6*ru();
                    const double v0 = 0.5*ru(), v1 = 0.5*ru(), v2 = 0.5*ru();
                    const double dt = 0.2 + 0.3 * (0.5 + 0.5 * ru());
                    r[0]=x0; r[1]=x1; r[2]=x2; r[3]=v0; r[4]=v1; r[5]=v2; r[6]=dt;
                    /* Smooth O(1)-normalized gravitational deflection residual */
                    r[7]  = -x0 * dt; r[8]  = -x1 * dt; r[9]  = -x2 * dt;
                    r[10] = -2.0 * x0 * dt + 0.3 * v0 * dt;
                    r[11] = -2.0 * x1 * dt + 0.3 * v1 * dt;
                    r[12] = -2.0 * x2 * dt + 0.3 * v2 * dt;
                    r[13] = 1.0;
                    keys[i] = (uint64_t)(i + 1);
                }
                s09_ok = ml_engine_stage_samples_host(1, 0, rec.data(), keys.data(), nullptr, N9, false);
            } else {
                s09_ok = ml_engine_stage_samples_host(1, 0, nullptr, nullptr, nullptr, 0, false);
            }
            s09_ok = sync_s09(s09_ok);
            MlSampleSliceMeta fm{};
            if(s09_ok) {
                s09_ok = ml_engine_gather_and_freeze_samples_raw(MPI_COMM_WORLD, 1, 0, nullptr, ep9, 33ULL, &fm) &&
                         (fm.n_train >= 660);
            }
            if(s09_ok && ThisTask == 0) {
                (void)ml_engine_release_frozen_samples_raw(1, 0, nullptr);
                MlDagRequest req{};
                req.topology_epoch = ep9; req.split_seed = 33ULL;
                req.total_steps = 500; req.quantum_steps = 250; req.priority = 2.0;
                req.meta.phi_scale = 1.0; req.meta.ood_max_norm = 4.0; req.meta.valid = 1;
                for(int d = 0; d < 7; d++) {req.meta.in_min[d] = -4.0; req.meta.in_max[d] = 4.0;}
                for(int d = 0; d < 3; d++) {req.meta.A_coord[d][d] = 1.0;}
                if(ml_engine_dag_submit(1, 0, req) == 0ULL) {s09_ok = false;}
                for(int stp = 0; stp < 5 && s09_ok; stp++) {
                    if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {s09_ok = false;}
                }
            }
            if(ml_engine_collective_publish(MPI_COMM_WORLD, ep9) != 1) {s09_ok = false;}
            /* All ranks acquire foreground lease & read back leased parameters */
            MlModelLease l1{};
            std::vector<double> hp1(330, 0.0);
            if(!ml_engine_acquire_lease(1, 0, 901ULL, l1, true) || l1.generation != 1ULL ||
               !ml_engine_copy_leased_params_host(l1, hp1.data(), 330u) ||
               !ml_engine_release_lease_raw(l1, nullptr)) {s09_ok = false;}
        }
        /* Exercise op2 (neural_potential_compact, 35 params, slot 9 owned by rank 1) with N=120 samples
         * (n_train=96 >= 2*35=70, strictly below full op0's 706 floor) through live DAG, collective
         * publish, lease readback, and embedded MLNeuralPotential parity verification. */
        const int N9c = 120;
        s09_ok = sync_s09(s09_ok);
        if(s09_ok) {
            if(ThisTask == (9 % NTask)) {
                uint64_t rng = 0x13579BDF2468ULL;
                auto ru = [&rng]() -> double {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
                };
                std::vector<double> rec((size_t)N9c * 7);
                std::vector<uint64_t> keys((size_t)N9c);
                std::vector<uint32_t> gids((size_t)N9c);
                for(int i = 0; i < N9c; i++) {
                    const double ux = 0.7 * ru(), uy = 0.7 * ru(), uz = 0.7 * ru();
                    const double dn = pow(1.0 + ux*ux + uy*uy + uz*uz, 1.5);
                    double *r = rec.data() + (size_t)i * 7;
                    r[0] = ux; r[1] = uy; r[2] = uz;
                    r[3] = -ux / dn; r[4] = -uy / dn; r[5] = -uz / dn; r[6] = 1.0;
                    keys[i] = (uint64_t)(i + 1);
                    gids[i] = (uint32_t)(i + 1);
                }
                s09_ok = ml_engine_stage_samples_host(2, 9, rec.data(), keys.data(), gids.data(), N9c, true);
            } else {
                s09_ok = ml_engine_stage_samples_host(2, 9, nullptr, nullptr, nullptr, 0, true);
            }
            s09_ok = sync_s09(s09_ok);
            MlSampleSliceMeta fmc{};
            if(s09_ok) {
                s09_ok = ml_engine_gather_and_freeze_samples_raw(MPI_COMM_WORLD, 2, 9, nullptr, ep9, 77ULL, &fmc) &&
                         (fmc.n_train >= 70 && fmc.n_train < 706);
            }
            if(s09_ok && ThisTask == (9 % NTask)) {
                (void)ml_engine_release_frozen_samples_raw(2, 9, nullptr);
                MlDagRequest reqc{};
                reqc.topology_epoch = ep9; reqc.split_seed = 77ULL;
                reqc.total_steps = 400; reqc.quantum_steps = 200; reqc.priority = 2.0;
                reqc.meta.phi_scale = 1.0; reqc.meta.ood_max_norm = 1.5; reqc.meta.valid = 1;
                for(int d = 0; d < 3; d++) {
                    reqc.meta.A_coord[d][d] = 1.0;
                    reqc.meta.in_min[d] = -1.5; reqc.meta.in_max[d] = 1.5;
                }
                if(ml_engine_dag_submit(2, 9, reqc) == 0ULL) {s09_ok = false;}
                for(int stp = 0; stp < 5 && s09_ok; stp++) {
                    if(!ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {s09_ok = false;}
                }
            }
            if(ml_engine_collective_publish(MPI_COMM_WORLD, ep9) != 1) {s09_ok = false;}
            /* Grouped boundary negative test on slot 10: 75 grouped rows (< 70 train rows after 80/20
             * split) must be rejected by the min_samples_per_param=2.0 gate (0 published models). */
            if(s09_ok) {
                const int N9b = 75;
                if(ThisTask == (10 % NTask)) {
                    uint64_t rng = 0x2468ACE13579ULL;
                    auto ru = [&rng]() -> double {
                        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                        return ((double)(rng & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
                    };
                    std::vector<double> rec((size_t)N9b * 7);
                    std::vector<uint64_t> keys((size_t)N9b);
                    std::vector<uint32_t> gids((size_t)N9b);
                    for(int i = 0; i < N9b; i++) {
                        const double ux = 0.7 * ru(), uy = 0.7 * ru(), uz = 0.7 * ru();
                        const double dn = pow(1.0 + ux*ux + uy*uy + uz*uz, 1.5);
                        double *r = rec.data() + (size_t)i * 7;
                        r[0] = ux; r[1] = uy; r[2] = uz;
                        r[3] = -ux / dn; r[4] = -uy / dn; r[5] = -uz / dn; r[6] = 1.0;
                        keys[i] = (uint64_t)(1000 + i);
                        gids[i] = (uint32_t)(1000 + i);
                    }
                    s09_ok = ml_engine_stage_samples_host(2, 10, rec.data(), keys.data(), gids.data(), N9b, true);
                } else {
                    s09_ok = ml_engine_stage_samples_host(2, 10, nullptr, nullptr, nullptr, 0, true);
                }
                s09_ok = sync_s09(s09_ok);
                MlSampleSliceMeta fmb{};
                if(s09_ok) {
                    s09_ok = ml_engine_gather_and_freeze_samples_raw(MPI_COMM_WORLD, 2, 10, nullptr, ep9, 79ULL, &fmb) &&
                             (fmb.n_train < 70);
                }
                if(s09_ok && ThisTask == (10 % NTask)) {
                    (void)ml_engine_release_frozen_samples_raw(2, 10, nullptr);
                    MlDagRequest reqb{};
                    reqb.topology_epoch = ep9; reqb.split_seed = 79ULL;
                    reqb.total_steps = 200; reqb.quantum_steps = 200; reqb.priority = 2.0;
                    reqb.meta.phi_scale = 1.0; reqb.meta.ood_max_norm = 1.5; reqb.meta.valid = 1;
                    for(int d = 0; d < 3; d++) {reqb.meta.A_coord[d][d] = 1.0; reqb.meta.in_min[d] = -1.5; reqb.meta.in_max[d] = 1.5;}
                    if(ml_engine_dag_submit(2, 10, reqb) == 0ULL) {
                        s09_ok = false;
                    } else {
                        /* 1-quantum task runs FREEZE -> TRAIN_QUANTUM -> VALIDATE (3 dispatches);
                         * capacity gate rejects before PUBLISH so subsequent dispatches return false. */
                        int n_disp = 0;
                        while(n_disp < 6 && ml_engine_dag_dispatch(ML_IDLE_PHASE_EXPLICIT, true)) {n_disp++;}
                        if(n_disp < 3) {s09_ok = false;}
                    }
                }
                s09_ok = sync_s09(s09_ok);
                if(s09_ok && ml_engine_collective_publish(MPI_COMM_WORLD, ep9) != 0) {s09_ok = false;}
            }
            MlModelLease l2{};
            double wc_pub[35] = {0.0};
            MLNeuralPotential nn_pub{};
            bool l2_acquired = ml_engine_acquire_lease(2, 9, 902ULL, l2, true);
            bool l2_read_ok = l2_acquired && (l2.generation == 1ULL) && (l2.arch.n_params == 35u) &&
                              ml_engine_copy_leased_params_host(l2, wc_pub, 35u) &&
                              ml_unpack_compact_potential_to_mlp(wc_pub, 35u, 4, 3, nn_pub.w);
            if(l2_acquired) {
                if(!ml_engine_release_lease_raw(l2, nullptr)) {s09_ok = false;}
            }
            if(!l2_read_ok) {
                s09_ok = false;
            } else {
                const double uq[3] = {-0.25, 0.35, -0.15};
                double p1 = 0.0, g1[3] = {0,0,0}, H1[3][3] = {{0}};
                double p2 = 0.0, g2[3] = {0,0,0}, H2[3][3] = {{0}};
                double ba[10 * 16], bb[10 * 16];
                nn_pub.eval_phi_grad_hess_u(uq, p1, g1, H1);
                ml_eval_conservative_grad_hess(sp2.arch, wc_pub, nullptr, uq, p2, g2, H2, ba, bb);
                if(!std::isfinite(p1) || !std::isfinite(p2) ||
                   !std::isfinite(g1[0]) || !std::isfinite(g1[1]) || !std::isfinite(g1[2]) ||
                   !std::isfinite(g2[0]) || !std::isfinite(g2[1]) || !std::isfinite(g2[2]) ||
                   fabs(p1 - p2) > 1e-13 || fabs(g1[0] - g2[0]) > 1e-13 ||
                   fabs(g1[1] - g2[1]) > 1e-13 || fabs(g1[2] - g2[2]) > 1e-13) {s09_ok = false;}
                for(int r1 = 0; r1 < 3; r1++) {
                    for(int r2 = 0; r2 < 3; r2++) {
                        if(!std::isfinite(H1[r1][r2]) || !std::isfinite(H2[r1][r2]) ||
                           fabs(H1[r1][r2] - H2[r1][r2]) > 1e-12) {s09_ok = false;}
                    }
                }
            }
        }
        int lok9 = s09_ok ? 1 : 0, gok9 = 0;
        MPI_Allreduce(&lok9, &gok9, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        s09_ok = (gok9 == 1);
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        if(ThisTask == 0) {printf("S09_BUILTINS ok=%d\n", s09_ok ? 1 : 0);}
        if(!s09_ok && local_rc == 0) {local_rc = 21;}
    }

    /* 15. S0-14 Stage-1 multiphysics boundary-flux transfer contract check (spec-only, not launched) */
    {
        MlOperatorSpec s14 = ml_make_stage1_boundary_flux_spec();
        const int id14 = ml_engine_register_operator(s14, true);
        MlOperatorSpec s14_out{};
        bool s14_ok = (id14 == 0) && ml_engine_get_operator_spec(id14, s14_out) &&
                      (s14_out.arch.in_dim == 12) && (s14_out.arch.raw_out_dim == 8) &&
                      (s14_out.arch.n_params == 416u) &&
                      (s14_out.gate.min_samples_per_param == 2.0) &&
                      (s14_out.gate.tol_med == 0.05) &&
                      (s14_out.gate.tol_p95 == 0.12) &&
                      (s14_out.gate.tol_max == 0.25) &&
                      (s14_out.gate.ood_pad_frac == 0.05) &&
                      (ml_engine_smem_bytes_for_arch(s14_out.arch, true) <= 18432u) &&
                      (ml_engine_smem_bytes_for_arch(s14_out.arch, false) <= 18432u);
        if(s14_ok) {
            std::vector<double> w(s14_out.arch.n_params), g_ad(s14_out.arch.n_params, 0.0);
            for(size_t i = 0; i < w.size(); i++) {w[i] = 0.08 * sin(0.37 * (double)(i + 1));}
            double xin[12], bar_y[8], y0[8];
            for(int d = 0; d < 12; d++) {xin[d] = 0.25 * cos(0.5 * (double)(d + 1));}
            for(int d = 0; d < 8; d++)  {bar_y[d] = 0.3 * sin(0.7 * (double)(d + 1));}
            double xh[3 * 16], zh[3 * 16], aa[16], ab[16];
            ml_eval_param_grad(s14_out.arch, w.data(), nullptr, xin, false, bar_y, nullptr,
                               y0, nullptr, g_ad.data(), xh, zh, aa, ab);
            double max_fd_err = 0.0;
            const double eps = 1.0e-6;
            for(int p = 0; p < 32; p++) {
                const int idx = (p * 13) % (int)w.size();
                const double w0 = w[idx];
                double yp[8], ym[8];
                w[idx] = w0 + eps;
                ml_eval_forward(s14_out.arch, w.data(), nullptr, xin, yp, aa, ab);
                w[idx] = w0 - eps;
                ml_eval_forward(s14_out.arch, w.data(), nullptr, xin, ym, aa, ab);
                w[idx] = w0;
                double fd = 0.0;
                for(int d = 0; d < 8; d++) {fd += bar_y[d] * (yp[d] - ym[d]) / (2.0 * eps);}
                max_fd_err = std::max(max_fd_err, fabs(fd - g_ad[idx]));
            }
            if(!(max_fd_err < 1.0e-9)) {s14_ok = false;}
        }
        ml_engine_reset_registry();
        if(ThisTask == 0) {printf("S14_STAGE1_CONTRACT ok=%d\n", s14_ok ? 1 : 0);}
        if(!s14_ok && local_rc == 0) {local_rc = 23;}
    }

    /* 15. Epoch 1 Engine 1 quarantine (tail-record, H2D-record, tail-query), local_only warm-start
     *     continuity across 2 committed chains, & Hermite call-scoped readiness handoff */
    {
        bool e1_ok = ml_engine_self_test_epoch1_quarantine_and_local(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("EPOCH1_QUARANTINE_LOCAL ok=%d\n", e1_ok ? 1 : 0);}
        if(!e1_ok && local_rc == 0) {local_rc = 24;}
    }

    /* 16. Epoch 1 Hermite step-boundary readiness handoff (late candidate, repair retries, consume-once) */
    {
        bool hb_ok = ml_engine_self_test_epoch1_hermite_boundary(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("EPOCH1_HERMITE_BOUNDARY ok=%d\n", hb_ok ? 1 : 0);}
        if(!hb_ok && local_rc == 0) {local_rc = 25;}
    }

    /* 17. Epoch 1 split optimizer steps (block-chunked gradient): bit identity, known positives, host sum */
    {
        bool ss_ok = ml_engine_self_test_epoch1_split_step(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("EPOCH1_SPLIT_STEP ok=%d\n", ss_ok ? 1 : 0);}
        if(!ss_ok && local_rc == 0) {local_rc = 26;}
    }

    /* 18. Epoch 1 split steps through the DAG scheduler */
    {
        bool sd_ok = ml_engine_self_test_epoch1_split_dag(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("EPOCH1_SPLIT_DAG ok=%d\n", sd_ok ? 1 : 0);}
        if(!sd_ok && local_rc == 0) {local_rc = 27;}
    }

    /* 19. Epoch 1 read-only precheck (busy-stream zero-mutation vs idle launch) & MlModelLease overwrite safety */
    {
        bool pl_ok = ml_engine_self_test_epoch1_precheck_and_lease(MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("EPOCH1_PRECHECK_LEASE ok=%d\n", pl_ok ? 1 : 0);}
        if(!pl_ok && local_rc == 0) {local_rc = 28;}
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
                "-DGIZMO_ML_STANDALONE_TEST",
                "-DGRAVITY_DEEP_ORBIT",
                "-DML_NEURAL_POTENTIAL",
                "-DML_ENGINE_ENABLE_SELF_TESTS",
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
        assert "GENERIC_AUTODIFF ok=1 reg=1" in r_run.stdout
        assert "S05_DATAPLANE ok=1" in r_run.stdout
        assert "S06_DAG ok=1" in r_run.stdout
        assert "S06_CONTENTION ok=1" in r_run.stdout
        assert "S07_GATES_GML2 ok=1" in r_run.stdout
        assert "S08_TEAM_KERNELS ok=1" in r_run.stdout
        assert "S09_BUILTINS ok=1" in r_run.stdout
        assert "S14_STAGE1_CONTRACT ok=1" in r_run.stdout
        assert "EPOCH1_QUARANTINE_LOCAL ok=1" in r_run.stdout
        assert "EPOCH1_HERMITE_BOUNDARY ok=1" in r_run.stdout
        assert "EPOCH1_SPLIT_STEP ok=1" in r_run.stdout
        assert "EPOCH1_SPLIT_DAG ok=1" in r_run.stdout
        assert "TRAIN valid=1 gen=1" in r_run.stdout
        assert "WARM_START valid=1 gen=2" in r_run.stdout
        assert "PERSIST_CAND published=1" in r_run.stdout
        assert "LOSS_REL_VS_ABS ok_a=1 ok_r=1" in r_run.stdout
        assert "BUDGET_REFUSE tiny_disp=0" in r_run.stdout
        assert "IDLE_SCHED disp=2 hi_done=1(@1) lo_done=1(@2)" in r_run.stdout
        assert "EXT_ENGINE bk=1 sgd=1" in r_run.stdout and "rms=1" in r_run.stdout
        assert "RANK_SYNC rank=1 gen=1 ok=1" in r_run.stdout
        assert "RESTART_IO ok_l=1 has_p=1(gen=2)" in r_run.stdout
        assert "corrupt_rej=1 preserved=1" in r_run.stdout
        assert "idle_disp=" in r_run.stdout and "idle_disp=0" not in r_run.stdout
        assert "budget_skips=" in r_run.stdout and "budget_skips=0" not in r_run.stdout
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
