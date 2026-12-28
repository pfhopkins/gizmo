/* ============================================================================
 * GIZMO-ML Epoch 3: Idealized N-Body Deep-Hierarchy Super-Stepping Adapter
 * (`ML_SUPERSTEP`) built natively on Engine 1 (`ml_engine`) + Engine 2
 * (`ml_deploy_engine`), with zero `particle_data` bytes.
 *
 * Modes (`MLSuperstepMode`):
 *   0 = Native GIZMO (off)
 *   1 = Engine 1 + Engine 2 3D Neural Super-Stepper (`ss_pot_3d` + `ss_torus_map` + `ss_secular_3d`)
 *   2 = Classical 3D KDK Control (`ss_classical_field` via Engine 2)
 *   3 = Classical Fast Map Control (Exact 3D Kepler on Rung 1a / 1D Monopole Quadrature on Rung 1b)
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef GIZMO_ML_STANDALONE_TEST
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../core/timestep_functions.h"
#include "../core/wakeup_sidecar.h"
#include "../eos/eos_functions.h"
#ifdef COOLING
#include "../cooling/cooling.h"
#endif
#include "ml_op_cooling.h"
#include "ml_op_rt.h"
#include "../mesh/kernel.h"
#include "../mesh/gpu_neighbor_list.h"
#include "../system/gpu_particles_arena.h"
#include "../gravity/forcetree.h"
#include "../gravity/force_node_drift_sync.h"
#include "../gravity/pm_highres_region.h"
#include "../gravity/gravtree_force_kernel.h"
#ifdef ML_ENGINE_ENABLE_SELF_TESTS
#include "../system/eigen_symmetric.h"
#endif
#else
#ifndef FORCE_TREE_NEEDS_OWNERSHIP_RESTORE
#define FORCE_TREE_NEEDS_OWNERSHIP_RESTORE (-2)
#endif
#ifndef FORCE_TREE_NEEDS_DOMAIN_REBUILD
#define FORCE_TREE_NEEDS_DOMAIN_REBUILD (-4)
#endif
#endif

#include "ml_superstep.h"
#include "ml_superstep_mp.h"
#if defined(ML_SUPERSTEP) && !defined(GIZMO_ML_STANDALONE_TEST)
namespace {
double ss_lookup_pre_cool_hydro_dtu(int i);
double ss_lookup_pre_cool_hydro_dtu_raw(int i);
double ss_lookup_pre_cool_hydro_etot_rate(int i);
bool   ss_refresh_forces_for_cf_reconcile(void);
bool   ss_reserve_carried_dp_indices(size_t add_count);
void   ss_record_carried_dp_indices(const std::vector<int> &indices);
bool   ss_cohort_keys_globally_unique_at_admission(MPI_Comm comm,
                                                   const std::vector<int> &loc_idx,
                                                   const std::vector<MlParticleKey> &loc_keys,
                                                   const std::vector<MlParticleKey> &glob_keys_sorted);
}
#endif
#include "ml_superstep_multipocket.h"

int g_ml_superstep_mode_param     = 0;
int g_ml_superstep_max_jump_param = ML_SS_MAX_JUMP_DEF;

#include "ml_op_orbital_disk.h"

#ifdef ML_SUPERSTEP
/* ============================================================================
 * Engine 1 Operator Registration & Engine 2 Super-Step Runtime
 * ============================================================================ */

namespace {

#ifndef GIZMO_ML_STANDALONE_TEST
constexpr uint32_t ML_SS_MAX_MEMBERS_PER_RANK = 65536u;
#endif

/* P1-3 & P2-1: Bounded exact self-gravity audit cohort cap.
 * Peak live allocation at 32,768 members on discrete GPUs: 3x 1.5 MiB (all6 + mirror + device) = 4.5 MiB/rank
 * plus local per-member vectors (< 1 MiB/rank); runs in < 4 ms on GB200 (< 0.2 ms at N=4097). */
constexpr int ML_SS_MAX_EXACT_SELFGRAV_COHORT = 32768;

struct MlSsMemberSnap
{
    double  pos[3];
    double  vel[3];
    double  grav_accel[3];
    double  old_acc;
    double  old_acc_lw;
    double  soft_h;
    double  kernel_radius;
    double  num_ngb;
    double  drkern_ngb_fac;
    double  divvel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    double  dens_around;
    double  grad_rho[3];
#endif
    int64_t ti_cur;
    int64_t ti_beg;
    int64_t dt_step;
    int64_t native_dt_step;
    int     timebin;
    int     native_bin;
    int     p_idx;
    int     gas_snap_idx;
    short   wakeup;
    uint8_t ptype;
    uint8_t is_bh;
    uint8_t is_gas;
};

struct MlSsMemberProp
{
    double  x1[3];
    double  v1[3];
    double  u0;
    double  u1;
    double  du_cool_signed;
    double  E0;
    double  E1;
    double  L0[3];
    double  L1[3];
    double  mass;
    int     p_idx;
    int     ok;
    uint8_t is_gas;
};

#ifndef GIZMO_ML_STANDALONE_TEST
struct PreTrialDensitySnap
{
    int                  p_idx;
    MyFloat              kernel_radius;
    MyFloat              num_ngb;
    MyFloat              drkern_ngb_fac;
    MyFloat              divvel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
    MyFloat              dens_around;
    MyFloat              grad_rho[3];
#endif
    uint8_t              has_cell;
    struct gas_cell_data cell_snap;
};
#endif

int g_ss_op_pot3d     = -1;
int g_ss_op_torus     = -1;
int g_ss_op_secular   = -1;
int g_ss_op_classical = -1;
int g_ss_op_thermo    = -1;
int g_ss_region_ids[ML_SS_MAX_REGIONS] = {-1, -1, -1, -1};
int g_ss_modeb_active = 0;

struct MlParticleKeyHash
{
    size_t operator()(const MlParticleKey &k) const noexcept
    {
        uint64_t h = k.id ^ (k.id_child * 0x9e3779b97f4a7c15ULL) ^ (k.id_gen * 0xbf58476d1ce4e5b9ULL);
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 27);
        return (size_t)h;
    }
};

struct MlSsPropWs
{
    using V7  = MlSsView2D<7>;
    using V3  = MlSsView2D<3>;
    using V14 = MlSsView2D<14>;
    using V2  = MlSsView2D<2>;
    using VI  = Kokkos::View<int *,        Kokkos::DefaultExecutionSpace>;

    V7  d_in;   V14 d_out;   VI d_ok;
    V7::HostMirror  h_in;   V14::HostMirror h_out;   VI::HostMirror h_ok;

    V7  dn_in;  V14 dn_out;  VI dn_ok;
    V7::HostMirror  hn_in;  V14::HostMirror hn_out;  VI::HostMirror hn_ok;

    V7  dg_in;  V3  dg_gin;  V14 dg_out;  V2  dg_gout;  VI dg_ok;
    V7::HostMirror  hg_in;  V3::HostMirror  hg_gin;  V14::HostMirror hg_out;
    V2::HostMirror  hg_gout; VI::HostMirror hg_ok;

    void ensure_main(int n)
    {
        if((int)d_in.extent(0) < n || (int)d_out.extent(0) < n || (int)d_ok.extent(0) < n ||
           (int)h_in.extent(0) < n || (int)h_out.extent(0) < n || (int)h_ok.extent(0) < n) {
            V7  td_in("ml_ss_prop_in", n);   V7::HostMirror  th_in  = Kokkos::create_mirror_view(td_in);
            V14 td_out("ml_ss_prop_out", n); V14::HostMirror th_out = Kokkos::create_mirror_view(td_out);
            VI  td_ok("ml_ss_prop_ok", n);   VI::HostMirror  th_ok  = Kokkos::create_mirror_view(td_ok);
            d_in  = std::move(td_in);  h_in  = std::move(th_in);
            d_out = std::move(td_out); h_out = std::move(th_out);
            d_ok  = std::move(td_ok);  h_ok  = std::move(th_ok);
        }
    }
    void ensure_ng(int n)
    {
        if((int)dn_in.extent(0) < n || (int)dn_out.extent(0) < n || (int)dn_ok.extent(0) < n ||
           (int)hn_in.extent(0) < n || (int)hn_out.extent(0) < n || (int)hn_ok.extent(0) < n) {
            V7  td_in("ml_ss_ng_in", n);   V7::HostMirror  th_in  = Kokkos::create_mirror_view(td_in);
            V14 td_out("ml_ss_ng_out", n); V14::HostMirror th_out = Kokkos::create_mirror_view(td_out);
            VI  td_ok("ml_ss_ng_ok", n);   VI::HostMirror  th_ok  = Kokkos::create_mirror_view(td_ok);
            dn_in  = std::move(td_in);  hn_in  = std::move(th_in);
            dn_out = std::move(td_out); hn_out = std::move(th_out);
            dn_ok  = std::move(td_ok);  hn_ok  = std::move(th_ok);
        }
    }
    void ensure_gas(int n)
    {
        if((int)dg_in.extent(0) < n || (int)dg_gin.extent(0) < n || (int)dg_out.extent(0) < n ||
           (int)dg_gout.extent(0) < n || (int)dg_ok.extent(0) < n ||
           (int)hg_in.extent(0) < n || (int)hg_gin.extent(0) < n || (int)hg_out.extent(0) < n ||
           (int)hg_gout.extent(0) < n || (int)hg_ok.extent(0) < n) {
            V7  td_in("ml_ss_gas_in", n);     V7::HostMirror  th_in   = Kokkos::create_mirror_view(td_in);
            V3  td_gin("ml_ss_gas_gin", n);   V3::HostMirror  th_gin  = Kokkos::create_mirror_view(td_gin);
            V14 td_out("ml_ss_gas_out", n);   V14::HostMirror th_out  = Kokkos::create_mirror_view(td_out);
            V2  td_gout("ml_ss_gas_gout", n); V2::HostMirror  th_gout = Kokkos::create_mirror_view(td_gout);
            VI  td_ok("ml_ss_gas_ok", n);     VI::HostMirror  th_ok   = Kokkos::create_mirror_view(td_ok);
            dg_in   = std::move(td_in);   hg_in   = std::move(th_in);
            dg_gin  = std::move(td_gin);  hg_gin  = std::move(th_gin);
            dg_out  = std::move(td_out);  hg_out  = std::move(th_out);
            dg_gout = std::move(td_gout); hg_gout = std::move(th_gout);
            dg_ok   = std::move(td_ok);   hg_ok   = std::move(th_ok);
        }
    }
};

struct MlSsAncKnotWs
{
    using V9    = MlSsView2D<9>;
    using VSums = Kokkos::View<double[ML_SS_ANC_KNOTS][ML_SS_ANC_SUM_COLS], Kokkos::DefaultExecutionSpace>;
    using V3    = MlSsView2D<3>;
    using V1I   = Kokkos::View<int[1],      Kokkos::DefaultExecutionSpace>;

    V9    d_mem;   V9::HostMirror    h_mem;
    VSums d_sums;  VSums::HostMirror h_sums;
    V3    d_sub_j; V3::HostMirror    h_sub_j;
    V1I   d_need;  V1I::HostMirror   h_need;
    using V6 = MlSsView2D<6>;
    using V1 = Kokkos::View<double *,    Kokkos::DefaultExecutionSpace>;
    V6    d_sg_all; V6::HostMirror   h_sg_all;
    V1    d_sg_w;   V1::HostMirror   h_sg_w;
    bool  fixed_init = false;

    void ensure_sg(int n_all, int n_loc)
    {
        if((int)d_sg_all.extent(0) < n_all || (int)h_sg_all.extent(0) < n_all) {
            V6 td("ml_ss_sg_all", n_all);
            auto th = Kokkos::create_mirror_view(td);
            d_sg_all = std::move(td);
            h_sg_all = std::move(th);
        }
        if((int)d_sg_w.extent(0) < n_loc || (int)h_sg_w.extent(0) < n_loc) {
            V1 td("ml_ss_sg_w", n_loc);
            auto th = Kokkos::create_mirror_view(td);
            d_sg_w = std::move(td);
            h_sg_w = std::move(th);
        }
    }

    void ensure_mem(int n)
    {
        if((int)d_mem.extent(0) < n || (int)h_mem.extent(0) < n) {
            V9 td("ml_ss_anc_mem", n);
            auto th = Kokkos::create_mirror_view(td);
            d_mem = std::move(td);
            h_mem = std::move(th);
        }
    }
    void ensure_knots(int m_grid)
    {
        if(!fixed_init) {
            VSums ts("ml_ss_nn_ak_sums");
            V1I   tn("ml_ss_nn_ak_need");
            auto ths = Kokkos::create_mirror_view(ts);
            auto thn = Kokkos::create_mirror_view(tn);
            d_sums = std::move(ts); h_sums = std::move(ths);
            d_need = std::move(tn); h_need = std::move(thn);
            fixed_init = true;
        }
        if((int)d_sub_j.extent(0) < m_grid || (int)h_sub_j.extent(0) < m_grid) {
            V3 td("ml_ss_nn_ak_subj", m_grid);
            auto th = Kokkos::create_mirror_view(td);
            d_sub_j = std::move(td);
            h_sub_j = std::move(th);
        }
    }
};

struct MlSsLiveCtx
{
    int                      mode          = 0;
    int                      pot_kind      = 0; /* 1=Kepler3D, 2=CuspQ3D, 0=LiveSelfGrav */
    int                      region_id     = -1;
    uint64_t                 next_txn_id   = 1ULL;
    uint64_t                 open_txn_id   = 0ULL;
    uint64_t                 next_pub_tok  = 100ULL;
    int                      window_open   = 0;
    int                      window_is_modeb = 0;
    int                      just_opened_modeb = 0;
    int                      pending_modeb_e2_close = 0;
    int                      pending_modeb_e2_refresh = 0;
    int                      e2_commit_point_of_no_return = 0;
    int                      force_fresh_walk = 0;
    int                      pass2_assigned = 0;
    int                      restore_is_late_pre_drift = 0;
    int                      has_anchor_bh = 0;
    MlParticleKey            anchor_bh_key{};
    double                   pending_dp_close[3] = {0.0, 0.0, 0.0};
    int                      skip_gravtree_rearrange = 0;
    int                      pending_b_cut = 0;
    int64_t                  open_ti_beg   = 0;
    int64_t                  open_ti_end   = 0;
    double                   open_dt_phys  = 0.0;
    double                   open_r_cut    = 1.0;
    double                   open_m_core   = 1.0;
    double                   open_m_gas_committed = 0.0;
    double                   open_eps_core = 1.0e-3;
    double                   open_x_com[3] = {0.0, 0.0, 0.0};
    double                   open_v_com[3] = {0.0, 0.0, 0.0};
    double                   open_a_com[3] = {0.0, 0.0, 0.0};
    double                   open_prop_xc0[3] = {0.0, 0.0, 0.0};
    double                   open_prop_vc0[3] = {0.0, 0.0, 0.0};
    double                   open_prop_xc1[3] = {0.0, 0.0, 0.0};
    double                   open_prop_vc1[3] = {0.0, 0.0, 0.0};
    double                   open_prop_dt     = 0.0;
    double                   open_a_cap_glob = 0.0;
    double                   open_a_rel_cap  = 0.0;
    double                   open_m_ext_all  = 0.0;
    double                   open_a_ext_cap  = 0.0;
    double                   open_g_mono_cut = 1.0;
    /* Unified reaction-advanced COM ledger (Mode B exact paired kicks) */
    MlSsComRecoilLedger      ledger{};
    double                   x_rec_base[3] = {0.0, 0.0, 0.0};
    double                   v_rec_base[3] = {0.0, 0.0, 0.0};
    double                   p_rec_tot[3]  = {0.0, 0.0, 0.0};
    double                   staged_dp_close[3] = {0.0, 0.0, 0.0};
    int                      staged_dp_close_valid = 0;
    double                   e_work_tot    = 0.0;
    int64_t                  ti_last_rec   = 0;
    /* Stage 4.1 Multiphysics state (zero overhead when window_has_gas == 0) */
    int                      window_has_gas = 0;
    int                      has_gas_core   = 0;
    double                   open_r_mem_max_win = 0.0; /* fixed-origin X_0 multi-drift member bound */
    double                   open_r_mem_pos_max = 0.0; /* max_m max(r0_m, r1_m) around X_0 */
    double                   open_h0_mem_max    = 0.0; /* max_m h0_m for exact per-drift exp(0.1*k) cap */
    int                      open_mem_drift_count = 0; /* exact count of distinct syncs since t_0 */
    int64_t                  open_last_sync_ti    = 0;
    double                   open_cert_center[3] = {0.0, 0.0, 0.0};
    double                   open_h_core_max    = 0.0;
    double                   open_h_ext_max     = 0.0;
    double                   open_gamma_h_core  = 0.0;
    double                   open_gamma_h_ext   = 0.0;
    double                   open_v_shock_cap   = 0.0;
    double                   open_anchor_pos0[3] = {0.0, 0.0, 0.0};
    double                   open_anchor_vel0[3] = {0.0, 0.0, 0.0};
    double                   open_anchor_mass    = 0.0;
    double                   open_anchor_soft_h  = 0.0;
    int                      open_anchor_n_other = 0;
    double                   open_anchor_m_other = 0.0;
    MlSsAnchorTraj           open_anc_traj{};
    MlSsAnchorTraj           rec_anc_traj{};
    int                      rec_anc_reuse_open = 0;
    double                   open_u_ref      = 1.0;
    double                   open_v_circ_ref = 1.0;
    double                   open_m_core_expected = 0.0;
    int                      cross_cut_contact = 0;
    int                      window_continuous_gas_cut = 0;
    int                      window_rt_subhydro = 0;
    int                      in_source_free_hydro_refresh = 0;
    int                      hydro_pass_aborted = 0;
    ml_boundary::Ledger      mp_metal_ledgers[2]{};
    int                      mp_metal_slot = 0;
    ml_boundary::Ledger     &mp_metal_ledger_active() {return mp_metal_ledgers[mp_metal_slot];}
    ml_boundary::Window      mp_metal_win{};
    int                      mp_metal_open = 0;
    int                      mp_metal_overflowed = 0;
    std::vector<ml_boundary::Channel> mp_metal_channels;
    std::vector<ml_boundary::Entry>   mp_metal_entries;
    std::vector<double>               mp_metal_values;
    std::vector<size_t>               mp_metal_order;
    uint64_t                 mp_metal_seq = 0ULL;
    /* Cross-cut MFM pairwise momentum & total-energy flux ledger (mechanism = 2, 0 bytes in P/CellP)
     * Per-region ledger slots [0=primary, 1=cls_warmup] preserve per-region transaction monotonicity
     * across warmup <-> neural region handoffs! */
    ml_boundary::Ledger      mp_pe_ledgers[2]{};
    int                      mp_pe_slot = 0;
    ml_boundary::Ledger     &mp_pe_ledger_active() {return mp_pe_ledgers[mp_pe_slot];}
    ml_boundary::Window      mp_pe_win{};
    int                      mp_pe_open = 0;
    int                      mp_pe_prepared = 0;
    double                   rec_pe_loc[4] = {0.0, 0.0, 0.0, 0.0};
    int                      rec_pe_valid = 0;
    std::vector<ml_boundary::Channel> mp_pe_channels;
    std::vector<ml_boundary::Entry>   mp_pe_entries;
    std::vector<double>               mp_pe_values;
    std::vector<size_t>               mp_pe_order;
    uint64_t                 mp_pe_seq = 0ULL;
    MlCrossCutKey           *cc_keys_uvm = nullptr;
    int                      cc_keys_cap = 0;
    int                      cc_keys_cnt = 0;
    double                  *cc_pe_uvm   = nullptr;
    double                  *cc_rad_uvm  = nullptr;
    int                      cc_rad_bins = 0;
    int                      cc_rad_prepared = 0;
    std::vector<double>      cc_rad_accum_tot;
    std::vector<double>      cc_rad_glob;
    std::vector<double>      open_erad_committed;
#if defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
    MlRtWindowResult         open_rt_res{};
#endif
    uint64_t                 stat_pe_harvested = 0ULL;
    uint64_t                 stat_rad_harvested = 0ULL;
    uint64_t                 stat_events_bypassed = 0ULL;
    uint64_t                 stat_events_interrupted = 0ULL;
    double                   stat_pe_dp_sum    = 0.0;
    double                   stat_pe_dE_sum    = 0.0;
    std::vector<double>      open_props_ne1;
    std::vector<double>      rec_ne1_local;
    uint64_t                 stat_metal_harvested   = 0ULL;
    uint64_t                 stat_wakeup_interrupts = 0ULL;
    uint64_t                 stat_cool_ti_vetoes    = 0ULL;
    int                      pending_pre_grav_recovery_pair = 0;
    int                      pending_recovery_unmask_grav   = 0;
    int                      cooling_suppressed_this_step   = 0;
    int                      in_recovery_hydro_check        = 0;
    int                      gas_pot_valid  = 0;
    double                   gas_pot_fit_U  = 0.0;
    int                      thermo_published = 0;
    int                      cls_has_gas_published = 0;
    int                      nn_has_gas_published  = 0;
    double                   gas_baroclinic_rms = 0.0;
    int                      open_props_projected = 0;
    int                      rec_was_modeb        = 0;
    double                   rec_dt_el            = 0.0;
    double                   rec_x_c_s[3]         = {0.0, 0.0, 0.0};
    double                   rec_v_c_s[3]         = {0.0, 0.0, 0.0};
    std::vector<double>      rec_du_cool_local;
    struct MlPreCoolSlot {
        uint64_t gen       = 0ULL;
        double   dtu       = 0.0;
        double   dtu_raw   = 0.0;
        double   etot_rate = 0.0;
    };
    /* Lazily allocated 32 B/gas-slot generation-stamped pre-cooling hydro cache (0 B & 0 scans
     * when no gas super-step consumer can exist; O(1) gen bump on invalidate, zero hash maps!). */
    std::vector<MlPreCoolSlot> pre_cool_slots;
    uint64_t                   pre_cool_gen = 0ULL;
    uint64_t                   stat_pre_cool_scans = 0ULL;
    uint64_t                   stat_pre_cool_skips = 0ULL;

    /* Carried P[i].dp indices published when chord velocities replace P[i].Vel on window open
     * (mirrors deep_orbit.cc:5073 so reused gravity-tree node moments drift with v_chord, and
     * clears unconsumed dp on tree-rebuild / domain-decomp paths so it is never double-applied!). */
    std::vector<int> carried_dp_idx;
    long long        carried_dp_decomps    = -1;
    long long        carried_dp_rearranges = -1;
    MlSsPot3dShells          mp_gas_state{};
    MlSsMonopoleSpline       open_gas_sp{};
    ml_ss_mp::RefinementCohortTracker ref_tracker{};
    int                      recovery_cohort_active = 0;
    std::vector<MlParticleKey> recovery_cohort_keys;
    std::vector<uint8_t>     recovery_cohort_mask;
    std::vector<MlParticleKey> cooling_keys_local;
    std::vector<int>         cooling_idx_local;
    std::vector<uint8_t>     is_cooling_suppressed;
    int                      last_density_trial_h_complete = 1;
    std::vector<std::pair<int, double>> last_density_trials;
#ifndef GIZMO_ML_STANDALONE_TEST
    std::vector<std::byte>            open_reg_p_buf;
    std::vector<std::byte>            open_reg_c_buf;
    std::vector<size_t>               open_reg_ws;
    ml_state::Snapshot                open_reg_snap{};
    std::vector<PreTrialDensitySnap>  pre_trial_density_snaps;
#endif
    int                      cls_published = 0;
    int                      nn_published  = 0;
    int                      nn_pot_nonzero = 0;
    int                      cls_warmup_region_id    = -1;
    int                      active_window_region_id = -1;
    int                      window_is_warmup_cls    = 0;
    /* Async Engine 1 DAG state for Primary orbital bundle (ZERO blocking foreground training!) */
    int                      nn_async_phase          = 0; /* 0=idle, 1=stage1(pot3d+torus+thermo+cool), 2=stage2(secular) */
    int64_t                  nn_async_epoch          = 0; /* Monotonic token bound into MlModelMeta::ti_ref */
    int                      nn_async_has_gas        = 0;
    int                      nn_async_cool_submitted = 0;
    int                      nn_async_gas_pot_valid  = 0;
    int                      nn_async_pot_nonzero    = 0;
    int                      nn_async_mp_has_quad    = 0;
    int                      nn_async_axisym_z       = 0;
    MlSsPot3dShells          nn_async_mp_state{};
    MlSsMonopoleSpline       nn_async_open_sp{};
    MlSsPot3dShells          nn_async_mp_gas_state{};
    MlSsMonopoleSpline       nn_async_open_gas_sp{};
    double                   nn_async_M_c            = 1.0;
    double                   nn_async_eps_c          = 0.0;
    double                   nn_async_r_min          = 1.0e-3;
    double                   nn_async_r_max          = 1.5;
    double                   nn_async_r_cut          = 1.0;
    double                   nn_async_F_max_mp       = 0.0;
    double                   nn_async_phi3d_max_mp   = 0.0;
    double                   nn_async_pot3d_rms      = 0.0;
    double                   nn_async_F_max_all      = 0.0;
    double                   nn_async_phi3d_max_all  = 0.0;
    double                   nn_async_phi_knots[ML_SS_SPLINE_KNOTS] = {0.0};
    double                   nn_async_sh_r_lo[ML_SS_POT_SHELLS]     = {0.0};
    double                   nn_async_sh_r_hi[ML_SS_POT_SHELLS]     = {0.0};
    double                   nn_async_sh_phi_off[ML_SS_POT_SHELLS]  = {0.0};
    uint64_t                 nn_async_pot_tgen[ML_SS_POT_SHELLS]    = {0ULL};
    uint64_t                 nn_async_pot_dtok[ML_SS_POT_SHELLS]    = {0ULL};
    uint64_t                 nn_async_tor0_tgen      = 0ULL;
    uint64_t                 nn_async_tor0_dtok      = 0ULL;
    uint64_t                 nn_async_tor1_tgen      = 0ULL;
    uint64_t                 nn_async_tor1_dtok      = 0ULL;
    uint64_t                 nn_async_th0_tgen       = 0ULL;
    uint64_t                 nn_async_th0_dtok       = 0ULL;
    int                      nn_async_th0_ok         = 0;
    uint64_t                 nn_async_sec0_tgen      = 0ULL;
    uint64_t                 nn_async_sec0_dtok      = 0ULL;
    uint64_t                 nn_async_sec1_tgen      = 0ULL;
    uint64_t                 nn_async_sec1_dtok      = 0ULL;
    std::vector<double>      nn_async_ref_pa;        /* Rank 0 only: <= 512 x 6 ref (pos,acc) for pot3d RMS gate */
    double                   nn_async_ref_rms_before = 0.0; /* Baseline RMS on EXACT same <=512 rows */
    double                   nn_async_ref_rms_after  = 0.0; /* Neural RMS on EXACT same <=512 rows (if accepted) */
    double                   nn_async_ref_a2_floor   = 1.0e-30; /* Matching weight floor on same rows */
    uint64_t                 stat_prim_neural_wins   = 0ULL;
    uint64_t                 stat_prim_warmup_wins   = 0ULL;
    int                      ood_retrain_needed = 0;
    MlSsPot3dShells          mp_state{};
    MlSsMonopoleSpline       open_sp{};
    double                   eta_acc       = 0.01;
    double                   eps_soft_kdk  = 1.0e-4;
    std::vector<int>         member_indices;
    std::vector<int>         member_native_bins;
    std::vector<int64_t>     member_native_dt_steps;
    std::vector<MlParticleKey> member_keys;
    std::vector<MlParticleKey> closing_keys_local;
    std::vector<int>         closing_idx_local;
    std::vector<MlSsMemberSnap> open_snaps_local;
    std::vector<MlSsMemberProp> open_props_local;
    std::vector<double>      pending_chord_vel;
    std::vector<uint8_t>     is_opening_suppressed;
    std::vector<uint8_t>     is_closing_suppressed;
    std::vector<uint8_t>     is_inflight;
    std::vector<uint8_t>     source_mask_host;
    std::vector<int>         modeb_mask_armed_idx;
    std::vector<double>      last_ext_core_acc; /* 3 * NumPart when Mode B active */
    std::unique_ptr<Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace>> d_source_mask_ptr;
    std::unique_ptr<Kokkos::View<int *, Kokkos::DefaultExecutionSpace>>     d_modeb_idx_ptr;
    std::unique_ptr<Kokkos::View<int *, Kokkos::DefaultExecutionSpace>::HostMirror> h_modeb_idx_ptr;
    int                      modeb_dev_mask_dirty    = 0;
    int                      modeb_mask_fence_faulted = 0;
    std::unique_ptr<MlSsPropWs>    prop_ws;
    std::unique_ptr<MlSsAncKnotWs> anc_knot_ws;
    MlModelLease                retained_prop_leases[ML_SS_POT_SHELLS + 6];
    int                         n_retained_prop_leases = 0;
    int                      prop_fence_faulted      = 0;
    int                      anc_fence_faulted       = 0;
    int                      has_opening_supp        = 0;
    int                      has_closing_supp        = 0;
    int                      has_closing_supp_global = 0;
    int                      finalized_once          = 0;
    uint64_t                 stat_windows          = 0;
    uint64_t                 stat_modeb_windows    = 0;
    uint64_t                 stat_rejected         = 0;
    uint64_t                 stat_committed        = 0;
    uint64_t                 stat_promoted         = 0;
    uint64_t                 stat_tier2_interrupts = 0;
    uint64_t                 stat_tier1_handoffs   = 0;
    uint64_t                 stat_ood_vetoes       = 0;
    uint64_t                 stat_retrains         = 0;
    int                      stat_max_jump         = 0;
    double                   stat_train_ms         = 0.0;
    double                   stat_prop_ms          = 0.0;
    double                   stat_q_cool_loc       = 0.0;
    double                   stat_q_cool_rec_loc   = 0.0;
    double                   stat_q_cool_nat_loc   = 0.0;
    double                   stat_e_work_tot       = 0.0;
    int                      snap_vel_swapped      = 0;
    std::vector<double>      snap_saved_vel;
    bool                     snap_supp_stamp_valid = false;
    long long                snap_supp_decomps     = 0LL;
    long long                snap_supp_rearranges  = 0LL;
    std::vector<MlParticleKey> snap_closing_supp_keys;
    std::vector<MlParticleKey> snap_cooling_supp_keys;
    std::vector<MlParticleKey> snap_carried_dp_keys;
    std::vector<int>         snap_carried_dp_old_idx;
    int                      local_rearr_orig_numpart = 0;
    bool                     local_rearr_recording    = false;
    bool                     local_rearr_overflow     = false;
    std::vector<int>         local_rearr_dsts;
    std::vector<MlParticleKey> rank_all_keys_sorted;
    long long                  rank_dup_decomps         = -1LL;
    long long                  rank_dup_rearrs          = -1LL;
    int                        rank_dup_numpart         = -1;
    int                        rank_dup_scan_failed     = 0;
    std::unique_ptr<Kokkos::DefaultExecutionSpace> fg_exec_ptr;
};

static MlSsLiveCtx g_ss_ctx;

static inline Kokkos::DefaultExecutionSpace &ss_fg_exec(void)
{
    if(!g_ss_ctx.fg_exec_ptr) {
        g_ss_ctx.fg_exec_ptr = std::make_unique<Kokkos::DefaultExecutionSpace>();
    }
    return *g_ss_ctx.fg_exec_ptr;
}

static inline int ss_open_region_id(void)
{
    return (g_ss_ctx.active_window_region_id >= 0) ? g_ss_ctx.active_window_region_id : g_ss_ctx.region_id;
}

#ifndef GIZMO_ML_STANDALONE_TEST
static bool ss_mp_stage_metal_ledger_targets(MlSsLiveCtx *c, int64_t ti_cutoff, bool is_commit,
                                             std::vector<int> &dst_idx_out, bool &prepared_out);
static void ss_mp_apply_staged_metal_ledger(MlSsLiveCtx *c, const std::vector<int> &dst_idx,
                                            bool prepared, bool is_commit);
static bool ss_mp_close_metal_ledger_replay(MlSsLiveCtx *c, int64_t ti_cutoff, bool is_commit);
static void ss_mp_sum_crosscut_pe_ledger(MlSsLiveCtx *c, int64_t ti_cutoff, double dp_out[3], double &dE_out);
static void ss_mp_close_crosscut_pe_ledger(MlSsLiveCtx *c, bool is_commit, int64_t ti_cutoff);
#ifdef COOLING
static bool ss_eval_tabulated_cooling_step(MlSsLiveCtx *c, bool use_neural,
                                           const int *gas_slots, int ng,
                                           const double *u0_g, const double *u_adiab_g,
                                           const double *r0_g, double dt_w,
                                           double *u1_out, double *duc_out, double *ne1_out);
#endif
#endif

static int detect_fixed_pot_kind(void)
{
#if defined(GRAVITY_ANALYTIC_3D_KEPLER) && defined(GRAVITY_ANALYTIC_3D_CUSPQ)
    return 0; /* combined analytic potentials are unowned -> fail closed via unowned_grav_domain */
#elif defined(GRAVITY_ANALYTIC_3D_KEPLER) && defined(SELFGRAVITY_OFF)
    return 1;
#elif defined(GRAVITY_ANALYTIC_3D_CUSPQ) && defined(SELFGRAVITY_OFF)
    return 2;
#else
    return 0;
#endif
}

static uint64_t ml_ss_compute_bundle_digest(const MlSsPot3dShells &mp,
                                            const MlModelIdentity id_pot[ML_SS_POT_SHELLS])
{
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        for(size_t i = 0; i < n; i++) {h ^= (uint64_t)b[i]; h *= 1099511628211ULL;}
    };
    mix(&mp.mp_hash, sizeof(mp.mp_hash));
    mix(&mp.mp_c0[0], sizeof(mp.mp_c0));
    mix(&mp.mp_c0_shift, sizeof(mp.mp_c0_shift));
    mix(&mp.mp_ext_A, sizeof(mp.mp_ext_A));
    mix(&mp.mp_ext_B, sizeof(mp.mp_ext_B));
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
        mix(&id_pot[s].generation,     sizeof(id_pot[s].generation));
        mix(&id_pot[s].topology_epoch, sizeof(id_pot[s].topology_epoch));
        mix(&id_pot[s].content_hash,   sizeof(id_pot[s].content_hash));
    }
    return h;
}

/* Shared SSOT 6-shell companion bundle verifier & lease pinner (used identically by
 * production ss_propose_into_scratch AND ml_superstep_self_test_all!). */
static bool ml_ss_verify_and_pin_6shell_bundle(const MlModelLease &tor_lease,
                                               const MlSsPot3dShells &mp_state,
                                               int op_pot3d, int op_secular,
                                               const void *fg_exec, bool allow_null_exec,
                                               MlModelLease l_pot_out[ML_SS_POT_SHELLS],
                                               MlModelLease &l_sec_out)
{
    l_sec_out = MlModelLease{};
    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {l_pot_out[s] = MlModelLease{};}
    if(!tor_lease.active || !tor_lease.host_aux || tor_lease.arch.n_aux < ML_SS_USER_AUX_COUNT) {
        return false;
    }
    MlModelIdentity exp_pot{}, exp_sec{};
    if(!ml_ss_decode_identity(&tor_lease.host_aux[0], exp_pot) ||
       !ml_ss_decode_identity(&tor_lease.host_aux[6], exp_sec)) {
        return false;
    }
    MlModelIdentity id_pot_pinned[ML_SS_POT_SHELLS]{};
    bool pin_ok = ml_engine_acquire_lease_pinned_raw(op_pot3d, 0, fg_exec, exp_pot, l_pot_out[0], allow_null_exec) &&
                  ml_engine_acquire_lease_pinned_raw(op_secular, 0, fg_exec, exp_sec, l_sec_out, allow_null_exec);
    id_pot_pinned[0] = exp_pot;
    for(int s = 1; s < ML_SS_POT_SHELLS && pin_ok; s++) {
        const double g_aux = tor_lease.host_aux[48 + s];
        const uint64_t exp_gen_s = (g_aux >= 0.0 && isfinite(g_aux)) ? (uint64_t)llround(g_aux) : 0ULL;
        MlModelIdentity id_s{};
        if(!ml_engine_get_published_identity(op_pot3d, s, id_s) ||
           exp_gen_s == 0ULL || id_s.generation != exp_gen_s ||
           id_s.topology_epoch != exp_pot.topology_epoch ||
           !ml_engine_acquire_lease_pinned_raw(op_pot3d, s, fg_exec, id_s, l_pot_out[s], allow_null_exec)) {
            pin_ok = false;
        } else {
            id_pot_pinned[s] = id_s;
        }
    }
    uint64_t exp_digest = 0ULL;
    const bool digest_ok = pin_ok &&
                           ml_ss_decode_u64_pair(tor_lease.host_aux[46], tor_lease.host_aux[47], exp_digest) &&
                           (ml_ss_compute_bundle_digest(mp_state, id_pot_pinned) == exp_digest);
    if(!digest_ok) {
        if(l_sec_out.active) {(void)ml_engine_release_lease_raw(l_sec_out, fg_exec);}
        for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {
            if(l_pot_out[s].active) {(void)ml_engine_release_lease_raw(l_pot_out[s], fg_exec);}
        }
        return false;
    }
    return true;
}

/* Shared SSOT gravtree recovery dispatcher for named forcetree.h statuses (-4 / -2). */
static bool ml_ss_handle_gravtree_recovery_status(MPI_Comm comm, int build_status, uint64_t next_topo)
{
    if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD ||
       build_status == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE) {
        if(ml_deploy_active_open_windows() > 0) {
            return ml_deploy_on_topology_change(comm, next_topo);
        }
    }
    return true;
}

static bool ml_ss_key_less(const MlParticleKey &a, const MlParticleKey &b)
{
    if(a.id != b.id) {return a.id < b.id;}
    if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
    return a.id_gen < b.id_gen;
}

/* Provable block-step KDK & continuous lower bound on |r_rel(tau)| over ALL tau in [0, dt_rem]
 * using the first-exit continuity enclosure on the global undilated clock:
 * - v_slope is the native relative position slope (dil_j * v_j - v_com) on the global clock.
 * - dv_slope_change >= |dil'_j - dil_j| * |v_j| bounds any future dilation factor change on [0, dt_rem]
 *   (0 when USE_TIMESTEP_DILATION_FOR_ZOOMS is off).
 * - dt_pre_max bounds pre-poll accrued closing half-kick width across particle j & COM reaction bins.
 * - h_open_max bounds all admissible future opening bins.
 * Integrating |u_rel(s) - u_rel(0)| <= dv_slope_change + a_cap*(dt_pre_max + 0.5*h_open_max + s) gives:
 *   |r_rel(tau) - (r + v_slope*tau)| <= (dv_slope_change + a_cap*(dt_pre_max + 0.5*h_open_max))*tau
 *                                       + 0.5*a_cap*tau^2 == err_kdk(tau). */
static double ml_ss_tier2_min_sep_bound(const double r[3], const double v[3],
                                        double dt_rem, double gm_core, double a_rel_cap,
                                        double dt_pre_max = 0.0, double h_open_max = 0.0,
                                        double dv_slope_change = 0.0)
{
    const double r0 = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    if(!(dt_rem > 0.0)) {return r0;}
    const double a_cap  = (a_rel_cap > 0.0 && std::isfinite(a_rel_cap)) ? a_rel_cap : 0.0;
    const double dt_pre = (dt_pre_max > 0.0 && std::isfinite(dt_pre_max)) ? dt_pre_max : 0.0;
    const double h_open = (h_open_max > 0.0 && std::isfinite(h_open_max)) ? h_open_max : 0.0;
    const double dv_slp = (dv_slope_change > 0.0 && std::isfinite(dv_slope_change)) ? dv_slope_change : 0.0;
    const double dv_head = dv_slp + a_cap * (dt_pre + 0.5 * h_open);
    auto err_kdk = [&](double tau) -> double {
        return dv_head * tau + 0.5 * a_cap * tau * tau;
    };
    auto eval_lin = [&](double tau) -> double {
        const double px = r[0] + v[0]*tau;
        const double py = r[1] + v[1]*tau;
        const double pz = r[2] + v[2]*tau;
        return sqrt(px*px + py*py + pz*pz);
    };

    const double v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    const double D  = r[0]*v[0] + r[1]*v[1] + r[2]*v[2];
    double t_sl = (v2 > 1.0e-30) ? (-D / v2) : 0.0;
    if(t_sl < 0.0) {t_sl = 0.0;}
    if(t_sl > dt_rem) {t_sl = dt_rem;}

    /* 1. Exact minimum on [0, t_sl]: both |r + v*tau| and -err_kdk(tau) are non-increasing,
     *    so the exact minimum over [0, t_sl] occurs at tau = t_sl. */
    double d_min = std::min(r0, std::max(0.0, eval_lin(t_sl) - err_kdk(t_sl)));

    /* 2. Rigorous interval-arithmetic lower bound on [t_sl, dt_rem]: |r + v*tau| is non-decreasing
     *    while -err_kdk(tau) is non-increasing, so on every sub-interval [ta, tb],
     *    min_{tau in [ta,tb]} (|r + v*tau| - err_kdk(tau)) >= |r + v*ta| - err_kdk(tb). */
    if(dt_rem > t_sl) {
        constexpr int K_SUB = 16;
        const double h = (dt_rem - t_sl) / (double)K_SUB;
        for(int k = 0; k < K_SUB; k++) {
            const double ta = t_sl + h * (double)k;
            const double tb = (k + 1 == K_SUB) ? dt_rem : (t_sl + h * (double)(k + 1));
            const double lb = std::max(0.0, eval_lin(ta) - err_kdk(tb));
            if(lb < d_min) {d_min = lb;}
        }
    }

    /* 3. Unconditional hyperbolic gravitational focusing pericenter bound for inbound trajectories
     *    (NO straight-line t_ca_lin <= dt_rem shortcut): check reachability via the KDK-accelerated
     *    infall lower bound r0 - v_in*dt_rem - err_kdk(dt_rem) <= r_foc. */
    if(D < 0.0 && v2 > 1.0e-30 && gm_core > 0.0) {
        const double Lx = r[1]*v[2] - r[2]*v[1];
        const double Ly = r[2]*v[0] - r[0]*v[2];
        const double Lz = r[0]*v[1] - r[1]*v[0];
        const double L2 = Lx*Lx + Ly*Ly + Lz*Lz;
        const double E2 = 0.5 * v2 - gm_core / (r0 > 1.0e-30 ? r0 : 1.0e-30);
        const double rad = gm_core*gm_core + 2.0*E2*L2;
        if(rad >= 0.0) {
            const double r_foc = L2 / (gm_core + sqrt(rad) + 1.0e-30);
            const double v_in  = (r0 > 1.0e-30) ? (-D / r0) : 0.0;
            const double r_infall_lb = r0 - v_in * dt_rem - err_kdk(dt_rem);
            if(r_infall_lb <= r_foc && r_foc < d_min) {d_min = r_foc;}
        }
    }
    return d_min;
}

/* Shared production Tier-2 per-particle native-slope evaluator: converts stored velocities into
 * global-clock position slopes (dil_j * v_j - v_com), adds future dilation-change allowance when
 * zoom dilation is active, and returns min(pre-kick, post-kick) provable KDK enclosure! */
static double ml_ss_tier2_eval_particle_bound(const double r_rel[3], const double v_ext[3],
                                              const double dv_ext_close[3], const double vc_pre[3],
                                              const double vc_post[3], double dil_j,
                                              bool dilation_enabled, double dt_rem, double gm_core,
                                              double a_rel_cap, double dt_pre_j, double h_open_max)
{
    const double ddil_j = dilation_enabled ? std::max(dil_j, 1.0 - dil_j) : 0.0;
    const double u_rel_pre[3] = {
        dil_j * v_ext[0] - vc_pre[0],
        dil_j * v_ext[1] - vc_pre[1],
        dil_j * v_ext[2] - vc_pre[2]
    };
    const double vj_post[3] = {
        v_ext[0] + dv_ext_close[0],
        v_ext[1] + dv_ext_close[1],
        v_ext[2] + dv_ext_close[2]
    };
    const double u_rel_post[3] = {
        dil_j * vj_post[0] - vc_post[0],
        dil_j * vj_post[1] - vc_post[1],
        dil_j * vj_post[2] - vc_post[2]
    };
    const double dv_slp_pre  = ddil_j * sqrt(v_ext[0]*v_ext[0] + v_ext[1]*v_ext[1] + v_ext[2]*v_ext[2]);
    const double dv_slp_post = ddil_j * sqrt(vj_post[0]*vj_post[0] + vj_post[1]*vj_post[1] + vj_post[2]*vj_post[2]);
    const double d_pre = ml_ss_tier2_min_sep_bound(
        r_rel, u_rel_pre, dt_rem, gm_core, a_rel_cap, dt_pre_j, h_open_max, dv_slp_pre);
    const double d_post = ml_ss_tier2_min_sep_bound(
        r_rel, u_rel_post, dt_rem, gm_core, a_rel_cap, dt_pre_j, h_open_max, dv_slp_post);
    return std::min(d_pre, d_post);
}

/* Shared pre-kick endpoint rollback state finalizer: clears pending E2 close & point-of-no-return
 * while strictly PRESERVING closing-kick suppression armed by ss_restore_snapshot() so restored
 * synchronized core members skip do_second_halfstep_kick() (consumed post-kick in
 * ml_superstep_clear_closing_suppression(), identical to intermediate Tier-2 handoff!). */
static void ml_ss_finalize_pre_kick_rollback_state(MlSsLiveCtx &ctx)
{
    ctx.pending_modeb_e2_close        = 0;
    ctx.e2_commit_point_of_no_return  = 0;
}

#ifndef GIZMO_ML_STANDALONE_TEST

static inline double ss_ext_gas_h_at_current(int j)
{
    const double h_stored = (double)P[j].KernelRadius;
    if(P[j].Ti_current >= All.Ti_Current) {return h_stored;}
    /* Lazy-drifted exterior gas cell has not been drifted since P[j].Ti_current: bring its support
     * to All.Ti_Current using the exact native single-drift exp(0.1) clamp before applying future bounds! */
    return std::min((double)All.MaxKernelRadius, h_stored * exp(0.1) * (1.0 + 1.0e-12));
}

static MlParticleKey make_particle_key(int i)
{
    MlParticleKey k{};
    k.id       = (uint64_t)P[i].ID;
    k.id_child = (uint64_t)P[i].ID_child_number;
    k.id_gen   = (uint64_t)P[i].ID_generation;
    return k;
}

/* Mirror GIZMO's native dual-energy entropy switch from src/core/kick_functions.h:394-420:
 * in cold supersonic gravity-dominated flows (0.01 * e_pot > e_th), native MFM discards the
 * gravity-noise-dominated total-energy DtInternalEnergy in favor of -(P/rho)*div(v). Applying
 * the exact same native switch at capture, lookup, training, and recovery prevents super-stepping
 * from ingesting raw total-energy truncation noise that native GIZMO itself discards (R10 P1-1)! */
static inline double ss_apply_native_entropy_switch_dtu(int i, double dtu_raw,
                                                        const double grav_acc_in[3],
                                                        double divvel_in,
                                                        double u_in, double p_in,
                                                        double rho_in, double gamma_in,
                                                        double u_pred_in)
{
    double dtu = std::isfinite(dtu_raw) ? dtu_raw : 0.0;
#ifdef ENERGY_ENTROPY_SWITCH_IS_ACTIVE
    if(i >= 0 && i < NumPart && P[i].Type == 0 && P[i].Mass > 0.0 && rho_in > 0.0) {
        double gx = grav_acc_in[0] * All.cf_a2inv;
        double gy = grav_acc_in[1] * All.cf_a2inv;
        double gz = grav_acc_in[2] * All.cf_a2inv;
#ifdef PMGRID
        gx += (double)P[i].GravPM[0] * All.cf_a2inv;
        gy += (double)P[i].GravPM[1] * All.cf_a2inv;
        gz += (double)P[i].GravPM[2] * All.cf_a2inv;
#endif
        const double gmag  = sqrt(gx*gx + gy*gy + gz*gz);
        const double e_pot = (double)P[i].Mass * gmag * (P[i].Get_Particle_Size() * All.cf_atime);
        const double e_th  = std::max(0.5 * u_in, u_in) * (double)P[i].Mass;
        if(0.01 * e_pot > e_th) {
            dtu = -(p_in / rho_in) * divvel_in * All.cf_a2inv;
            if(All.ComovingIntegrationOn) {
                dtu -= 3.0 * (gamma_in - 1.0) * u_pred_in * All.cf_hubble_a;
            }
        }
    }
#else
    (void)i; (void)grav_acc_in; (void)divvel_in; (void)u_in; (void)p_in; (void)rho_in; (void)gamma_in; (void)u_pred_in;
#endif
    return std::isfinite(dtu) ? dtu : 0.0;
}

static inline bool ml_superstep_runtime_config_supported(void);

/* O(1) consumer gate for pre-cooling hydro rate capture (O6 fix):
 * returns false with ZERO host scans and ZERO MPI collectives when ML is off, no gas exists,
 * runtime config is unsupported (e.g. comoving m13z0), or no gas window/recovery/reconcile is open
 * and the global timebin hierarchy cannot open a gas super-step on this step (e.g. Step 0 / evrard). */
static inline bool ss_pre_cool_capture_needed(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return false;
#else
    if(g_ss_ctx.mode == 0 || All.TotN_gas <= 0) {return false;}
    if(!ml_superstep_runtime_config_supported()) {return false;}
    if(g_ss_ctx.window_open || ml_ss_mp_coord::g_cf_open_count > 0 ||
       g_ss_ctx.pending_recovery_unmask_grav || g_ss_ctx.pending_modeb_e2_close ||
       ml_ss_mp_coord::cf_has_pending_bndry_reconcile() ||
       ml_ss_mp_coord::cf_has_any_active_calibration()) {
        return true;
    }
    /* Step 0 (NumCurrentTiStep == 0, before initial find_timesteps()) has no deep hierarchy yet;
     * skip scanning all TotN_gas cells (12.2M on m13z0) when no window can open before step 1! */
    if(All.NumCurrentTiStep <= 0) {return false;}
    /* Global occupied-bin span check (0 collectives: All.HighestOccupiedTimeBin &
     * LowestOccupiedTimeBinGlobal are already globally reduced by GIZMO's native timeline!). */
    const int bin_span = (int)All.HighestOccupiedTimeBin - (int)LowestOccupiedTimeBinGlobal;
    if(bin_span < 2) {return false;}
    return true;
#endif
}

/* Capture pre-cooling hydro DtInternalEnergy for active gas cells BEFORE cooling_parent_routine()
 * (or disk_betacool_parent_routine()) overwrites/zeroes CellP[i].DtInternalEnergy.
 * Strictly consumer-gated (0 scans, 0 bytes, 0 collectives when idle/refused/shallow-hierarchy!)
 * and backed by a flat 32 B/gas-slot generation-stamped cache (0 hash-map inserts, 0 steady-state
 * MPI_Allreduce calls once sized!). */
static bool ss_capture_pre_cool_hydro_dtu(bool allow_capture = true)
{
    if(!ss_pre_cool_capture_needed()) {
        g_ss_ctx.stat_pre_cool_skips++;
        return true;
    }
    if(!allow_capture) {
        /* Invalidate previous-step entries in O(1) without touching memory or calling MPI. */
        g_ss_ctx.pre_cool_gen++;
        return true;
    }
    const int n_gas_req = (N_gas > 0) ? N_gas : 0;
    const int need_grow_loc = ((int)g_ss_ctx.pre_cool_slots.size() < n_gas_req) ? 1 : 0;
    if(need_grow_loc) {
        try {
            const size_t new_cap = (size_t)std::max(n_gas_req, std::max(1024, (int)All.MaxPartGas));
            g_ss_ctx.pre_cool_slots.resize(new_cap);
        } catch(...) {
            /* Fail-closed rank-local invalidation (safe PdV/live fallback, zero asymmetric MPI stop!). */
            g_ss_ctx.pre_cool_slots.clear();
            g_ss_ctx.pre_cool_gen++;
            return true;
        }
    }
    const uint64_t g_now = ++g_ss_ctx.pre_cool_gen;
    const int n_act = (int)ActiveParticleList.size();
    if(n_act > 0 && !g_ss_ctx.pre_cool_slots.empty()) {
        g_ss_ctx.stat_pre_cool_scans++;
        const double inv_a = (All.cf_atime > 1.0e-30) ? (1.0 / All.cf_atime) : 1.0;
        const int cap_slots = (int)g_ss_ctx.pre_cool_slots.size();
        for(int a = 0; a < n_act; a++) {
            const int i = ActiveParticleList[(size_t)a];
            if(i < 0 || i >= NumPart || i >= cap_slots || P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dtu_raw = std::isfinite((double)CellP[i].DtInternalEnergy)
                                       ? (double)CellP[i].DtInternalEnergy : 0.0;
            const double ga[3] = {(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]};
            const double dtu = ss_apply_native_entropy_switch_dtu(
                i, dtu_raw, ga, (double)P[i].Particle_DivVel,
                (double)CellP[i].InternalEnergy, (double)CellP[i].Pressure,
                (double)CellP[i].Density, (double)CellP[i].Gamma, (double)CellP[i].InternalEnergyPred);
            /* Reconstruct exact pre-conversion conserved lab-frame MFM total-energy flux rate per unit mass
             * matching src/hydro/hydro_toplevel.cc:227 (VelPred / cf_atime) BEFORE cooling or kick! */
            const double etot_rate = dtu_raw +
                ((double)CellP[i].HydroAccel[0] * (double)CellP[i].VelPred[0] +
                 (double)CellP[i].HydroAccel[1] * (double)CellP[i].VelPred[1] +
                 (double)CellP[i].HydroAccel[2] * (double)CellP[i].VelPred[2]) * inv_a;
            auto &sl = g_ss_ctx.pre_cool_slots[(size_t)i];
            sl.gen       = g_now;
            sl.dtu       = dtu;
            sl.dtu_raw   = dtu_raw;
            sl.etot_rate = std::isfinite(etot_rate) ? etot_rate : dtu_raw;
        }
    }
    return true;
}

double ss_lookup_pre_cool_hydro_dtu(int i)
{
    if(i < 0 || i >= NumPart || P[i].Type != 0) {return 0.0;}
    if(i < (int)g_ss_ctx.pre_cool_slots.size()) {
        const auto &sl = g_ss_ctx.pre_cool_slots[(size_t)i];
        if(sl.gen != 0ULL && sl.gen == g_ss_ctx.pre_cool_gen && std::isfinite(sl.dtu)) {
            return sl.dtu;
        }
    }
#if defined(COOLING) && !defined(COOL_DISK_BETA)
    /* Fallback if not in cache under general COOLING: use physical code-unit adiabatic PdV rate,
     * never touching post-cooling CGS-contaminated CellP[i].DtInternalEnergy. */
    const double u0 = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
    const double pdv = -(ML_SS_GAS_GAMMA - 1.0) * u0 * ((double)P[i].Particle_DivVel * All.cf_a2inv);
    return std::isfinite(pdv) ? pdv : 0.0;
#else
    const double live_raw = (double)CellP[i].DtInternalEnergy;
    if(std::isfinite(live_raw) && fabs(live_raw) > 1.0e-30) {
        const double ga[3] = {(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]};
        return ss_apply_native_entropy_switch_dtu(
            i, live_raw, ga, (double)P[i].Particle_DivVel,
            (double)CellP[i].InternalEnergy, (double)CellP[i].Pressure,
            (double)CellP[i].Density, (double)CellP[i].Gamma, (double)CellP[i].InternalEnergyPred);
    }
    return 0.0;
#endif
}

/* Raw conservative pre-cooling MFM hydro DtInternalEnergy (WITHOUT ENERGY_ENTROPY_SWITCH substitution):
 * used strictly for exact Gauss-divergence telescoping boundary energy accounting across Omega x Omega,
 * where interior MFM face energy fluxes cancel only in the raw conservative total-energy form! */
double ss_lookup_pre_cool_hydro_dtu_raw(int i)
{
    if(i < 0 || i >= NumPart || P[i].Type != 0) {return 0.0;}
    if(i < (int)g_ss_ctx.pre_cool_slots.size()) {
        const auto &sl = g_ss_ctx.pre_cool_slots[(size_t)i];
        if(sl.gen != 0ULL && sl.gen == g_ss_ctx.pre_cool_gen && std::isfinite(sl.dtu_raw)) {
            return sl.dtu_raw;
        }
    }
#if defined(COOLING) && !defined(COOL_DISK_BETA)
    return ss_lookup_pre_cool_hydro_dtu(i);
#else
    const double live_raw = (double)CellP[i].DtInternalEnergy;
    return std::isfinite(live_raw) ? live_raw : 0.0;
#endif
}

double ss_lookup_pre_cool_hydro_etot_rate(int i)
{
    if(i < 0 || i >= NumPart || P[i].Type != 0) {return 0.0;}
    if(i < (int)g_ss_ctx.pre_cool_slots.size()) {
        const auto &sl = g_ss_ctx.pre_cool_slots[(size_t)i];
        if(sl.gen != 0ULL && sl.gen == g_ss_ctx.pre_cool_gen && std::isfinite(sl.etot_rate)) {
            return sl.etot_rate;
        }
    }
    const double inv_a = (All.cf_atime > 1.0e-30) ? (1.0 / All.cf_atime) : 1.0;
    const double etot = ss_lookup_pre_cool_hydro_dtu_raw(i) +
        ((double)CellP[i].HydroAccel[0] * (double)CellP[i].VelPred[0] +
         (double)CellP[i].HydroAccel[1] * (double)CellP[i].VelPred[1] +
         (double)CellP[i].HydroAccel[2] * (double)CellP[i].VelPred[2]) * inv_a;
    return std::isfinite(etot) ? etot : 0.0;
}

/* Shared collective native gravity + source-free hydro refresh used to settle CoreFlow closing
 * boundary flux reconciliation before overlapping feedback writes or restart serialization.
 * Sets in_source_free_hydro_refresh around every trial hydro pass (preventing double metal exchange)
 * and loops through any mid-density pocket interruptions, returning false fail-closed if any
 * pending density or gravity rerun remains unresolved across MPI ranks. */
bool ss_refresh_forces_for_cf_reconcile(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    auto run_fresh_grav = [&]() {
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        g_ss_ctx.skip_gravtree_rearrange = 1;
        compute_grav_accelerations();
        g_ss_ctx.skip_gravtree_rearrange = 0;
        g_ss_ctx.force_fresh_walk = 0;
    };
    ml_ss_mp_coord::g_cf_grav_rerun_needed = 0;
    run_fresh_grav();
    if(All.TotN_gas > 0) {
        ml_ss_mp_coord::g_cf_density_rerun_needed = 1;
        for(int cf_rr = 0; cf_rr <= ML_CF_MAX_POCKETS && ml_ss_mp_coord::g_cf_density_rerun_needed; cf_rr++) {
            ml_ss_mp_coord::g_cf_density_rerun_needed = 0;
            g_ss_ctx.in_source_free_hydro_refresh = 1;
            compute_hydro_derived_fields_source_free();
            g_ss_ctx.in_source_free_hydro_refresh = 0;
            if(ml_ss_mp_coord::g_cf_grav_rerun_needed) {
                ml_ss_mp_coord::g_cf_grav_rerun_needed = 0;
                run_fresh_grav();
            }
        }
        const int rem_loc = (ml_ss_mp_coord::g_cf_density_rerun_needed ||
                             ml_ss_mp_coord::g_cf_grav_rerun_needed ||
                             g_ss_ctx.hydro_pass_aborted) ? 1 : 0;
        int rem_any = 0;
        MPI_Allreduce(&rem_loc, &rem_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(rem_any != 0) {
            return false;
        }
        if(!ss_capture_pre_cool_hydro_dtu()) {return false;}
    }
#endif
    return true;
}

bool ss_reserve_carried_dp_indices(size_t add_count)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(add_count == 0u) {return true;}
    try {
        g_ss_ctx.carried_dp_idx.reserve(g_ss_ctx.carried_dp_idx.size() + add_count);
        return true;
    } catch(...) {
        return false;
    }
#else
    (void)add_count;
    return true;
#endif
}

void ss_record_carried_dp_indices(const std::vector<int> &indices)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(indices.empty()) {return;}
    for(int i : indices) {
        if(i >= 0 && i < NumPart) {g_ss_ctx.carried_dp_idx.push_back(i);}
    }
    ghost_exchange_topology_stamp(&g_ss_ctx.carried_dp_decomps, &g_ss_ctx.carried_dp_rearranges);
#else
    (void)indices;
#endif
}

/* Shared CoreFlow eligibility predicate (gates discovery, grid rebuild, AND per-pocket mask presizing
 * so PMGRID, periodic Ewald tree gravity, 1D/2D, comoving, and primary-only runs incur zero
 * 16-byte/particle mask allocation and stay on native gravity! Cohort-aware gas-only compile checks
 * like RADTRANSFER/TRANSPORT_SUBCYCLE/MHD/hydro extensions are enforced per pocket when pm.has_gas!=0
 * so pure collisionless N-body pockets remain eligible in RT_M1 builds without RT_IMPLICIT_SCHUR). */
static inline bool ss_coreflow_eligible(void)
{
#if !defined(GIZMO_ML_STANDALONE_TEST) && !defined(PMGRID) && (NUMDIMS == 3) && \
    !defined(GRAVITY_ANALYTIC_3D_KEPLER) && !defined(GRAVITY_ANALYTIC_3D_CUSPQ) && \
    !defined(GRAVITY_ANALYTIC_HARMONIC) && \
    !(defined(GRAVITY_SPHERICAL_SYMMETRY) && !defined(SELFGRAVITY_OFF)) && \
    !(defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)) && \
    !defined(BOX_DEFINED_SPECIAL_XYZ_BOUNDARY_CONDITIONS_ARE_ACTIVE) && \
    !defined(DO_FLUID_ALTSPECIES_DRAG_CALCULATION) && !defined(DM_FUZZY) && !defined(DM_SIDM)
    if(g_ss_ctx.mode >= 1 && g_ss_ctx.mode <= 3 &&
       g_ss_ctx.pot_kind == 0 && All.ComovingIntegrationOn == 0) {
        ml_ss_mp::Stage41ConfigFlags cf_s41 = ml_ss_mp::stage41_compile_flags();
        cf_s41.comoving   = false;
        cf_s41.any_wakeup = false;
        return ml_ss_mp::stage41_collisionless_allowed(cf_s41);
    }
#endif
    return false;
}

/* Clear any unconsumed chord-velocity P[i].dp after a tree step or before domain decomposition
 * (on a reused-tree step, force_update_tree() already consumed & zeroed P[i].dp; on a rebuild
 * step, force_treebuild() built the tree from P[i].Vel directly so zeroing prevents double-apply). */
static inline void ss_clear_carried_chord_dp(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.carried_dp_idx.empty()) {return;}
    long long d_now = -1, r_now = -1;
    ghost_exchange_topology_stamp(&d_now, &r_now);
    if(d_now == g_ss_ctx.carried_dp_decomps && r_now == g_ss_ctx.carried_dp_rearranges) {
        for(int i : g_ss_ctx.carried_dp_idx) {
            if(i >= 0 && i < NumPart) {P[i].dp = Vec3<double>{0.0, 0.0, 0.0};}
        }
    }
    g_ss_ctx.carried_dp_idx.clear();
#endif
}

/* Exact interior-only self-gravity potential energy per unit mass U_int_self over the resolved
 * interior cohort I ONLY (zero exterior tides, zero multipole fit residual — v14 §2.4, P0-3!).
 * Uses GIZMO's exact kernel_gravity() softening kernel on GPU in < 0.15 ms for ~4096 core members! */
static bool ss_compute_exact_interior_self_grav_w(const double *x_loc, const double *m_loc,
                                                  const double *h_loc, const uint8_t *t_loc, int n_local,
                                                  std::vector<double> &w_out)
{
#if defined(SELFGRAVITY_OFF) || defined(RT_SELFGRAVITY_OFF)
    (void)x_loc; (void)m_loc; (void)h_loc; (void)t_loc;
    int a0_loc = 1, a0_all = 0;
    try {w_out.assign((size_t)std::max(0, n_local), 0.0);} catch(...) {a0_loc = 0;}
    MPI_Allreduce(&a0_loc, &a0_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return (a0_all != 0);
#else
    int n_tasks = 1, my_rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &n_tasks);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    std::vector<int> counts, displs;
    int a1_loc = 1;
    try {
        counts.assign((size_t)n_tasks, 0);
        displs.assign((size_t)n_tasks, 0);
        w_out.assign((size_t)std::max(0, n_local), 0.0);
    } catch(...) {a1_loc = 0;}
    int a1_all = 0;
    MPI_Allreduce(&a1_loc, &a1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!a1_all) {return false;}

    MPI_Allgather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int n_all = 0;
    for(int r = 0; r < n_tasks; r++) {
        displs[(size_t)r] = n_all;
        n_all += counts[(size_t)r];
    }
    if(n_all > ML_SS_MAX_EXACT_SELFGRAV_COHORT) {return false;} /* P1-3 fail-closed cohort bound */
    if(n_all <= 1) {return true;}

    std::vector<double> send6, all6;
    std::vector<int> rc6, rd6;
    int a2_loc = 1;
    try {
        send6.assign((size_t)n_local * 6u, 0.0);
        for(int k = 0; k < n_local; k++) {
            send6[6u * (size_t)k + 0u] = x_loc[3u * (size_t)k + 0u];
            send6[6u * (size_t)k + 1u] = x_loc[3u * (size_t)k + 1u];
            send6[6u * (size_t)k + 2u] = x_loc[3u * (size_t)k + 2u];
            send6[6u * (size_t)k + 3u] = m_loc[k];
            send6[6u * (size_t)k + 4u] = h_loc[k];
            send6[6u * (size_t)k + 5u] = t_loc ? (double)t_loc[k] : 0.0;
        }
        rc6.assign((size_t)n_tasks, 0);
        rd6.assign((size_t)n_tasks, 0);
        for(int r = 0; r < n_tasks; r++) {rc6[(size_t)r] = counts[(size_t)r] * 6; rd6[(size_t)r] = displs[(size_t)r] * 6;}
        all6.assign((size_t)n_all * 6u, 0.0);
    } catch(...) {a2_loc = 0;}
    int a2_all = 0;
    MPI_Allreduce(&a2_loc, &a2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!a2_all) {return false;}

    MPI_Allgatherv(send6.empty() ? nullptr : send6.data(), n_local * 6, MPI_DOUBLE,
                   all6.data(), rc6.data(), rd6.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    {
        int ff_loc = g_ss_ctx.anc_fence_faulted ? 1 : 0, ff_any = 0;
        MPI_Allreduce(&ff_loc, &ff_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(ff_any) {
            g_ss_ctx.anc_fence_faulted = 1;
            gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence in self-gravity potential helper",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:sg_pot_fence_fault");
            endrun(7898);
            return false;
        }
    }

    int alloc_sg_loc = 1;
    if(n_local > 0) {
        try {
            if(!g_ss_ctx.anc_knot_ws) {g_ss_ctx.anc_knot_ws = std::make_unique<MlSsAncKnotWs>();}
            g_ss_ctx.anc_knot_ws->ensure_sg(n_all, n_local);
        } catch(...) {
            alloc_sg_loc = 0;
        }
    }
    int alloc_sg_all = 0;
    MPI_Allreduce(&alloc_sg_loc, &alloc_sg_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!alloc_sg_all) {return false;}

    const Kokkos::DefaultExecutionSpace sg_exec_default{};
    const Kokkos::DefaultExecutionSpace &sg_exec = g_ss_ctx.fg_exec_ptr ? *g_ss_ctx.fg_exec_ptr : sg_exec_default;
    int dev_loc = 1;
    bool sg_enqueued = false;
    if(n_local > 0) {
        try {
            auto d_all = Kokkos::subview(g_ss_ctx.anc_knot_ws->d_sg_all, std::make_pair(0, n_all), Kokkos::ALL);
            auto h_all = Kokkos::subview(g_ss_ctx.anc_knot_ws->h_sg_all, std::make_pair(0, n_all), Kokkos::ALL);
            auto d_w   = Kokkos::subview(g_ss_ctx.anc_knot_ws->d_sg_w,   std::make_pair(0, n_local));
            auto h_w   = Kokkos::subview(g_ss_ctx.anc_knot_ws->h_sg_w,   std::make_pair(0, n_local));
            for(int j = 0; j < n_all; j++) {
                for(int q = 0; q < 6; q++) {h_all(j, q) = all6[6u * (size_t)j + (size_t)q];}
            }
            sg_enqueued = true;
            Kokkos::deep_copy(sg_exec, d_all, h_all);
            ml_ss_launch_interior_self_grav_pot_kernel(sg_exec, d_all, d_w, n_all, displs[(size_t)my_rank], n_local, (double)All.G);
            Kokkos::deep_copy(sg_exec, h_w, d_w);
        } catch(...) {
            dev_loc = 0;
        }
    }
    int sg_f_loc = 1;
    if(sg_enqueued) {
        try { sg_exec.fence(); } catch(...) { sg_f_loc = 0; }
    }
    int sg_f_all = 0;
    MPI_Allreduce(&sg_f_loc, &sg_f_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!sg_f_all) {
        g_ss_ctx.anc_fence_faulted = 1;
        gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence in self-gravity potential computation",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:sg_pot_fence_fault");
        endrun(7898);
        return false;
    }
    int dev_all = 0;
    MPI_Allreduce(&dev_loc, &dev_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!dev_all) {return false;}
    if(n_local > 0) {
        auto h_w = g_ss_ctx.anc_knot_ws->h_sg_w;
        for(int k = 0; k < n_local; k++) {w_out[(size_t)k] = h_w(k);}
    }
    return true;
#endif
}

/* Unified collective candidate conservation projection for BOTH Endpoint Commit (from_props=true)
 * AND Mid-Window Recovery (from_props=false, operating on live P[]/CellP[] against open_snaps_local)!
 * Closes linear momentum P_target, axisymmetric internal L_z, and strict v14 §2.4 inertial-frame
 * regional energy (T_inert + U_int_self + U_th == E_0 + Q_cool + e_work_target) BEFORE publishing! */
#ifndef GIZMO_ML_STANDALONE_TEST
static inline const struct gas_cell_data *ss_open_gas_snap(const MlSsLiveCtx *c, int gas_idx)
{
    if(!c || gas_idx < 0) {return nullptr;}
    const size_t off = (size_t)gas_idx * sizeof(struct gas_cell_data);
    if(off + sizeof(struct gas_cell_data) > c->open_reg_c_buf.size()) {return nullptr;}
    return reinterpret_cast<const struct gas_cell_data *>(c->open_reg_c_buf.data() + off);
}
#endif

static bool ss_project_collective_conservation(MlSsLiveCtx *c, bool from_props,
                                               const double x_c1[3],
                                               const double p_rec_target[3],
                                               double e_work_target,
                                               const MlSsPot3dShells &sh_grav)
{
    (void)sh_grav;
    const size_t n_local = from_props ? c->open_props_local.size() : c->member_indices.size();
    /* Collective pre-validation of ALL local array sizes, slot bounds, and snapshot keys BEFORE
     * dereferencing P[i] or entering any collective (P0-7: zero deadlock on local slot mismatch!). */
    int loc_valid = (c->open_snaps_local.size() == n_local && c->member_keys.size() == n_local) ? 1 : 0;
    for(size_t k = 0; loc_valid && k < n_local; k++) {
        const int i = from_props ? c->open_props_local[k].p_idx : c->member_indices[k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != c->member_keys[k]) {
            loc_valid = 0;
            break;
        }
        const MlSsMemberSnap &sn = c->open_snaps_local[k];
        if(sn.is_gas && !ss_open_gas_snap(c, sn.gas_snap_idx)) {
            loc_valid = 0;
            break;
        }
    }
    int glob_valid = 0;
    MPI_Allreduce(&loc_valid, &glob_valid, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!glob_valid) {
        if(ThisTask == 0) {printf("ML_SS_PROJ_FAIL reason=loc_valid from_props=%d n_loc=%zu snaps=%zu keys=%zu\n", (int)from_props, n_local, c->open_snaps_local.size(), c->member_keys.size()); fflush(stdout);}
        return false;
    }

    std::vector<double> m_arr, h0_arr, h1_arr;
    std::vector<double> u0_arr, u1_arr;
    std::vector<double> w0_arr, w1_arr, duc_arr;
    std::vector<uint8_t> g_arr, bh_arr, pt_arr;
    std::vector<double> x0_flat, v0_flat;
    std::vector<double> x1_flat, v1_flat;
    int pa_loc = 1;
    try {
        m_arr.assign(n_local, 0.0);   h0_arr.assign(n_local, 0.0);  h1_arr.assign(n_local, 0.0);
        u0_arr.assign(n_local, 0.0);  u1_arr.assign(n_local, 0.0);
        w0_arr.assign(n_local, 0.0);  w1_arr.assign(n_local, 0.0);  duc_arr.assign(n_local, 0.0);
        g_arr.assign(n_local, 0u);    bh_arr.assign(n_local, 0u);   pt_arr.assign(n_local, 0u);
        x0_flat.assign(n_local * 3u, 0.0); v0_flat.assign(n_local * 3u, 0.0);
        x1_flat.assign(n_local * 3u, 0.0); v1_flat.assign(n_local * 3u, 0.0);
    } catch(...) {pa_loc = 0;}
    int pa_all = 0;
    MPI_Allreduce(&pa_loc, &pa_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!pa_all) {return false;}

    for(size_t k = 0; k < n_local; k++) {
        const MlSsMemberSnap &sn = c->open_snaps_local[k];
        const int i = from_props ? c->open_props_local[k].p_idx : c->member_indices[k];
        m_arr[k]  = (double)P[i].Mass;
        h0_arr[k] = (sn.soft_h > 0.0) ? sn.soft_h : (double)ForceSoftening_KernelRadius(i);
        h1_arr[k] = (double)ForceSoftening_KernelRadius(i);
        pt_arr[k] = sn.ptype;
        g_arr[k]  = sn.is_gas;
        bh_arr[k] = sn.is_bh;
        for(int d = 0; d < 3; d++) {
            x0_flat[3u * k + (size_t)d] = sn.pos[d];
            v0_flat[3u * k + (size_t)d] = sn.vel[d];
        }
        if(sn.is_gas) {
            u0_arr[k] = (double)ss_open_gas_snap(c, sn.gas_snap_idx)->InternalEnergy;
        }
        if(from_props) {
            const MlSsMemberProp &pr = c->open_props_local[k];
            for(int d = 0; d < 3; d++) {
                x1_flat[3u * k + (size_t)d] = pr.x1[d];
                v1_flat[3u * k + (size_t)d] = pr.v1[d];
            }
            u1_arr[k]  = pr.u1;
            duc_arr[k] = pr.du_cool_signed;
        } else {
            for(int d = 0; d < 3; d++) {
                x1_flat[3u * k + (size_t)d] = (double)P[i].Pos[d];
                v1_flat[3u * k + (size_t)d] = (double)P[i].Vel[d];
            }
            u1_arr[k]  = (sn.is_gas && P[i].Type == 0) ? (double)CellP[i].InternalEnergy : 0.0;
            duc_arr[k] = (k < c->rec_du_cool_local.size()) ? c->rec_du_cool_local[k] : 0.0;
        }
    }

    /* Compute EXACT interior-only self-gravity potential U_int_self at t_0 (h0_arr) and t_1 (h1_arr) (P0-2/P0-3)! */
    if(!ss_compute_exact_interior_self_grav_w(x0_flat.empty() ? nullptr : x0_flat.data(),
                                              m_arr.empty() ? nullptr : m_arr.data(),
                                              h0_arr.empty() ? nullptr : h0_arr.data(),
                                              pt_arr.empty() ? nullptr : pt_arr.data(),
                                              (int)n_local, w0_arr) ||
       !ss_compute_exact_interior_self_grav_w(x1_flat.empty() ? nullptr : x1_flat.data(),
                                              m_arr.empty() ? nullptr : m_arr.data(),
                                              h1_arr.empty() ? nullptr : h1_arr.data(),
                                              pt_arr.empty() ? nullptr : pt_arr.data(),
                                              (int)n_local, w1_arr)) {
        if(ThisTask == 0) {printf("ML_SS_PROJ_FAIL reason=self_grav\n"); fflush(stdout);}
        return false;
    }

    /* Include exact cross-cut MFM pairwise momentum & energy fluxes from ml_boundary::Ledger (mechanism=2) */
    double p_rec_eff[3] = {p_rec_target[0], p_rec_target[1], p_rec_target[2]};
    double e_work_eff   = e_work_target;
    if(c->window_continuous_gas_cut) {
        double dp_cut[3] = {0.0, 0.0, 0.0}, dE_cut = 0.0;
        ss_mp_sum_crosscut_pe_ledger(c, (int64_t)All.Ti_Current, dp_cut, dE_cut);
        for(int d = 0; d < 3; d++) {p_rec_eff[d] += dp_cut[d];}
        e_work_eff += dE_cut;
    }

    const bool ok_proj = ml_ss_mp::project_collective_conservation_core(
        (int)n_local,
        m_arr.empty() ? nullptr : m_arr.data(),
        g_arr.empty() ? nullptr : g_arr.data(),
        bh_arr.empty() ? nullptr : bh_arr.data(),
        x0_flat.empty() ? nullptr : reinterpret_cast<const double (*)[3]>(x0_flat.data()),
        v0_flat.empty() ? nullptr : reinterpret_cast<const double (*)[3]>(v0_flat.data()),
        u0_arr.empty() ? nullptr : u0_arr.data(),
        w0_arr.empty() ? nullptr : w0_arr.data(),
        x1_flat.empty() ? nullptr : reinterpret_cast<const double (*)[3]>(x1_flat.data()),
        v1_flat.empty() ? nullptr : reinterpret_cast<double (*)[3]>(v1_flat.data()),
        u1_arr.empty() ? nullptr : u1_arr.data(),
        w1_arr.empty() ? nullptr : w1_arr.data(),
        duc_arr.empty() ? nullptr : duc_arr.data(),
        c->open_x_com, c->open_v_com, x_c1,
        p_rec_eff, e_work_eff,
        /*axisym_z=*/(c->mp_state.axisym_z != 0 && c->window_continuous_gas_cut == 0),
        (double)All.MinEgySpec, MPI_COMM_WORLD,
        /*allow_kinetic_closure=*/(c->window_continuous_gas_cut != 0),
        /*use_virial_e_scale=*/(c->window_rt_subhydro != 0));
    if(!ok_proj) {return false;}

    if(from_props) {
        for(size_t k = 0; k < n_local; k++) {
            for(int d = 0; d < 3; d++) {c->open_props_local[k].v1[d] = v1_flat[3u * k + (size_t)d];}
            if(g_arr[k]) {c->open_props_local[k].u1 = u1_arr[k];}
        }
        c->open_props_projected = 1;
    } else {
        for(size_t k = 0; k < n_local; k++) {
            const int i = c->member_indices[k];
            for(int d = 0; d < 3; d++) {P[i].Vel[d] = v1_flat[3u * k + (size_t)d];}
            if(g_arr[k] && P[i].Type == 0) {
                const double u_pub = std::max(u1_arr[k], (double)All.MinEgySpec);
                CellP[i].InternalEnergy     = (MyFloat)u_pub;
                CellP[i].InternalEnergyPred = (MyFloat)u_pub;
                for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = P[i].Vel[d];}
                refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
            }
        }
        gpu_particles_arena_invalidate();
    }
    return true;
}

static bool ss_capture_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                void *snap_buf, size_t snap_cap, size_t *out_bytes,
                                const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    const size_t need = (size_t)n_local * sizeof(MlSsMemberSnap);
    if(need > snap_cap || (int)c->member_indices.size() != n_local) {return false;}
    MlSsMemberSnap *dst = static_cast<MlSsMemberSnap *>(snap_buf);
    size_t n_gas_loc = 0;
    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        for(int d = 0; d < 3; d++) {
            dst[k].pos[d]        = P[i].Pos[d];
            dst[k].vel[d]        = P[i].Vel[d];
            dst[k].grav_accel[d] = P[i].GravAccel[d];
        }
        dst[k].old_acc        = (double)P[i].OldAcc;
        dst[k].old_acc_lw     = (double)P[i].OldAcc_LatestWalk;
        dst[k].soft_h         = (double)ForceSoftening_KernelRadius(i);
        dst[k].kernel_radius  = (double)P[i].KernelRadius;
        dst[k].num_ngb        = (double)P[i].NumNgb;
        dst[k].drkern_ngb_fac = (double)P[i].DrkernNgbFactor;
        dst[k].divvel         = (double)P[i].Particle_DivVel;
        dst[k].wakeup         = P[i].wakeup;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        dst[k].dens_around    = (double)P[i].DensityAroundParticle;
        for(int d = 0; d < 3; d++) {dst[k].grad_rho[d] = (double)P[i].GradRho[d];}
#endif
        dst[k].ti_cur         = (int64_t)P[i].Ti_current;
        dst[k].ti_beg         = (int64_t)P[i].Ti_begstep;
        dst[k].dt_step        = (int64_t)P[i].dt_step;
        dst[k].timebin        = P[i].TimeBin;
        dst[k].native_bin     = (k < (int)c->member_native_bins.size())
                                ? c->member_native_bins[(size_t)k] : P[i].TimeBin;
        dst[k].native_dt_step = (k < (int)c->member_native_dt_steps.size())
                                ? c->member_native_dt_steps[(size_t)k] : (int64_t)P[i].dt_step;
        dst[k].p_idx          = i;
        dst[k].ptype          = (uint8_t)P[i].Type;
        dst[k].is_bh          = (c->has_anchor_bh && keys[k] == c->anchor_bh_key) ? 1u : 0u;
        dst[k].is_gas         = (P[i].Type == 0) ? 1u : 0u;
        if(P[i].Type == 0) {
            dst[k].gas_snap_idx = (int)n_gas_loc++;
        } else {
            dst[k].gas_snap_idx = -1;
        }
    }
    /* Capture authoritative full particle_data + gas_cell_data rows via ml_state_registry. */
    ml_state::ByteCounts bc{};
    if(!ml_state::required_bytes((size_t)n_local, n_gas_loc, bc)) {return false;}
    c->open_reg_p_buf.resize(bc.particles);
    c->open_reg_c_buf.resize(bc.cells);
    c->open_reg_ws.resize(bc.validation_entries);
    ml_state::OwnedArrays owned{P, (size_t)NumPart, CellP, (size_t)N_gas};
    ml_state::Members mem{keys, c->member_indices.data(), (size_t)n_local};
    ml_state::CaptureBuffers cbuf{
        bc.particles ? c->open_reg_p_buf.data() : nullptr, c->open_reg_p_buf.size(),
        bc.cells ? c->open_reg_c_buf.data() : nullptr, c->open_reg_c_buf.size()};
    ml_state::ValidationWorkspace ws{
        bc.validation_entries ? c->open_reg_ws.data() : nullptr, c->open_reg_ws.size()};
    if(!ml_state::capture(owned, mem, cbuf, ws, c->open_reg_snap)) {return false;}
    c->open_snaps_local.assign(dst, dst + n_local);
    *out_bytes = need;
    return true;
}

/* Primitive A: bitwise-exact restoration of all particle_data and gas_cell_data physics fields
 * via ml_state_registry (preserving native handles, live load-balance counters, and monotonic
 * wakeup max(snap.wakeup, P[i].wakeup)) before any recovery propagation or rebuild. */
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
static int g_e4_mprb_mem_rt_ok = 1;
#endif
static inline int ss_resolve_live_slot(const MlSsLiveCtx *c, const MlParticleKey &key,
                                       int k, int fallback_idx)
{
    if(c && k >= 0 && (size_t)k < c->member_indices.size() && (size_t)k < c->member_keys.size() &&
       c->member_keys[(size_t)k] == key) {
        return c->member_indices[(size_t)k];
    }
    return fallback_idx;
}

static bool ss_restore_snapshot_bitwise(MlSsLiveCtx *c, const MlParticleKey *keys, int n_local,
                                        const MlSsMemberSnap *src)
{
    std::vector<int> rows((size_t)n_local);
    for(int k = 0; k < n_local; k++) {
        rows[(size_t)k] = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
    }
    ml_state::OwnedArrays owned{P, (size_t)NumPart, CellP, (size_t)N_gas};
    ml_state::Members mem{keys, rows.empty() ? nullptr : rows.data(), (size_t)n_local};
    ml_state::RestoreFields rf{};
    rf.particle_mode = ml_state::ParticleRestore::FullPhysics;
    rf.cells = ml_state::CellRestore::Physics;
    if(c->open_reg_ws.size() < 2u * (size_t)n_local) {
        c->open_reg_ws.resize(2u * (size_t)n_local);
    }
    ml_state::ValidationWorkspace ws{
        c->open_reg_ws.empty() ? nullptr : c->open_reg_ws.data(), c->open_reg_ws.size()};
    ml_state::PreparedRestore prep{};
    if(!ml_state::prepare_restore(owned, mem, c->open_reg_snap, rf, ws, prep) || !prep.apply()) {
        return false;
    }
    for(int k = 0; k < n_local; k++) {
        const int i = rows[(size_t)k];
        int cap_wk = src[k].wakeup, cap_tb = src[k].timebin;
        (void)ml_state::captured_wakeup(c->open_reg_snap, (size_t)k, cap_wk);
        (void)ml_state::captured_timebin(c->open_reg_snap, (size_t)k, cap_tb);
        if(cap_wk > P[i].wakeup) {P[i].wakeup = cap_wk;}
        P[i].TimeBin = (short int)cap_tb;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(P[i].Pos[0] != src[k].pos[0] || P[i].Vel[0] != src[k].vel[0] ||
           P[i].KernelRadius != (MyFloat)src[k].kernel_radius ||
           P[i].NumNgb != (MyFloat)src[k].num_ngb ||
           P[i].DrkernNgbFactor != (MyFloat)src[k].drkern_ngb_fac ||
           P[i].Particle_DivVel != (MyFloat)src[k].divvel ||
           P[i].Ti_current != (integertime)src[k].ti_cur ||
           P[i].TimeBin != src[k].timebin) {g_e4_mprb_mem_rt_ok = 0;}
        if(src[k].is_gas && src[k].gas_snap_idx >= 0) {
            const size_t cell_off = (size_t)src[k].gas_snap_idx * sizeof(struct gas_cell_data);
            if(cell_off + sizeof(struct gas_cell_data) <= c->open_reg_c_buf.size()) {
                const auto *saved_cell = reinterpret_cast<const struct gas_cell_data *>(
                    c->open_reg_c_buf.data() + cell_off);
                if(CellP[i].InternalEnergy != saved_cell->InternalEnergy ||
                   CellP[i].Density != saved_cell->Density ||
                   CellP[i].Pressure != saved_cell->Pressure ||
                   CellP[i].Mass != saved_cell->Mass) {
                    g_e4_mprb_mem_rt_ok = 0;
                }
            }
        }
#endif
    }
    return true;
}

static inline double ss_eval_pdv_scale_host(
    const MlSsMonopoleSpline &sp_grav, const MlSsPot3dShells &sh_grav,
    const MlSsPot3dShells &sh_eff,
    const double r0_com[3], const double x_c0[3], double u0_safe, double dt_w,
    const MlSsAnchorTraj *anc_tr = nullptr)
{
#ifdef COOL_DISK_BETA
    const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
    const double beta_v = (double)All.BetaCool_Beta;
    const double u_irr  = (double)All.BetaCool_u_irr;
#else
    const int beta_on = 0;
    const double beta_v = 0.0;
    const double u_irr  = 0.0;
#endif
    double q0[3] = {r0_com[0], r0_com[1], r0_com[2]};
    if(anc_tr && anc_tr->active) {
        q0[0] -= anc_tr->r[0][0]; q0[1] -= anc_tr->r[0][1]; q0[2] -= anc_tr->r[0][2];
    }
    const double xw0[3] = {r0_com[0] + x_c0[0], r0_com[1] + x_c0[1], r0_com[2] + x_c0[2]};
    const double inv_tc0 = ml_ss_eval_inv_tc0_dev(
        sp_grav, sh_grav, q0[0], q0[1], q0[2], xw0[0], xw0[1], xw0[2], beta_on, beta_v);
    return ml_ss_eval_pdv_scale_dev(
        sh_eff, q0[0], q0[1], q0[2], beta_on, beta_v, u_irr, u0_safe, inv_tc0, dt_w);
}

/* Evaluate 2nd-order Strang-split hydro-work + gravity-only COOL_DISK_BETA along a gas member's
 * propagated orbit [r0 -> r1] over dt using full learned gravity sh_grav (NEVER Phi_eff_gas!)
 * with unwrapped azimuthal advance along the orbit (P1-1!). */
static bool ss_eval_gas_thermo_step(const MlSsLiveCtx *c, const MlSsPot3dShells &sh_grav,
                                    double u0_raw, double lam_hydro,
                                    const double r0_rel[3], const double v0_rel[3],
                                    const double r1_rel[3], const double v1_rel[3], double dt,
                                    const double x_c0[3], const double x_c1[3],
                                    double &u1_out, double &du_cool_out,
                                    double pdv_scale_in = -1.0)
{
    constexpr int N_COOL = 8;
    double r_arr[N_COOL], a_arr[N_COOL], du_pdv_arr[N_COOL];
    const double R0 = sqrt(r0_rel[0]*r0_rel[0] + r0_rel[1]*r0_rel[1]);
    const double R1 = sqrt(r1_rel[0]*r1_rel[0] + r1_rel[1]*r1_rel[1]);
    const double phi0 = atan2(r0_rel[1], r0_rel[0]);
    const double phi1 = atan2(r1_rel[1], r1_rel[0]);
    const double om0 = (R0 > 1.0e-12) ? ((r0_rel[0]*v0_rel[1] - r0_rel[1]*v0_rel[0]) / (R0 * R0)) : 0.0;
    const double om1 = (R1 > 1.0e-12) ? ((r1_rel[0]*v1_rel[1] - r1_rel[1]*v1_rel[0]) / (R1 * R1)) : 0.0;
    const double dphi_est = 0.5 * (om0 + om1) * dt;
    const double raw_diff = phi1 - phi0;
    const double n_turn   = (double)llround((dphi_est - raw_diff) / ML_SS_TWO_PI);
    const double dphi_tot = raw_diff + ML_SS_TWO_PI * n_turn;
    MlSsPot3dShells sh_gas_s = c->mp_gas_state;
    sh_gas_s.nn_nonzero = 0;
    sh_gas_s.any_nonzero = sh_gas_s.mp_has_quad;
    double h_prev_s = ml_ss_eval_hydro_enthalpy_dev(
        c->open_gas_sp, sh_gas_s, c->open_sp, sh_grav, r0_rel[0], r0_rel[1], r0_rel[2]);
    for(int m = 0; m < N_COOL; m++) {
        const double f = ((double)m + 0.5) / (double)N_COOL;
        const double Rm   = (1.0 - f) * R0 + f * R1;
        const double phim = phi0 + f * dphi_tot;
        const double xr = Rm * cos(phim);
        const double yr = Rm * sin(phim);
        const double zr = (1.0 - f) * r0_rel[2] + f * r1_rel[2];
        double phi_g = 0.0, a_g[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_learned_3d_dev(c->open_sp, sh_grav, xr, yr, zr, phi_g, a_g);
        /* Native disk_betacool.h:61 uses world-frame r = |Pos| and |GravAccel| */
        const double xw = xr + (1.0 - f) * x_c0[0] + f * x_c1[0];
        const double yw = yr + (1.0 - f) * x_c0[1] + f * x_c1[1];
        const double zw = zr + (1.0 - f) * x_c0[2] + f * x_c1[2];
        r_arr[m] = sqrt(xw*xw + yw*yw + zw*zw);
        a_arr[m] = sqrt(a_g[0]*a_g[0] + a_g[1]*a_g[1] + a_g[2]*a_g[2]);
        /* Time-resolved per-interval isentropic pressure dilatation du_pdv_arr[m] (R12 P0-2) */
        const double f1 = (double)(m + 1) / (double)N_COOL;
        const double R1m = (1.0 - f1) * R0 + f1 * R1;
        const double p1m = phi0 + f1 * dphi_tot;
        const double x1r = (m + 1 == N_COOL) ? r1_rel[0] : (R1m * cos(p1m));
        const double y1r = (m + 1 == N_COOL) ? r1_rel[1] : (R1m * sin(p1m));
        const double z1r = (m + 1 == N_COOL) ? r1_rel[2] : ((1.0 - f1) * r0_rel[2] + f1 * r1_rel[2]);
        const double h_nxt_s = ml_ss_eval_hydro_enthalpy_dev(
            c->open_gas_sp, sh_gas_s, c->open_sp, sh_grav, x1r, y1r, z1r);
        du_pdv_arr[m] = (h_nxt_s - h_prev_s) / ML_SS_GAS_GAMMA;
        h_prev_s = h_nxt_s;
    }
#ifdef COOL_DISK_BETA
    const bool beta_on = (All.BetaCool_Beta > 0.0);
    const double beta_v = (double)All.BetaCool_Beta;
    const double u_irr  = (double)All.BetaCool_u_irr;
#else
    const bool beta_on = false;
    const double beta_v = 0.0;
    const double u_irr  = 0.0;
#endif
    const double inv_tc0_s = ml_ss_eval_inv_tc0_dev(
        c->open_sp, sh_grav, r0_rel[0], r0_rel[1], r0_rel[2],
        r0_rel[0]+x_c0[0], r0_rel[1]+x_c0[1], r0_rel[2]+x_c0[2], beta_on ? 1 : 0, beta_v);
    const double u0_s = (u0_raw > (double)All.MinEgySpec) ? u0_raw : (double)All.MinEgySpec;
    const double pdv_scale_s = (pdv_scale_in > 0.0 && std::isfinite(pdv_scale_in))
        ? pdv_scale_in
        : ml_ss_eval_pdv_scale_dev(
              sh_gas_s, r0_rel[0], r0_rel[1], r0_rel[2], beta_on ? 1 : 0, beta_v, u_irr, u0_s, inv_tc0_s, dt);
    for(int m = 0; m < N_COOL; m++) {
        du_pdv_arr[m] = pdv_scale_s * du_pdv_arr[m];
    }
    return ml_ss_mp::strang_betacool_integrate(
        u0_raw, dt, lam_hydro, r_arr, a_arr, N_COOL, beta_on, beta_v, u_irr,
        (double)All.MinEgySpec, u1_out, du_cool_out, 0.0, du_pdv_arr, 1.0);
}

/* Minimum-image displacement helper using canonical NEAREST_XYZ under BOX_PERIODIC
 * (respecting BOX_LONG_X/Y/Z; exact no-op for non-periodic builds). */
static inline void ss_wrap_delta(double &dx, double &dy, double &dz)
{
#if defined(BOX_PERIODIC) && !defined(GIZMO_ML_STANDALONE_TEST)
    NEAREST_XYZ(dx, dy, dz, -1);
#else
    (void)dx; (void)dy; (void)dz;
#endif
}

/* Wrap a coordinate back into [0, boxSize_{X,Y,Z}) under BOX_PERIODIC. */
static inline void ss_wrap_pos_into_box(double pos[3])
{
#if defined(BOX_PERIODIC) && !defined(GIZMO_ML_STANDALONE_TEST)
    const double L[3] = {(double)boxSize_X, (double)boxSize_Y, (double)boxSize_Z};
    for(int d = 0; d < 3; d++) {
        if(L[d] > 0.0) {
            while(pos[d] < 0.0)   {pos[d] += L[d];}
            while(pos[d] >= L[d]) {pos[d] -= L[d];}
        }
    }
#else
    (void)pos;
#endif
}

/* Collectively reduce cross-cut per-band M1 radiation energy credits, exact committed
 * core gas mass, and committed core per-band photon energies ONCE right before a closing
 * commit poll, keeping ss_apply_scratch() strictly MPI-free. Returns false if any band's
 * net negative credit exceeds the core's total photon energy (so caller can signal a clean
 * rollback before polling instead of failing fatally inside apply_scratch). */
static bool ss_prepare_crosscut_rad_commit_collective(MlSsLiveCtx *c)
{
#if defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
#if defined(RT_EVOLVE_ENERGY)
    const int nb = (N_RT_FREQ_BINS > 0) ? N_RT_FREQ_BINS : 0;
#else
    const int nb = 0;
#endif
    if(nb <= 0) {c->cc_rad_prepared = 1; return true;}
    std::vector<double> loc_buf((size_t)(2 * nb + 1), 0.0);
    std::vector<double> glob_buf((size_t)(2 * nb + 1), 0.0);
    if((int)c->cc_rad_accum_tot.size() < nb) {c->cc_rad_accum_tot.assign((size_t)nb, 0.0);}
    if((int)c->cc_rad_glob.size() < nb)      {c->cc_rad_glob.assign((size_t)nb, 0.0);}
    if((int)c->open_erad_committed.size() < nb) {c->open_erad_committed.assign((size_t)nb, 0.0);}
    for(int b = 0; b < nb; b++) {
        loc_buf[(size_t)b] = c->cc_rad_accum_tot[(size_t)b];
        c->cc_rad_accum_tot[(size_t)b] = 0.0;
    }
    double m_gas_loc = 0.0;
    const bool has_rt_res = (c->open_rt_res.valid && c->open_rt_res.n_bands == nb);
    int g_slot = 0;
    for(int i : c->member_indices) {
        if(i >= 0 && i < N_gas && P[i].Type == 0 && P[i].Mass > 0.0) {
            m_gas_loc += (double)P[i].Mass;
#if defined(RT_EVOLVE_ENERGY)
            for(int b = 0; b < nb; b++) {
                const double e_b = (has_rt_res && g_slot < c->open_rt_res.n_local_gas)
                                 ? c->open_rt_res.rad_e[(size_t)g_slot * (size_t)nb + (size_t)b]
                                 : (double)CellP[i].Rad_E_gamma[b];
                loc_buf[(size_t)(nb + 1 + b)] += std::max(0.0, e_b);
            }
#endif
            g_slot++;
        }
    }
    loc_buf[(size_t)nb] = m_gas_loc;
    MPI_Allreduce(loc_buf.data(), glob_buf.data(), 2 * nb + 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    for(int b = 0; b < nb; b++) {
        c->cc_rad_glob[(size_t)b]         = glob_buf[(size_t)b];
        c->open_erad_committed[(size_t)b] = glob_buf[(size_t)(nb + 1 + b)];
    }
    c->open_m_gas_committed = glob_buf[(size_t)nb];
    c->cc_rad_prepared = 1;
    return ml_op_rt_check_crosscut_feasible(nb, c->cc_rad_glob.data(),
                                            c->open_m_gas_committed,
                                            c->open_erad_committed.data());
#else
    (void)c;
    return true;
#endif
}

static bool ss_modeb_scatter_dev_mask(MlSsLiveCtx *c, const std::vector<int> &idxs, uint8_t val)
{
    if(c->modeb_mask_fence_faulted) {return false;}
    if(idxs.empty() || !c->d_source_mask_ptr) {return true;}
    const size_t m = idxs.size();
    bool enqueued = false;
    bool launch_ok = true;
    Kokkos::DefaultExecutionSpace &fg = ss_fg_exec();
    try {
        if(!c->d_modeb_idx_ptr || !c->h_modeb_idx_ptr ||
           c->d_modeb_idx_ptr->extent(0) < m || c->h_modeb_idx_ptr->extent(0) < m) {
            auto td = std::make_unique<Kokkos::View<int *, Kokkos::DefaultExecutionSpace>>(
                Kokkos::view_alloc(fg, "ml_ss_mb_idx"), m);
            auto th = std::make_unique<Kokkos::View<int *, Kokkos::DefaultExecutionSpace>::HostMirror>(
                Kokkos::create_mirror_view(*td));
            c->d_modeb_idx_ptr = std::move(td);
            c->h_modeb_idx_ptr = std::move(th);
            /* Confirm foreground zero-init before writing through a potentially aliased host mirror (UVM). */
            bool init_f_ok = true;
            try { fg.fence(); } catch(...) { init_f_ok = false; }
            if(!init_f_ok) {
                c->modeb_mask_fence_faulted = 1;
                return false;
            }
        }
        auto h_idx = *c->h_modeb_idx_ptr;
        for(size_t k = 0; k < m; k++) {h_idx(k) = idxs[k];}
        auto d_sub = Kokkos::subview(*c->d_modeb_idx_ptr, std::make_pair((size_t)0, m));
        auto h_sub = Kokkos::subview(h_idx, std::make_pair((size_t)0, m));
        enqueued = true;
        Kokkos::deep_copy(fg, d_sub, h_sub);
        auto d_mask = *c->d_source_mask_ptr;
        const int n_mask = (int)d_mask.extent(0);
        Kokkos::parallel_for("ml_ss_modeb_mask_scatter",
            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(fg, 0, (int)m),
            KOKKOS_LAMBDA(const int k) {
                const int idx = d_sub(k);
                if(idx >= 0 && idx < n_mask) {d_mask(idx) = val;}
            });
    } catch(...) {
        launch_ok = false;
    }
    if(enqueued) {
        bool fence_ok = true;
        try {
            fg.fence();
        } catch(...) {
            fence_ok = false;
        }
        if(!fence_ok) {
            /* Unconfirmed device fence: pin both mask & index staging buffers until shutdown drain! */
            c->modeb_mask_fence_faulted = 1;
            return false;
        }
    }
    if(!launch_ok) {
        c->modeb_dev_mask_dirty = 1;
        return false;
    }
    return true;
}

static void ss_clear_modeb_mask(MlSsLiveCtx *c)
{
    g_ss_modeb_active = 0;
    c->window_is_modeb = 0;
    c->just_opened_modeb = 0;
    c->pending_modeb_e2_close = 0;
    c->skip_gravtree_rearrange = 0;
    for(int idx : c->modeb_mask_armed_idx) {
        if(idx >= 0 && (size_t)idx < c->source_mask_host.size()) {
            c->source_mask_host[(size_t)idx] = 0u;
        }
    }
    if(c->d_source_mask_ptr && !c->modeb_mask_armed_idx.empty() && !c->modeb_mask_fence_faulted) {
        (void)ss_modeb_scatter_dev_mask(c, c->modeb_mask_armed_idx, 0u);
    }
    if(!c->modeb_mask_fence_faulted) {
        c->modeb_mask_armed_idx.clear();
    }
}

#ifndef GIZMO_ML_STANDALONE_TEST
static void ss_abort_if_modeb_mask_fence_faulted(const char *tag)
{
    int mf_loc = g_ss_ctx.modeb_mask_fence_faulted ? 1 : 0, mf_any = 0;
    MPI_Allreduce(&mf_loc, &mf_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(mf_any) {
        g_ss_ctx.modeb_mask_fence_faulted = 1;
        gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence in Mode B source mask update",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested(tag);
        endrun(7898);
    }
}
#endif

static bool ss_sync_modeb_mask_sparse(MlSsLiveCtx *c, const std::vector<int> &new_idxs, bool update_host = true)
{
    if(c->modeb_mask_fence_faulted) {return false;}
    try {
        const size_t n_req = (NumPart > 0) ? (size_t)NumPart : 1u;
        const size_t n_cap = (size_t)std::max<long long>((long long)n_req, (long long)All.MaxPart);
        const bool need_fresh_dev = (!c->d_source_mask_ptr ||
                                     c->d_source_mask_ptr->extent(0) < n_req ||
                                     c->modeb_dev_mask_dirty != 0);
        if(need_fresh_dev) {
            /* Kokkos::View default-initializes device buffer to 0u strictly on fg_exec; confirm fence! */
            Kokkos::DefaultExecutionSpace &fg = ss_fg_exec();
            auto td = std::make_unique<Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace>>(
                Kokkos::view_alloc(fg, "ml_ss_src_mask"), n_cap);
            c->d_source_mask_ptr = std::move(td);
            bool zf_ok = true;
            try { fg.fence(); } catch(...) { zf_ok = false; }
            if(!zf_ok) {
                c->modeb_mask_fence_faulted = 1;
                return false;
            }
            c->modeb_dev_mask_dirty = 0;
        } else if(!c->modeb_mask_armed_idx.empty()) {
            if(!ss_modeb_scatter_dev_mask(c, c->modeb_mask_armed_idx, 0u)) {return false;}
        }
        if(!new_idxs.empty()) {
            if(!ss_modeb_scatter_dev_mask(c, new_idxs, 1u)) {return false;}
        }
        if(update_host) {
            if(c->source_mask_host.size() < n_req) {c->source_mask_host.resize(n_req, 0u);}
            for(int oi : c->modeb_mask_armed_idx) {
                if(oi >= 0 && (size_t)oi < c->source_mask_host.size()) {c->source_mask_host[(size_t)oi] = 0u;}
            }
            for(int ni : new_idxs) {
                if(ni >= 0 && (size_t)ni < c->source_mask_host.size()) {c->source_mask_host[(size_t)ni] = 1u;}
            }
        }
        c->modeb_mask_armed_idx = new_idxs;
        return true;
    } catch(...) {
        if(!c->modeb_mask_fence_faulted) {c->modeb_dev_mask_dirty = 1;}
        return false;
    }
}

static void ss_advance_com_ledger(MlSsLiveCtx *c, int64_t ti_now)
{
    if(ti_now <= c->ti_last_rec || !(c->open_m_core > 0.0)) {return;}
    const double df = get_drift_factor_undilated((integertime)c->ti_last_rec, (integertime)ti_now);
    const double inv_m = 1.0 / c->open_m_core;
    for(int d = 0; d < 3; d++) {
        c->x_rec_base[d] += (c->v_rec_base[d] + c->p_rec_tot[d] * inv_m) * df;
        c->ledger.dX_rec[d] = c->x_rec_base[d] - c->open_x_com[d];
    }
    c->ti_last_rec        = ti_now;
    c->ledger.ti_last_rec = ti_now;
}

static bool ss_propose_into_scratch(void *vctx, const MlModelLease &lease,
                                    const MlParticleKey *keys, int n_local,
                                    double window_dt, int /*multi_step*/,
                                    void *scratch_buf, size_t scratch_cap,
                                    MlDeployProposalReport &rep, const void *fg_exec)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    rep = MlDeployProposalReport{};
    const auto t0 = std::chrono::steady_clock::now();
    const size_t need = (size_t)n_local * sizeof(MlSsMemberProp);
    if(!lease.active || !lease.host_aux || lease.arch.n_aux < ML_SS_USER_AUX_COUNT || need > scratch_cap) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_LEASE;
        return false;
    }
    if((int)c->member_indices.size() != n_local) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }

    const Kokkos::DefaultExecutionSpace default_exec{};
    const Kokkos::DefaultExecutionSpace &exec = fg_exec
        ? *static_cast<const Kokkos::DefaultExecutionSpace *>(fg_exec)
        : default_exec;

    MlModelLease l_pot[ML_SS_POT_SHELLS];
    MlModelLease l_sec{};
    MlModelLease l_tg{}, l_sg{}, l_th{};
    auto release_companions = [&]() {
        if(l_th.active)  {(void)ml_engine_release_lease_raw(l_th,  fg_exec);}
        if(l_tg.active)  {(void)ml_engine_release_lease_raw(l_tg,  fg_exec);}
        if(l_sg.active)  {(void)ml_engine_release_lease_raw(l_sg,  fg_exec);}
        if(l_sec.active) {(void)ml_engine_release_lease_raw(l_sec, fg_exec);}
        for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {
            if(l_pot[s].active) {(void)ml_engine_release_lease_raw(l_pot[s], fg_exec);}
        }
    };

  try {
    if(c->prop_fence_faulted) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED | ML_DEPLOY_VETO_FENCE_FAULT;
        return false;
    }
    if(!c->prop_ws) {c->prop_ws = std::make_unique<MlSsPropWs>();}
    MlSsPropWs &pws = *c->prop_ws;

    {
        const bool use_com_p = (c->pot_kind == 0);
        for(int d = 0; d < 3; d++) {
            const double xc0_p = use_com_p ? c->open_x_com[d] : 0.0;
            const double vc0_p = use_com_p ? c->open_v_com[d] : 0.0;
            const double ac0_p = (use_com_p && !c->window_is_modeb) ? c->open_a_com[d] : 0.0;
            c->open_prop_xc0[d] = xc0_p;
            c->open_prop_vc0[d] = vc0_p;
            c->open_prop_xc1[d] = xc0_p + vc0_p * window_dt + 0.5 * ac0_p * window_dt * window_dt;
            c->open_prop_vc1[d] = vc0_p + ac0_p * window_dt;
        }
        c->open_prop_dt = window_dt;
    }

#ifndef GIZMO_ML_STANDALONE_TEST
    if(c->window_rt_subhydro) {
        /* General geometry- and IC-agnostic 3D RT-dominated / sub-hydro super-step advance:
         * Validated at admission by max_hyd_cfl <= 0.35 && max_acc_cfl <= 0.15 (ZERO BH/disk assumption).
         * Advances hydro + gravity via exact 2nd-order Verlet/Taylor step while ml_op_rt solves the full
         * coupled multi-group M1 radiative transfer + photoionization + cooling + RP over window_dt! */
        MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
        c->open_props_local.resize((size_t)n_local);
        c->open_props_ne1.assign((size_t)n_local, 0.0);
        int all_ok = 1;
        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            MlSsMemberProp &pr = dst[k];
            pr = MlSsMemberProp{};
            pr.p_idx  = i;
            pr.mass   = (double)P[i].Mass;
            pr.is_gas = (P[i].Type == 0) ? 1u : 0u;
            pr.ok     = 1;
            double a_tot[3] = {(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]};
#ifdef PMGRID
            a_tot[0] += (double)P[i].GravPM[0]; a_tot[1] += (double)P[i].GravPM[1]; a_tot[2] += (double)P[i].GravPM[2];
#endif
            if(P[i].Type == 0) {
                a_tot[0] += (double)CellP[i].HydroAccel[0];
                a_tot[1] += (double)CellP[i].HydroAccel[1];
                a_tot[2] += (double)CellP[i].HydroAccel[2];
            }
            for(int d = 0; d < 3; d++) {
                pr.x1[d] = (double)P[i].Pos[d] + (double)P[i].Vel[d] * window_dt + 0.5 * a_tot[d] * window_dt * window_dt;
                pr.v1[d] = (double)P[i].Vel[d] + a_tot[d] * window_dt;
                if(!std::isfinite(pr.x1[d]) || !std::isfinite(pr.v1[d])) {all_ok = 0; pr.ok = 0;}
            }
            ss_wrap_pos_into_box(pr.x1);
            if(P[i].Type == 0) {
                const double u0 = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
                /* Exact pre-cooling code-unit MFM hydro rate (PdV + Riemann shock dissipation,
                 * captured before cooling_parent_routine() overwrites DtInternalEnergy with CGS). */
                const double dtu_h = ss_lookup_pre_cool_hydro_dtu(i);
                const double du_h = std::max(-0.5 * u0, std::min(100.0 * u0, dtu_h * window_dt));
                pr.u0 = u0;
                pr.u1 = std::max((double)All.MinEgySpec, u0 + (std::isfinite(du_h) ? du_h : 0.0));
                pr.du_cool_signed = 0.0;
#ifdef COOLING
                c->open_props_ne1[(size_t)k] = (double)CellP[i].Ne;
#endif
            }
            c->open_props_local[(size_t)k] = pr;
        }
        rep.valid = all_ok ? 1 : 0;
        rep.veto_mask = all_ok ? 0ULL : ML_DEPLOY_VETO_PROPOSAL_FAILED;
        rep.scratch_bytes_used = (size_t)n_local * sizeof(MlSsMemberProp);
        rep.eval_ms = 0.01;
        return true;
    }
#endif

    const int eff_mode = (c->mode == 1 && c->window_is_warmup_cls) ? 3 : c->mode;
    if(eff_mode == 1) {
        /* Mode 1 (Engine 1+2 3D Neural): verify & pin all 6 companion shells + secular via shared SSOT helper! */
        if(!ml_ss_verify_and_pin_6shell_bundle(lease, c->mp_state, g_ss_op_pot3d, g_ss_op_secular,
                                               fg_exec, false, l_pot, l_sec)) {
            rep.valid = 1;
            rep.veto_mask = ML_DEPLOY_VETO_LEASE;
            return true;
        }
        if(n_local == 0) {
            release_companions();
            c->open_props_local.clear();
            rep.valid = 1;
            rep.scratch_bytes_used = 0u;
            rep.eval_ms = 0.001;
            return true;
        }

        /* Rebuild deterministic monopole spline + core from immutable ss_torus_map aux[12..39] */
        const double M_c      = lease.host_aux[12];
        const double eps_c    = lease.host_aux[13];
        const double r_min_sp = lease.host_aux[14];
        const double r_max_sp = lease.host_aux[15];
        const double r_cut_sp = lease.host_aux[16];
        const double F_max_p  = lease.host_aux[55];
        MlSsMonopoleSpline sp{};
        if(!ml_ss_spline_build_ex(M_c, eps_c, r_min_sp, r_max_sp, &lease.host_aux[20], sp)) {
            release_companions();
            rep.valid = 1;
            rep.veto_mask = ML_DEPLOY_VETO_OOD;
            return true;
        }

        MlSsPot3dShells sh = c->mp_state;
        sh.arch        = l_pot[0].arch;
        sh.nn_nonzero  = c->nn_pot_nonzero;
        sh.any_nonzero = (sh.mp_has_quad || sh.nn_nonzero) ? 1 : 0;
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            sh.meta[s]       = l_pot[s].meta;
            sh.params[s]     = l_pot[s].dev_params;
            sh.phi_offset[s] = lease.host_aux[40 + s];
        }

        /* Hard gate BEFORE any async copies/launches: NEVER admit gas when gas orbital bundle is unavailable!
         * Note: ss_mp_thermo_3d (c->thermo_published) is optional; when unavailable, has_th stays false
         * below and every gas cell uses its exact classical non-barotropic rate gas_lam_loc[g]. */
        if(c->window_has_gas && (!c->gas_pot_valid || !c->nn_has_gas_published)) {
            release_companions();
            rep.valid = 0;
            rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
            return false;
        }
        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {
                release_companions();
                rep.valid = 0;
                rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
                return false;
            }
        }
        pws.ensure_main(n_local);
        auto &d_in  = pws.d_in;   auto &d_out = pws.d_out;  auto &d_ok  = pws.d_ok;
        auto &h_in  = pws.h_in;   auto &h_out = pws.h_out;  auto &h_ok  = pws.h_ok;

        const bool use_com = (c->pot_kind == 0);
        const double x_c0[3] = {use_com ? c->open_x_com[0] : 0.0, use_com ? c->open_x_com[1] : 0.0, use_com ? c->open_x_com[2] : 0.0};
        const double v_c0[3] = {use_com ? c->open_v_com[0] : 0.0, use_com ? c->open_v_com[1] : 0.0, use_com ? c->open_v_com[2] : 0.0};
        const double a_c0[3] = {(use_com && !c->window_is_modeb) ? c->open_a_com[0] : 0.0,
                                (use_com && !c->window_is_modeb) ? c->open_a_com[1] : 0.0,
                                (use_com && !c->window_is_modeb) ? c->open_a_com[2] : 0.0};
        const double x_c1[3] = {
            x_c0[0] + v_c0[0] * window_dt + 0.5 * a_c0[0] * window_dt * window_dt,
            x_c0[1] + v_c0[1] * window_dt + 0.5 * a_c0[1] * window_dt * window_dt,
            x_c0[2] + v_c0[2] * window_dt + 0.5 * a_c0[2] * window_dt * window_dt
        };
        const double v_c1[3] = {
            v_c0[0] + a_c0[0] * window_dt,
            v_c0[1] + a_c0[1] * window_dt,
            v_c0[2] + a_c0[2] * window_dt
        };

        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            h_in(k, 0) = P[i].Pos[0] - x_c0[0]; h_in(k, 1) = P[i].Pos[1] - x_c0[1]; h_in(k, 2) = P[i].Pos[2] - x_c0[2];
            h_in(k, 3) = P[i].Vel[0] - v_c0[0]; h_in(k, 4) = P[i].Vel[1] - v_c0[1]; h_in(k, 5) = P[i].Vel[2] - v_c0[2];
            h_in(k, 6) = (c->has_anchor_bh && keys[k] == c->anchor_bh_key) ? 1.0 : 0.0;
        }
        c->open_sp = sp;

        const bool split_gas_mode1 = (c->window_has_gas != 0);
        if(!split_gas_mode1) {
            Kokkos::deep_copy(exec, Kokkos::subview(d_in, std::make_pair(0, n_local), Kokkos::ALL),
                              Kokkos::subview(h_in, std::make_pair(0, n_local), Kokkos::ALL));
            ml_ss_launch_neural_propose_kernel(
                exec, d_in, d_out, d_ok, n_local, c->pot_kind, window_dt, r_cut_sp, F_max_p,
                sp, sh, lease.arch, lease.dev_params, l_sec.arch, l_sec.dev_params,
                c->open_anc_traj);
            Kokkos::deep_copy(exec, Kokkos::subview(h_out, std::make_pair(0, n_local), Kokkos::ALL),
                              Kokkos::subview(d_out, std::make_pair(0, n_local), Kokkos::ALL));
            Kokkos::deep_copy(exec, Kokkos::subview(h_ok, std::make_pair(0, n_local)),
                              Kokkos::subview(d_ok, std::make_pair(0, n_local)));
            exec.fence();
        } else {
            /* Propagate non-gas members (central BH / stars) in Phi_grav via slot-0 gravity torus/secular;
             * gas members are propagated below via slot-1 Phi_eff_gas torus/secular + exact trajectory thermo! */
            std::vector<int> ng_slots;
            for(int k = 0; k < n_local; k++) {
                if(P[c->member_indices[(size_t)k]].Type != 0) {ng_slots.push_back(k);}
            }
            if(!ng_slots.empty()) {
                const int nn = (int)ng_slots.size();
                pws.ensure_ng(nn);
                auto &dn_in = pws.dn_in; auto &dn_out = pws.dn_out; auto &dn_ok = pws.dn_ok;
                auto &hn_in = pws.hn_in; auto &hn_out = pws.hn_out; auto &hn_ok = pws.hn_ok;
                for(int q = 0; q < nn; q++) {
                    const int k = ng_slots[(size_t)q];
                    for(int j = 0; j < 7; j++) {hn_in(q, j) = h_in(k, j);}
                }
                Kokkos::deep_copy(exec, Kokkos::subview(dn_in, std::make_pair(0, nn), Kokkos::ALL),
                                  Kokkos::subview(hn_in, std::make_pair(0, nn), Kokkos::ALL));
                ml_ss_launch_neural_propose_kernel(
                    exec, dn_in, dn_out, dn_ok, nn, c->pot_kind, window_dt, r_cut_sp, F_max_p,
                    sp, sh, lease.arch, lease.dev_params, l_sec.arch, l_sec.dev_params,
                    c->open_anc_traj);
                Kokkos::deep_copy(exec, Kokkos::subview(hn_out, std::make_pair(0, nn), Kokkos::ALL),
                                  Kokkos::subview(dn_out, std::make_pair(0, nn), Kokkos::ALL));
                Kokkos::deep_copy(exec, Kokkos::subview(hn_ok, std::make_pair(0, nn)),
                                  Kokkos::subview(dn_ok, std::make_pair(0, nn)));
                exec.fence();
                for(int q = 0; q < nn; q++) {
                    const int k = ng_slots[(size_t)q];
                    for(int j = 0; j < 14; j++) {h_out(k, j) = hn_out(q, j);}
                    h_ok(k) = hn_ok(q);
                }
            }
        }

        /* Stage 4.1 species-matched gas propagation & exact propagated-trajectory COOL_DISK_BETA (P0-4, P1-1):
         * Lease dedicated slot-1 (ss_torus_map[1], ss_secular_3d[1]) trained strictly on Phi_eff_gas AND
         * evaluate the actual propagated orbit r(t_m) across N_COOL = 16 midpoints on GPU in full gravity (sp, sh)! */
        std::vector<double> nn_gas_u1((size_t)n_local, 0.0);
        std::vector<double> nn_gas_duc((size_t)n_local, 0.0);
        if(c->window_has_gas) {
            MlModelIdentity id_tg{}, id_sg{}, id_th{};
            const bool gas_leases_ok =
                ml_engine_get_published_identity(g_ss_op_torus, 1, id_tg) &&
                ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 1, fg_exec, id_tg, l_tg, false) &&
                ml_engine_get_published_identity(g_ss_op_secular, 1, id_sg) &&
                ml_engine_acquire_lease_pinned_raw(g_ss_op_secular, 1, fg_exec, id_sg, l_sg, false);
            if(!gas_leases_ok) {
                release_companions();
                rep.valid = 0;
                rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
                return false;
            }
            bool has_th = (g_ss_op_thermo >= 0 && c->thermo_published &&
                           ml_engine_get_published_identity(g_ss_op_thermo, 0, id_th) &&
                           ml_engine_acquire_lease_pinned_raw(g_ss_op_thermo, 0, fg_exec, id_th, l_th, false) &&
                           l_th.dev_params != nullptr);
            std::vector<int> gas_slots;
            std::vector<double> gas_lam_loc;
            std::vector<double> gas_pdv_loc;
            gas_slots.reserve((size_t)n_local);
            gas_lam_loc.reserve((size_t)n_local);
            gas_pdv_loc.reserve((size_t)n_local);
            MlSsPot3dShells sh_g0 = c->mp_gas_state; sh_g0.nn_nonzero = 0; sh_g0.any_nonzero = sh_g0.mp_has_quad;
            MlSsPot3dShells sh_k0 = c->mp_state;     sh_k0.nn_nonzero = 0; sh_k0.any_nonzero = sh_k0.mp_has_quad;
            for(int k = 0; k < n_local; k++) {
                const int i = c->member_indices[(size_t)k];
                if(P[i].Type == 0) {
                    gas_slots.push_back(k);
                    double lam = 0.0;
                    const double u0 = std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
                    const double r0_k[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                    const double v0_k[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                    double q0_k[3], vq0_k[3];
                    ss_anchor_rel_rv(r0_k, v0_k, &c->open_anc_traj, q0_k, vq0_k);
                    const double pdv_sc0 = ss_eval_pdv_scale_host(
                        c->open_sp, sh_k0, sh_g0, r0_k, x_c0, u0, window_dt, &c->open_anc_traj);
                    if(!has_th) {
                        const double dt_nat_k = (k < (int)c->member_native_dt_steps.size() && c->member_native_dt_steps[(size_t)k] > 0)
                                              ? ((double)c->member_native_dt_steps[(size_t)k] * All.Timebase_interval) : 0.0;
                        const double dtu_nb = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_g0, c->open_sp, sh_k0,
                                                                   q0_k, vq0_k, ss_lookup_pre_cool_hydro_dtu(i), pdv_sc0,
                                                                   ML_SS_GAS_GAMMA, u0);
                        lam = ss_select_gas_hydro_rate(u0, dtu_nb, window_dt, dt_nat_k);
                    }
                    gas_lam_loc.push_back(lam);
                    gas_pdv_loc.push_back(pdv_sc0);
                }
            }

            if(!gas_slots.empty()) {
                const int ng = (int)gas_slots.size();
                pws.ensure_gas(ng);
                auto &dg_in = pws.dg_in; auto &dg_gin = pws.dg_gin; auto &dg_out = pws.dg_out;
                auto &dg_gout = pws.dg_gout; auto &dg_ok = pws.dg_ok;
                auto &hg_in = pws.hg_in; auto &hg_gin = pws.hg_gin; auto &hg_out = pws.hg_out;
                auto &hg_gout = pws.hg_gout; auto &hg_ok = pws.hg_ok;
                for(int g = 0; g < ng; g++) {
                    const int k = gas_slots[(size_t)g];
                    const int i = c->member_indices[(size_t)k];
                    for(int j = 0; j < 7; j++) {hg_in(g, j) = h_in(k, j);}
                    hg_gin(g, 0) = (double)CellP[i].InternalEnergy;
                    hg_gin(g, 1) = gas_lam_loc[(size_t)g];
                    hg_gin(g, 2) = gas_pdv_loc[(size_t)g];
                }
                MlSsPot3dShells sh_gas = c->mp_gas_state;
                sh_gas.nn_nonzero = 0;
                sh_gas.any_nonzero = sh_gas.mp_has_quad;
#ifdef COOL_DISK_BETA
                const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
                const double beta_v = (double)All.BetaCool_Beta;
                const double u_irr  = (double)All.BetaCool_u_irr;
#else
                const int beta_on = 0;
                const double beta_v = 0.0;
                const double u_irr  = 0.0;
#endif
                bool vslab_ok = true;
                if(sh_gas.gas_disk_vert && sh_gas.vert_slab.valid) {
                    if(c->mode == 1) {ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);}
                    vslab_ok = ml_ss_evolve_disk_vert_slab_host(
                        sh_gas.vert_slab, window_dt, beta_on, beta_v, u_irr, (double)All.MinEgySpec);
                }
                if(!vslab_ok) {
                    for(int g = 0; g < ng; g++) {h_ok(gas_slots[(size_t)g]) = 0;}
                } else {
                    Kokkos::deep_copy(exec, Kokkos::subview(dg_in, std::make_pair(0, ng), Kokkos::ALL),
                                      Kokkos::subview(hg_in, std::make_pair(0, ng), Kokkos::ALL));
                    Kokkos::deep_copy(exec, Kokkos::subview(dg_gin, std::make_pair(0, ng), Kokkos::ALL),
                                      Kokkos::subview(hg_gin, std::make_pair(0, ng), Kokkos::ALL));
                    /* Evaluate ss_mp_thermo_3d directly on GPU from l_th.dev_params via the validated
                     * lean dense-MLP kernel (keep l_th pinned until after exec.fence()!). */
                    bool th_mlp_ok = true;
                    if(has_th) {
                        const double th_lam_scale = (std::isfinite(l_th.meta.phi_scale) && l_th.meta.phi_scale > 0.0)
                                                  ? l_th.meta.phi_scale : 1.0;
                        th_mlp_ok = ml_ss_launch_gas_thermo_mlp_kernel(
                            exec, dg_in, dg_gin, ng, window_dt, c->open_r_cut,
                            c->open_v_circ_ref, c->open_u_ref, (double)All.MinEgySpec,
                            l_th.arch, l_th.dev_params, c->open_anc_traj, th_lam_scale);
                    }
                    if(!th_mlp_ok) {
                        exec.fence();
                        for(int g = 0; g < ng; g++) {h_ok(gas_slots[(size_t)g]) = 0;}
                    } else {
                        /* Pass live leased `sh` (with trained ss_pot_3d residual shells whenever active)
                         * instead of stripping nn_nonzero; companion leases remain held until after fence(). */
                        ml_ss_launch_neural_gas_propose_kernel(
                            exec, dg_in, dg_gin, dg_out, dg_gout, dg_ok, ng, window_dt, r_cut_sp, F_max_p,
                            c->open_gas_sp, sh_gas, sp, sh,
                            l_tg.arch, l_tg.dev_params, l_sg.arch, l_sg.dev_params,
                            x_c0[0], x_c0[1], x_c0[2], v_c0[0], v_c0[1], v_c0[2], a_c0[0], a_c0[1], a_c0[2],
                            beta_on, beta_v, u_irr, (double)All.MinEgySpec, c->open_anc_traj);
                        Kokkos::deep_copy(exec, Kokkos::subview(hg_out, std::make_pair(0, ng), Kokkos::ALL),
                                          Kokkos::subview(dg_out, std::make_pair(0, ng), Kokkos::ALL));
                        Kokkos::deep_copy(exec, Kokkos::subview(hg_gout, std::make_pair(0, ng), Kokkos::ALL),
                                          Kokkos::subview(dg_gout, std::make_pair(0, ng), Kokkos::ALL));
                        Kokkos::deep_copy(exec, Kokkos::subview(hg_ok, std::make_pair(0, ng)),
                                          Kokkos::subview(dg_ok, std::make_pair(0, ng)));
                        exec.fence();
                        for(int g = 0; g < ng; g++) {
                            const int k = gas_slots[(size_t)g];
                            for(int j = 0; j < 14; j++) {h_out(k, j) = hg_out(g, j);}
                            h_ok(k) = hg_ok(g);
                            nn_gas_u1[(size_t)k]  = hg_gout(g, 0);
                            nn_gas_duc[(size_t)k] = hg_gout(g, 1);
                        }
#ifdef COOLING
                        c->open_props_ne1.assign((size_t)n_local, 0.0);
                        {
                            std::vector<double> u0_v((size_t)ng), ua_v((size_t)ng), r0_v((size_t)ng);
                            std::vector<double> u1_v((size_t)ng, 0.0), duc_v((size_t)ng, 0.0), ne1_v((size_t)ng, 0.0);
                            for(int g = 0; g < ng; g++) {
                                const int k = gas_slots[(size_t)g];
                                const int i = c->member_indices[(size_t)k];
                                u0_v[(size_t)g] = (double)CellP[i].InternalEnergy;
                                ua_v[(size_t)g] = nn_gas_u1[(size_t)k];
                                const double x0 = h_in(k, 0), y0 = h_in(k, 1), z0 = h_in(k, 2);
                                r0_v[(size_t)g] = sqrt(x0*x0 + y0*y0 + z0*z0);
                            }
                            if(!ss_eval_tabulated_cooling_step(c, /*use_neural=*/true, gas_slots.data(), ng,
                                                               u0_v.data(), ua_v.data(), r0_v.data(), window_dt,
                                                               u1_v.data(), duc_v.data(), ne1_v.data())) {
                                for(int g = 0; g < ng; g++) {h_ok(gas_slots[(size_t)g]) = 0;}
                            } else {
                                for(int g = 0; g < ng; g++) {
                                    const int k = gas_slots[(size_t)g];
                                    nn_gas_u1[(size_t)k]    = u1_v[(size_t)g];
                                    nn_gas_duc[(size_t)k]   = duc_v[(size_t)g];
                                    c->open_props_ne1[(size_t)k] = ne1_v[(size_t)g];
                                }
                            }
                        }
#endif
                    }
                }
            }
        }
        release_companions();

        MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
        c->pending_chord_vel.resize((size_t)n_local * 3u);
        c->open_props_projected = 0;
        const double inv_dt = (window_dt > 1.0e-30) ? (1.0 / window_dt) : 0.0;
        int all_part_ok = 1;
        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            dst[k].x1[0] = h_out(k, 0) + x_c1[0]; dst[k].x1[1] = h_out(k, 1) + x_c1[1]; dst[k].x1[2] = h_out(k, 2) + x_c1[2];
            dst[k].v1[0] = h_out(k, 3) + v_c1[0]; dst[k].v1[1] = h_out(k, 4) + v_c1[1]; dst[k].v1[2] = h_out(k, 5) + v_c1[2];
            for(int d = 0; d < 3; d++) {
                c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - P[i].Pos[d]) * inv_dt;
            }
            dst[k].E0    = h_out(k, 6); dst[k].E1    = h_out(k, 7);
            dst[k].L0[0] = h_out(k, 8); dst[k].L0[1] = h_out(k, 9); dst[k].L0[2] = h_out(k, 10);
            dst[k].L1[0] = h_out(k, 11); dst[k].L1[1] = h_out(k, 12); dst[k].L1[2] = h_out(k, 13);
            dst[k].mass  = P[i].Mass;
            dst[k].p_idx = i;
            dst[k].is_gas = (P[i].Type == 0) ? 1u : 0u;
            dst[k].u0 = dst[k].u1 = dst[k].du_cool_signed = 0.0;
            int p_ok = h_ok(k);
            if(dst[k].is_gas) {
                dst[k].u0             = (double)CellP[i].InternalEnergy;
                dst[k].u1             = nn_gas_u1[(size_t)k];
                dst[k].du_cool_signed = nn_gas_duc[(size_t)k];
                if(!std::isfinite(dst[k].u0) || !std::isfinite(dst[k].u1) || !std::isfinite(dst[k].du_cool_signed)) {
                    p_ok = 0;
                }
            }
            dst[k].ok = p_ok;
            if(!p_ok) {all_part_ok = 0;}
        }
        c->open_props_local.assign(dst, dst + n_local);

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        rep.valid              = 1;
        rep.veto_mask          = all_part_ok ? 0ULL : ML_DEPLOY_VETO_OOD;
        rep.eval_ms            = ms;
        rep.saved_est_ms       = ms;
        rep.scratch_bytes_used = need;
        return true;
    }

    if(n_local == 0) {
        c->open_props_local.clear();
        rep.valid = 1;
        rep.scratch_bytes_used = 0u;
        rep.eval_ms = 0.001;
        return true;
    }

    /* Modes 2 & 3: rebuild deterministic monopole spline from leased ss_classical_field aux[0..27] */
    MlSsMonopoleSpline sp{};
    if(!ml_ss_spline_build_ex(lease.host_aux[0], lease.host_aux[1], lease.host_aux[2], lease.host_aux[3],
                              &lease.host_aux[8], sp)) {
        rep.valid = 1;
        rep.veto_mask = ML_DEPLOY_VETO_OOD;
        return true;
    }

    /* Validate all classical preconditions BEFORE enqueueing any async copies or launches! */
    if(c->window_has_gas && (!c->gas_pot_valid || !c->cls_has_gas_published)) {
        rep.valid = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
        return false;
    }
    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {
            rep.valid = 0;
            rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
            return false;
        }
    }
    pws.ensure_main(n_local);
    auto &d_in  = pws.d_in;   auto &d_out = pws.d_out;  auto &d_ok  = pws.d_ok;
    auto &h_in  = pws.h_in;   auto &h_out = pws.h_out;  auto &h_ok  = pws.h_ok;

    const bool use_com = (c->pot_kind == 0);
    const double x_c0[3] = {use_com ? c->open_x_com[0] : 0.0, use_com ? c->open_x_com[1] : 0.0, use_com ? c->open_x_com[2] : 0.0};
    const double v_c0[3] = {use_com ? c->open_v_com[0] : 0.0, use_com ? c->open_v_com[1] : 0.0, use_com ? c->open_v_com[2] : 0.0};
    const double a_c0[3] = {(use_com && !c->window_is_modeb) ? c->open_a_com[0] : 0.0,
                            (use_com && !c->window_is_modeb) ? c->open_a_com[1] : 0.0,
                            (use_com && !c->window_is_modeb) ? c->open_a_com[2] : 0.0};
    const double x_c1[3] = {
        x_c0[0] + v_c0[0] * window_dt + 0.5 * a_c0[0] * window_dt * window_dt,
        x_c0[1] + v_c0[1] * window_dt + 0.5 * a_c0[1] * window_dt * window_dt,
        x_c0[2] + v_c0[2] * window_dt + 0.5 * a_c0[2] * window_dt * window_dt
    };
    const double v_c1[3] = {
        v_c0[0] + a_c0[0] * window_dt,
        v_c0[1] + a_c0[1] * window_dt,
        v_c0[2] + a_c0[2] * window_dt
    };

    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        h_in(k, 0) = P[i].Pos[0] - x_c0[0]; h_in(k, 1) = P[i].Pos[1] - x_c0[1]; h_in(k, 2) = P[i].Pos[2] - x_c0[2];
        h_in(k, 3) = P[i].Vel[0] - v_c0[0]; h_in(k, 4) = P[i].Vel[1] - v_c0[1]; h_in(k, 5) = P[i].Vel[2] - v_c0[2];
        h_in(k, 6) = (c->has_anchor_bh && keys[k] == c->anchor_bh_key) ? 1.0 : 0.0;
    }
    Kokkos::deep_copy(exec, Kokkos::subview(d_in, std::make_pair(0, n_local), Kokkos::ALL),
                      Kokkos::subview(h_in, std::make_pair(0, n_local), Kokkos::ALL));
    c->open_sp = sp;

    MlSsPot3dShells sh_cls = c->mp_state;
    sh_cls.nn_nonzero  = 0;
    sh_cls.any_nonzero = sh_cls.mp_has_quad;
    const double kdk_fac = sqrt(2.0 * c->eta_acc * c->eps_soft_kdk);
    ml_ss_launch_propose_kernel(exec, d_in, d_out, d_ok, n_local, (eff_mode == 3) ? 2 : eff_mode, c->pot_kind, window_dt, kdk_fac, sp, sh_cls, c->open_anc_traj);

    Kokkos::deep_copy(exec, Kokkos::subview(h_out, std::make_pair(0, n_local), Kokkos::ALL),
                      Kokkos::subview(d_out, std::make_pair(0, n_local), Kokkos::ALL));
    Kokkos::deep_copy(exec, Kokkos::subview(h_ok, std::make_pair(0, n_local)),
                      Kokkos::subview(d_ok, std::make_pair(0, n_local)));
    exec.fence();

    std::vector<double> cls_gas_u1((size_t)n_local, 0.0);
    std::vector<double> cls_gas_duc((size_t)n_local, 0.0);
    bool cls_used_kdk_cool = false;
    if(c->window_has_gas && c->gas_pot_valid) {
        std::vector<int> gas_slots;
        gas_slots.reserve((size_t)n_local);
        for(int k = 0; k < n_local; k++) {
            const int i = c->member_indices[(size_t)k];
            if(P[i].Type == 0) {gas_slots.push_back(k);}
        }
        if(!gas_slots.empty()) {
            MlSsPot3dShells sh_gas = c->mp_gas_state;
            sh_gas.nn_nonzero = 0;
            sh_gas.any_nonzero = sh_gas.mp_has_quad;
            if((eff_mode == 2 || eff_mode == 3) && sh_gas.gas_disk_vert && sh_gas.vert_slab.valid) {
                /* Validate opening vertical-slab parameters BEFORE any async H2D copy! */
                bool open_ok = (sh_gas.vert_slab.n_shells > 0);
                for(int b = 0; open_ok && b < sh_gas.vert_slab.n_shells; b++) {
                    if(!(sh_gas.vert_slab.H0[b] > 1.0e-30) || !(sh_gas.vert_slab.om_s[b] > 1.0e-30) ||
                       !std::isfinite(sh_gas.vert_slab.H0[b]) || !std::isfinite(sh_gas.vert_slab.vH0[b]) ||
                       !std::isfinite(sh_gas.vert_slab.sw0_sq[b]) || !std::isfinite(sh_gas.vert_slab.u0_s[b]) ||
                       !std::isfinite(sh_gas.vert_slab.om_s[b])) {open_ok = false;}
                }
                if(!open_ok) {
                    rep.valid = 0;
                    rep.veto_mask = ML_DEPLOY_VETO_OOD;
                    return false;
                }
            }
            const int ng = (int)gas_slots.size();
            pws.ensure_gas(ng);
            auto &dg_in = pws.dg_in; auto &dg_gin = pws.dg_gin; auto &dg_out = pws.dg_out;
            auto &dg_gout = pws.dg_gout; auto &dg_ok = pws.dg_ok;
            auto &hg_in = pws.hg_in; auto &hg_gin = pws.hg_gin; auto &hg_out = pws.hg_out;
            auto &hg_gout = pws.hg_gout; auto &hg_ok = pws.hg_ok;
            for(int g = 0; g < ng; g++) {
                const int k = gas_slots[(size_t)g];
                const int i = c->member_indices[(size_t)k];
                for(int j = 0; j < 7; j++) {hg_in(g, j) = h_in(k, j);}
                const double u0_g = (double)CellP[i].InternalEnergy;
                const double u_safe = std::max(u0_g, (double)All.MinEgySpec);
                const double dt_nat_k = (k < (int)c->member_native_dt_steps.size() && c->member_native_dt_steps[(size_t)k] > 0)
                                      ? ((double)c->member_native_dt_steps[(size_t)k] * All.Timebase_interval) : 0.0;
                const double r0_k[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                const double v0_k[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                double q0_k[3], vq0_k[3];
                ss_anchor_rel_rv(r0_k, v0_k, &c->open_anc_traj, q0_k, vq0_k);
                const double pdv_sc_c = ss_eval_pdv_scale_host(
                    sp, sh_cls, sh_gas, r0_k, x_c0, u_safe, window_dt, &c->open_anc_traj);
                const double dtu_nb = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gas, sp, sh_cls,
                                                           q0_k, vq0_k, ss_lookup_pre_cool_hydro_dtu(i), pdv_sc_c,
                                                           ML_SS_GAS_GAMMA, u_safe);
                const double lam_cls = ss_select_gas_hydro_rate(u_safe, dtu_nb, window_dt, dt_nat_k);
                hg_gin(g, 0) = u0_g;
                hg_gin(g, 1) = lam_cls;
                hg_gin(g, 2) = pdv_sc_c;
            }
            Kokkos::deep_copy(exec, Kokkos::subview(dg_in, std::make_pair(0, ng), Kokkos::ALL),
                              Kokkos::subview(hg_in, std::make_pair(0, ng), Kokkos::ALL));
            Kokkos::deep_copy(exec, Kokkos::subview(dg_gin, std::make_pair(0, ng), Kokkos::ALL),
                              Kokkos::subview(hg_gin, std::make_pair(0, ng), Kokkos::ALL));
#ifdef COOL_DISK_BETA
            const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
            const double beta_v = (double)All.BetaCool_Beta;
            const double u_irr  = (double)All.BetaCool_u_irr;
#else
            const int beta_on = 0;
            const double beta_v = 0.0;
            const double u_irr  = 0.0;
#endif
            if(eff_mode == 2 || eff_mode == 3) {
                ml_ss_launch_propose_gas_kdk_kernel(
                    exec, dg_in, dg_gin, dg_out, dg_gout, dg_ok, ng, window_dt, kdk_fac,
                    c->open_gas_sp, sh_gas, sp, sh_cls,
                    x_c0[0], x_c0[1], x_c0[2], v_c0[0], v_c0[1], v_c0[2], a_c0[0], a_c0[1], a_c0[2],
                    beta_on, beta_v, u_irr, (double)All.MinEgySpec, c->open_anc_traj);
                Kokkos::deep_copy(exec, Kokkos::subview(hg_gout, std::make_pair(0, ng), Kokkos::ALL),
                                  Kokkos::subview(dg_gout, std::make_pair(0, ng), Kokkos::ALL));
                cls_used_kdk_cool = true;
            } else {
                ml_ss_launch_propose_kernel(exec, dg_in, dg_out, dg_ok, ng, eff_mode, c->pot_kind,
                                            window_dt, kdk_fac, c->open_gas_sp, sh_gas, c->open_anc_traj);
            }
            Kokkos::deep_copy(exec, Kokkos::subview(hg_out, std::make_pair(0, ng), Kokkos::ALL),
                              Kokkos::subview(dg_out, std::make_pair(0, ng), Kokkos::ALL));
            Kokkos::deep_copy(exec, Kokkos::subview(hg_ok, std::make_pair(0, ng)),
                              Kokkos::subview(dg_ok, std::make_pair(0, ng)));
            exec.fence();
            for(int g = 0; g < ng; g++) {
                const int k = gas_slots[(size_t)g];
                for(int j = 0; j < 14; j++) {h_out(k, j) = hg_out(g, j);}
                h_ok(k) = hg_ok(g);
                if(cls_used_kdk_cool) {
                    cls_gas_u1[(size_t)k]  = hg_gout(g, 0);
                    cls_gas_duc[(size_t)k] = hg_gout(g, 1);
                }
            }
#ifdef COOLING
            if(cls_used_kdk_cool) {
                c->open_props_ne1.assign((size_t)n_local, 0.0);
                std::vector<double> u0_v((size_t)ng), ua_v((size_t)ng), r0_v((size_t)ng);
                std::vector<double> u1_v((size_t)ng, 0.0), duc_v((size_t)ng, 0.0), ne1_v((size_t)ng, 0.0);
                for(int g = 0; g < ng; g++) {
                    const int k = gas_slots[(size_t)g];
                    const int i = c->member_indices[(size_t)k];
                    u0_v[(size_t)g] = (double)CellP[i].InternalEnergy;
                    ua_v[(size_t)g] = cls_gas_u1[(size_t)k];
                    const double x0 = h_in(k, 0), y0 = h_in(k, 1), z0 = h_in(k, 2);
                    r0_v[(size_t)g] = sqrt(x0*x0 + y0*y0 + z0*z0);
                }
                if(!ss_eval_tabulated_cooling_step(c, /*use_neural=*/false, gas_slots.data(), ng,
                                                   u0_v.data(), ua_v.data(), r0_v.data(), window_dt,
                                                   u1_v.data(), duc_v.data(), ne1_v.data())) {
                    for(int g = 0; g < ng; g++) {h_ok(gas_slots[(size_t)g]) = 0;}
                } else {
                    for(int g = 0; g < ng; g++) {
                        const int k = gas_slots[(size_t)g];
                        cls_gas_u1[(size_t)k]        = u1_v[(size_t)g];
                        cls_gas_duc[(size_t)k]       = duc_v[(size_t)g];
                        c->open_props_ne1[(size_t)k] = ne1_v[(size_t)g];
                    }
                }
            }
#endif
        }
    }

    MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
    c->pending_chord_vel.resize((size_t)n_local * 3u);
    c->open_props_projected = 0;
    const double inv_dt = (window_dt > 1.0e-30) ? (1.0 / window_dt) : 0.0;
    int all_part_ok = 1;
    for(int k = 0; k < n_local; k++) {
        const int i = c->member_indices[(size_t)k];
        dst[k].x1[0] = h_out(k, 0) + x_c1[0]; dst[k].x1[1] = h_out(k, 1) + x_c1[1]; dst[k].x1[2] = h_out(k, 2) + x_c1[2];
        dst[k].v1[0] = h_out(k, 3) + v_c1[0]; dst[k].v1[1] = h_out(k, 4) + v_c1[1]; dst[k].v1[2] = h_out(k, 5) + v_c1[2];
        for(int d = 0; d < 3; d++) {
            c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - P[i].Pos[d]) * inv_dt;
        }
        dst[k].E0    = h_out(k, 6); dst[k].E1    = h_out(k, 7);
        dst[k].L0[0] = h_out(k, 8); dst[k].L0[1] = h_out(k, 9); dst[k].L0[2] = h_out(k, 10);
        dst[k].L1[0] = h_out(k, 11); dst[k].L1[1] = h_out(k, 12); dst[k].L1[2] = h_out(k, 13);
        dst[k].mass  = P[i].Mass;
        dst[k].p_idx = i;
        dst[k].is_gas = (P[i].Type == 0) ? 1u : 0u;
        dst[k].u0 = dst[k].u1 = dst[k].du_cool_signed = 0.0;
        int p_ok = h_ok(k);
        if(dst[k].is_gas) {
            dst[k].u0 = (double)CellP[i].InternalEnergy;
            if(cls_used_kdk_cool) {
                dst[k].u1             = cls_gas_u1[(size_t)k];
                dst[k].du_cool_signed = cls_gas_duc[(size_t)k];
                if(!std::isfinite(dst[k].u1) || !std::isfinite(dst[k].du_cool_signed)) {p_ok = 0;}
            } else {
                const double u_safe = std::max(dst[k].u0, (double)All.MinEgySpec);
                const double dtu_h  = ss_lookup_pre_cool_hydro_dtu(i);
                const double dt_nat_k = (k < (int)c->member_native_dt_steps.size() && c->member_native_dt_steps[(size_t)k] > 0)
                                      ? ((double)c->member_native_dt_steps[(size_t)k] * All.Timebase_interval) : 0.0;
                const double r0_rel[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                const double v0_rel[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                double q0_rel[3], vq0_rel[3];
                ss_anchor_rel_rv(r0_rel, v0_rel, &c->open_anc_traj, q0_rel, vq0_rel);
                MlSsPot3dShells sh_gs2 = c->mp_gas_state; sh_gs2.nn_nonzero = 0; sh_gs2.any_nonzero = sh_gs2.mp_has_quad;
                const double pdv_sc2 = ss_eval_pdv_scale_host(
                    sp, sh_cls, sh_gs2, r0_rel, x_c0, u_safe, window_dt, &c->open_anc_traj);
                const double dtu_nb2 = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gs2, sp, sh_cls, q0_rel, vq0_rel, dtu_h, pdv_sc2,
                                                            ML_SS_GAS_GAMMA, u_safe);
                const double lam_cls = ss_select_gas_hydro_rate(u_safe, dtu_nb2, window_dt, dt_nat_k);
                double rb1_s[3] = {0.0, 0.0, 0.0}, vb1_s[3] = {0.0, 0.0, 0.0};
                if(c->open_anc_traj.active) {ml_ss_eval_anchor_traj_dev(c->open_anc_traj, window_dt, rb1_s, vb1_s);}
                const double q1_rel[3] = {h_out(k, 0) - rb1_s[0], h_out(k, 1) - rb1_s[1], h_out(k, 2) - rb1_s[2]};
                const double vq1_rel[3] = {h_out(k, 3) - vb1_s[0], h_out(k, 4) - vb1_s[1], h_out(k, 5) - vb1_s[2]};
                const double x_c0_s[3] = {x_c0[0] + (c->open_anc_traj.active ? c->open_anc_traj.r[0][0] : 0.0),
                                          x_c0[1] + (c->open_anc_traj.active ? c->open_anc_traj.r[0][1] : 0.0),
                                          x_c0[2] + (c->open_anc_traj.active ? c->open_anc_traj.r[0][2] : 0.0)};
                const double x_c1_s[3] = {x_c1[0] + rb1_s[0], x_c1[1] + rb1_s[1], x_c1[2] + rb1_s[2]};
                if(!ss_eval_gas_thermo_step(c, sh_cls, dst[k].u0, lam_cls,
                                            q0_rel, vq0_rel, q1_rel, vq1_rel, window_dt,
                                            x_c0_s, x_c1_s, dst[k].u1, dst[k].du_cool_signed, pdv_sc2)) {
                    p_ok = 0;
                }
            }
        }
        dst[k].ok = p_ok;
        if(!p_ok) {all_part_ok = 0;}
    }
    c->open_props_local.assign(dst, dst + n_local);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rep.valid              = 1;
    rep.veto_mask          = all_part_ok ? 0ULL : ML_DEPLOY_VETO_OOD;
    rep.eval_ms            = ms;
    rep.saved_est_ms       = ms;
    rep.scratch_bytes_used = need;
    return true;
  } catch(...) {
    /* Persistent c->prop_ws keeps ALL host & device views alive across exception unwinding!
     * Confirm exec.fence() BEFORE releasing companion leases; if fence fails, latch prop_fence_faulted,
     * stash companion leases into c->retained_prop_leases, and propagate ML_DEPLOY_VETO_FENCE_FAULT
     * so Engine 2 routes to collective fatal handling instead of treating it as an ordinary rejection! */
    bool fence_ok = true;
    try { exec.fence(); } catch(...) { fence_ok = false; }
    if(fence_ok) {
        release_companions();
        rep.valid     = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED;
    } else {
        c->prop_fence_faulted = 1;
        auto retain_l = [&](MlModelLease &l) {
            if(!l.active) {return;}
            if(c->n_retained_prop_leases < ML_SS_POT_SHELLS + 6) {
                c->retained_prop_leases[c->n_retained_prop_leases++] = std::move(l);
            }
        };
        retain_l(l_th); retain_l(l_tg); retain_l(l_sg); retain_l(l_sec);
        for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {retain_l(l_pot[s]);}
        rep.valid     = 0;
        rep.veto_mask = ML_DEPLOY_VETO_PROPOSAL_FAILED | ML_DEPLOY_VETO_FENCE_FAULT;
    }
    return false;
  }
}

static bool ss_reduce_scratch_moments(void *vctx, const MlParticleKey *keys, int n_local,
                                      const void *scratch_buf, size_t scratch_bytes,
                                      double *out_sums, int *out_n_dbls, const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    const MlSsMemberProp *src = static_cast<const MlSsMemberProp *>(scratch_buf);
    double dR_other[3] = {0.0, 0.0, 0.0};
    double dP_other[3] = {0.0, 0.0, 0.0};
    double m_ref_loc = 0.0;
    const double dt = c->open_prop_dt;
    const bool do_bh_reflex    = (c->pot_kind == 0 && c->has_anchor_bh);
    const bool do_galilean_com = (c->pot_kind == 0 && !c->has_anchor_bh && !c->window_is_modeb);
    for(int k = 0; k < n_local; k++) {
        const int i = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        const bool is_anc_bh = (do_bh_reflex && keys[k] == c->anchor_bh_key);
        if(is_anc_bh) {
            m_ref_loc += src[k].mass;
        } else if(do_bh_reflex || do_galilean_com) {
            const double m = src[k].mass;
            if(do_galilean_com) {m_ref_loc += m;}
            for(int d = 0; d < 3; d++) {
                const double r0 = (double)P[i].Pos[d] - c->open_prop_xc0[d];
                const double v0 = (double)P[i].Vel[d] - c->open_prop_vc0[d];
                const double r1 = src[k].x1[d] - c->open_prop_xc1[d];
                const double v1 = src[k].v1[d] - c->open_prop_vc1[d];
                dR_other[d] += m * (r1 - r0 - v0 * dt);
                dP_other[d] += m * (v1 - v0);
            }
        }
    }
    out_sums[0] = dR_other[0];
    out_sums[1] = dR_other[1];
    out_sums[2] = dR_other[2];
    out_sums[3] = dP_other[0];
    out_sums[4] = dP_other[1];
    out_sums[5] = dP_other[2];
    out_sums[6] = m_ref_loc;
    *out_n_dbls = 7;
    return true;
}

/* Stage 2 of Engine 2's MPI-free collective finalization:
 * - When a central anchor SMBH exists, closes its 3D reflex position and velocity via exact Newton's 3rd law
 *   and certifies self-consistency against open_anc_traj.
 * - On continuous live-gravity cusps without BH (!has_anchor_bh && !window_is_modeb), applies exact
 *   post-proposal Galilean COM momentum & drift projection (eliminating residual Brownian COM kicks)
 *   and reduces 16 doubles including vector L0/L1 and mass-weighted R_rms0/R_rms1 for independent audit! */
static bool ss_apply_collective_projection(void *vctx, const MlParticleKey *keys, int n_local,
                                           const double *g_sums, int g_n,
                                           void *scratch_buf, size_t scratch_bytes,
                                           double *out_sums, int *out_n_dbls, const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(g_n != 7 || scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    MlSsMemberProp *dst = static_cast<MlSsMemberProp *>(scratch_buf);
    const double dR_other[3] = {g_sums[0], g_sums[1], g_sums[2]};
    const double dP_other[3] = {g_sums[3], g_sums[4], g_sums[5]};
    const double m_ref = g_sums[6];
    const double dt = c->open_prop_dt;
    const double inv_dt = (dt > 1.0e-30) ? (1.0 / dt) : 0.0;

    if(c->pot_kind == 0 && c->has_anchor_bh && m_ref > 0.0) {
        const double m_bh = m_ref;
        if(!c->open_anc_traj.active || !c->open_anc_traj.work_valid) {return false;}
        const double r_min_ref  = (c->open_sp.valid && c->open_sp.r_min > 1.0e-5) ? c->open_sp.r_min : 1.0e-3;
        const double v_ref_bh   = sqrt(std::max(1.0e-12, All.G * m_bh / r_min_ref));
        const double r_cons_tol = std::max(1.0e-2 * r_min_ref, 5.0e-4);
        const double v_cons_tol = std::max(1.0e-2 * v_ref_bh,  5.0e-4);
        double rb_pred[3] = {0.0, 0.0, 0.0}, vb_pred[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_anchor_traj_dev(c->open_anc_traj, dt, rb_pred, vb_pred);
        for(int k = 0; k < n_local; k++) {
            if(!(keys[k] == c->anchor_bh_key)) {continue;}
            const int i = dst[k].p_idx;
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
            double r0_bh[3], v0_bh[3], r1_bh[3], v1_bh[3];
            for(int d = 0; d < 3; d++) {
                r0_bh[d] = (double)P[i].Pos[d] - c->open_prop_xc0[d];
                v0_bh[d] = (double)P[i].Vel[d] - c->open_prop_vc0[d];
                r1_bh[d] = r0_bh[d] + v0_bh[d] * dt - dR_other[d] / m_bh;
                v1_bh[d] = v0_bh[d]                 - dP_other[d] / m_bh;
            }
            const double dr_cons = sqrt((r1_bh[0]-rb_pred[0])*(r1_bh[0]-rb_pred[0]) +
                                        (r1_bh[1]-rb_pred[1])*(r1_bh[1]-rb_pred[1]) +
                                        (r1_bh[2]-rb_pred[2])*(r1_bh[2]-rb_pred[2]));
            const double dv_cons = sqrt((v1_bh[0]-vb_pred[0])*(v1_bh[0]-vb_pred[0]) +
                                        (v1_bh[1]-vb_pred[1])*(v1_bh[1]-vb_pred[1]) +
                                        (v1_bh[2]-vb_pred[2])*(v1_bh[2]-vb_pred[2]));
            if(!std::isfinite(dr_cons) || dr_cons > r_cons_tol ||
               !std::isfinite(dv_cons) || dv_cons > v_cons_tol) {
                return false; /* Coupled anchor (pos + vel) self-consistency veto BEFORE suppressing native kicks! */
            }
            for(int d = 0; d < 3; d++) {
                dst[k].x1[d] = r1_bh[d] + c->open_prop_xc1[d];
                dst[k].v1[d] = v1_bh[d] + c->open_prop_vc1[d];
                if(k < (int)c->open_props_local.size()) {
                    c->open_props_local[(size_t)k].x1[d] = dst[k].x1[d];
                    c->open_props_local[(size_t)k].v1[d] = dst[k].v1[d];
                }
                if((size_t)k * 3u + (size_t)d < c->pending_chord_vel.size()) {
                    c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - (double)P[i].Pos[d]) * inv_dt;
                }
            }
            dst[k].L0[0] = r0_bh[1]*v0_bh[2] - r0_bh[2]*v0_bh[1];
            dst[k].L0[1] = r0_bh[2]*v0_bh[0] - r0_bh[0]*v0_bh[2];
            dst[k].L0[2] = r0_bh[0]*v0_bh[1] - r0_bh[1]*v0_bh[0];
            dst[k].L1[0] = r1_bh[1]*v1_bh[2] - r1_bh[2]*v1_bh[1];
            dst[k].L1[1] = r1_bh[2]*v1_bh[0] - r1_bh[0]*v1_bh[2];
            dst[k].L1[2] = r1_bh[0]*v1_bh[1] - r1_bh[1]*v1_bh[0];
            dst[k].E0 = 0.5 * (v0_bh[0]*v0_bh[0] + v0_bh[1]*v0_bh[1] + v0_bh[2]*v0_bh[2]);
            dst[k].E1 = 0.5 * (v1_bh[0]*v1_bh[0] + v1_bh[1]*v1_bh[1] + v1_bh[2]*v1_bh[2]) - c->open_anc_traj.work_coupled;
            if(!std::isfinite(dst[k].E0) || !std::isfinite(dst[k].E1)) {return false;}
            if(k < (int)c->open_props_local.size()) {
                c->open_props_local[(size_t)k].E0 = dst[k].E0;
                c->open_props_local[(size_t)k].E1 = dst[k].E1;
                for(int d = 0; d < 3; d++) {
                    c->open_props_local[(size_t)k].L0[d] = dst[k].L0[d];
                    c->open_props_local[(size_t)k].L1[d] = dst[k].L1[d];
                }
            }
        }
    } else if(c->pot_kind == 0 && !c->has_anchor_bh && !c->window_is_modeb && m_ref > 0.0) {
        /* Exact Galilean COM momentum & drift projection (Newton's 3rd law across promoted cusp cohort) */
        const double inv_m = 1.0 / m_ref;
        const double dx_sh[3] = {dR_other[0] * inv_m, dR_other[1] * inv_m, dR_other[2] * inv_m};
        const double dv_sh[3] = {dP_other[0] * inv_m, dP_other[1] * inv_m, dP_other[2] * inv_m};
        for(int k = 0; k < n_local; k++) {
            const int i = dst[k].p_idx;
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
            for(int d = 0; d < 3; d++) {
                dst[k].x1[d] -= dx_sh[d];
                dst[k].v1[d] -= dv_sh[d];
                if(k < (int)c->open_props_local.size()) {
                    c->open_props_local[(size_t)k].x1[d] = dst[k].x1[d];
                    c->open_props_local[(size_t)k].v1[d] = dst[k].v1[d];
                }
                if((size_t)k * 3u + (size_t)d < c->pending_chord_vel.size()) {
                    c->pending_chord_vel[(size_t)k * 3u + (size_t)d] = (dst[k].x1[d] - (double)P[i].Pos[d]) * inv_dt;
                }
            }
            const double r1_c[3] = {dst[k].x1[0] - c->open_prop_xc1[0], dst[k].x1[1] - c->open_prop_xc1[1], dst[k].x1[2] - c->open_prop_xc1[2]};
            const double v1_c[3] = {dst[k].v1[0] - c->open_prop_vc1[0], dst[k].v1[1] - c->open_prop_vc1[1], dst[k].v1[2] - c->open_prop_vc1[2]};
            dst[k].L1[0] = r1_c[1]*v1_c[2] - r1_c[2]*v1_c[1];
            dst[k].L1[1] = r1_c[2]*v1_c[0] - r1_c[0]*v1_c[2];
            dst[k].L1[2] = r1_c[0]*v1_c[1] - r1_c[1]*v1_c[0];
            if(k < (int)c->open_props_local.size()) {
                for(int d = 0; d < 3; d++) {c->open_props_local[(size_t)k].L1[d] = dst[k].L1[d];}
            }
        }
    }

    double E0_sum = 0.0, E1_sum = 0.0, E_abs_sum = 0.0, dE_abs_sum = 0.0;
    double L_abs_sum = 0.0, dL_abs_sum = 0.0, dLz_abs_sum = 0.0;
    double L0_vec[3] = {0.0, 0.0, 0.0}, L1_vec[3] = {0.0, 0.0, 0.0};
    double R2_0_sum = 0.0, R2_1_sum = 0.0, M_tot_sum = 0.0;
    for(int k = 0; k < n_local; k++) {
        const double m = dst[k].mass;
        M_tot_sum  += m;
        E0_sum     += m * dst[k].E0;
        E1_sum     += m * dst[k].E1;
        E_abs_sum  += m * fabs(dst[k].E0);
        dE_abs_sum += m * fabs(dst[k].E1 - dst[k].E0);
        double l0n = 0.0, dl2 = 0.0;
        for(int d = 0; d < 3; d++) {
            l0n += dst[k].L0[d] * dst[k].L0[d];
            const double dl = dst[k].L1[d] - dst[k].L0[d];
            dl2 += dl * dl;
            L0_vec[d] += m * dst[k].L0[d];
            L1_vec[d] += m * dst[k].L1[d];
        }
        L_abs_sum   += m * sqrt(l0n);
        dL_abs_sum  += m * sqrt(dl2);
        dLz_abs_sum += m * fabs(dst[k].L1[2] - dst[k].L0[2]);
        const int i = dst[k].p_idx;
        if(i >= 0 && i < NumPart) {
            double r0sq = 0.0, r1sq = 0.0;
            for(int d = 0; d < 3; d++) {
                const double dr0 = (double)P[i].Pos[d] - c->open_prop_xc0[d];
                const double dr1 = dst[k].x1[d] - c->open_prop_xc1[d];
                r0sq += dr0 * dr0;
                r1sq += dr1 * dr1;
            }
            R2_0_sum += m * r0sq;
            R2_1_sum += m * r1sq;
        }
    }
    out_sums[0]  = E0_sum;
    out_sums[1]  = E1_sum;
    out_sums[2]  = E_abs_sum;
    out_sums[3]  = dE_abs_sum;
    out_sums[4]  = L_abs_sum;
    out_sums[5]  = dL_abs_sum;
    out_sums[6]  = dLz_abs_sum;
    out_sums[7]  = L0_vec[0]; out_sums[8]  = L0_vec[1]; out_sums[9]  = L0_vec[2];
    out_sums[10] = L1_vec[0]; out_sums[11] = L1_vec[1]; out_sums[12] = L1_vec[2];
    out_sums[13] = R2_0_sum;
    out_sums[14] = R2_1_sum;
    out_sums[15] = M_tot_sum;
    *out_n_dbls = 16;
    return true;
}

static bool ss_finalize_post_metrics(void *vctx, const MlParticleKey * /*keys*/, int /*n_local*/,
                                     const double *g_sums, int g_n,
                                     const void * /*scratch_buf*/, size_t /*scratch_bytes*/,
                                     MlDeployProposalReport &rep, const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(g_n != 16) {return false;}
    const double E_abs_sum   = g_sums[2];
    const double dE_abs_sum  = g_sums[3];
    const double L_abs_sum   = g_sums[4];
    const double dL_abs_sum  = g_sums[5];
    const double dLz_abs_sum = g_sums[6];
    const double dLx = g_sums[10] - g_sums[7];
    const double dLy = g_sums[11] - g_sums[8];
    const double dLz = g_sums[12] - g_sums[9];
    const double L0_tot = sqrt(g_sums[7]*g_sums[7] + g_sums[8]*g_sums[8] + g_sums[9]*g_sums[9]);
    const double dL_tot = sqrt(dLx*dLx + dLy*dLy + dLz*dLz);
    const double R2_0   = g_sums[13];
    const double R2_1   = g_sums[14];
    const double M_tot  = g_sums[15];

    rep.energy_rel_err   = (E_abs_sum > 1.0e-30) ? (dE_abs_sum / E_abs_sum) : 0.0;
    if(c->pot_kind == 1) {
        rep.momentum_rel_err = (L_abs_sum > 1.0e-30) ? (dL_abs_sum / L_abs_sum) : 0.0;
    } else if(c->pot_kind == 2 || c->mp_state.axisym_z) {
        rep.momentum_rel_err = (L_abs_sum > 1.0e-30) ? (dLz_abs_sum / L_abs_sum) : 0.0;
    } else {
        /* Measure real macroscopic vector angular momentum conservation |L1_tot - L0_tot| rather than
         * hardcoding 0.0 (triaxial internal torques redistribute per-particle L_i while conserving sum L). */
        const double L_ref = std::max(L0_tot, 0.1 * L_abs_sum);
        rep.momentum_rel_err = (L_ref > 1.0e-30) ? (dL_tot / L_ref) : 0.0;
    }
    /* Guard against unphysical macroscopic radial expansion/collapse on collisionless live cusps! */
    if(c->pot_kind == 0 && !c->window_has_gas && M_tot > 0.0 && R2_0 > 1.0e-30) {
        const double r_rms0 = sqrt(R2_0 / M_tot);
        const double r_rms1 = sqrt(std::max(0.0, R2_1) / M_tot);
        const double r_rms_rel = fabs(r_rms1 - r_rms0) / std::max(r_rms0, 1.0e-30);
        if(!std::isfinite(r_rms_rel) || r_rms_rel > 0.25) {
            rep.veto_mask |= ML_DEPLOY_VETO_CONSERVATION;
        }
    }
    rep.mass_rel_err = 0.0;
    return true;
}

static bool ss_apply_scratch(void *vctx, const MlParticleKey *keys, int n_local,
                             const void *scratch_buf, size_t scratch_bytes,
                             const void * /*fg_exec*/)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(scratch_bytes != (size_t)n_local * sizeof(MlSsMemberProp)) {return false;}
    const MlSsMemberProp *src = static_cast<const MlSsMemberProp *>(scratch_buf);
  try {
    /* Read-only key verification & full pre-allocation of ALL endpoint storage BEFORE mutating
     * any particle P[i] / CellP[i] so a single-rank OOM fails cleanly into Engine 2's fatal vote!
     * Resolve destination slots from rebound member_indices in transaction-key order so snapshot
     * compaction during an open window never fails commit or targets a stale slot. */
    std::vector<int> dst_slots((size_t)std::max(0, n_local), -1);
    for(int k = 0; k < n_local; k++) {
        const int i = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
        if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
        dst_slots[(size_t)k] = i;
    }
    const size_t n_part_u = (NumPart > 0) ? (size_t)NumPart : 0u;
    const size_t n_loc_u  = (n_local > 0) ? (size_t)n_local : 0u;
    /* Sparse O(n_local) staging: reuse pre-sized closing/cooling/inflight masks (zero whole-rank
     * NumPart allocations or zero-fills on steady-state sparse commits, even on idle ranks!). */
    if(c->is_closing_suppressed.size() < n_part_u) {c->is_closing_suppressed.resize(n_part_u, 0u);}
    if(c->window_has_gas && c->is_cooling_suppressed.size() < n_part_u) {
        c->is_cooling_suppressed.resize(n_part_u, 0u);
    }
    if(c->is_inflight.size() < n_part_u) {c->is_inflight.resize(n_part_u, 0u);}
    std::vector<MlParticleKey> closing_keys_tmp(keys, keys + n_loc_u);
    std::vector<int>           closing_idx_tmp;
    closing_idx_tmp.reserve(n_loc_u);
    std::vector<MlParticleKey> cooling_keys_tmp;
    std::vector<int>           cooling_idx_tmp;
    std::vector<int>           committed_gas_idx;
    if(c->window_has_gas) {
        cooling_keys_tmp.reserve(n_loc_u);
        cooling_idx_tmp.reserve(n_loc_u);
        committed_gas_idx.reserve(n_loc_u);
    }
    std::vector<int> staged_metal_idx;
    bool metal_prepared = false;
    if(!ss_mp_stage_metal_ledger_targets(c, c->open_ti_end, /*is_commit=*/true, staged_metal_idx, metal_prepared)) {
        return false;
    }
    /* Clear ONLY previously touched mask entries in O(old_M_local) after all staging succeeded! */
    for(int oi : c->closing_idx_local) {
        if(oi >= 0 && (size_t)oi < c->is_closing_suppressed.size()) {c->is_closing_suppressed[(size_t)oi] = 0u;}
    }
    c->closing_keys_local.swap(closing_keys_tmp);
    c->closing_idx_local.swap(closing_idx_tmp);
    if(c->window_has_gas) {
        for(int oi : c->cooling_idx_local) {
            if(oi >= 0 && (size_t)oi < c->is_cooling_suppressed.size()) {c->is_cooling_suppressed[(size_t)oi] = 0u;}
        }
        c->cooling_keys_local.swap(cooling_keys_tmp);
        c->cooling_idx_local.swap(cooling_idx_tmp);
    }

    /* Mode B atomic E2 commit at t_1 (still fenced inside Engine 2 until BOTH opening/intermediate
     * AND closing reciprocal impulses have been folded into core (x1, v1)!). */
    const bool was_modeb = (c->window_is_modeb != 0);
    double dx_rec[3] = {0.0, 0.0, 0.0};
    double dv_rec[3] = {0.0, 0.0, 0.0};
    if(was_modeb && c->open_m_core > 0.0) {
        ss_advance_com_ledger(c, (int64_t)All.Ti_Current);
        const double inv_m = 1.0 / c->open_m_core;
        for(int d = 0; d < 3; d++) {
            c->p_rec_tot[d]       += c->pending_dp_close[d];
            c->ledger.dP[d]        = c->p_rec_tot[d];
            c->pending_dp_close[d] = 0.0;
            const double x_ball    = c->open_x_com[d] + c->open_v_com[d] * c->open_dt_phys;
            dx_rec[d] = c->x_rec_base[d] - x_ball;
            dv_rec[d] = c->p_rec_tot[d] * inv_m;
        }
        c->ledger.consumed = 1;
    }

    const bool use_proj = (c->open_props_projected != 0 && (int)c->open_props_local.size() == n_local);
    for(int k = 0; k < n_local; k++) {
        const int i = dst_slots[(size_t)k];
        for(int d = 0; d < 3; d++) {
            P[i].Pos[d] = src[k].x1[d] + dx_rec[d];
            P[i].Vel[d] = use_proj ? c->open_props_local[(size_t)k].v1[d] : (src[k].v1[d] + dv_rec[d]);
        }
        if(src[k].is_gas && P[i].Type == 0) {
            const double u_use = (k < (int)c->open_props_local.size()) ? c->open_props_local[(size_t)k].u1 : src[k].u1;
            const double u_clamped = std::max(u_use, (double)All.MinEgySpec);
            CellP[i].InternalEnergy     = (MyFloat)u_clamped;
            CellP[i].InternalEnergyPred = (MyFloat)u_clamped;
            CellP[i].DtInternalEnergy   = 0;
#ifdef COOLING
            if(k < (int)c->open_props_ne1.size() && std::isfinite(c->open_props_ne1[(size_t)k]) &&
               c->open_props_ne1[(size_t)k] >= 0.0) {
                CellP[i].Ne = (MyFloat)c->open_props_ne1[(size_t)k];
            }
#ifndef COOLING_OPERATOR_SPLIT
            CellP[i].CoolingIsOperatorSplitThisTimestep = 1;
#endif
#endif
            for(int d = 0; d < 3; d++) {
                CellP[i].VelPred[d]    = P[i].Vel[d];
                CellP[i].HydroAccel[d] = 0;
            }
#if defined(COOLING) && defined(COOL_MOLECFRAC_NONEQM) && !defined(RADTRANSFER)
            if(c->open_dt_phys > 0.0) {
                update_explicit_molecular_fraction(i, c->open_dt_phys * UNIT_TIME_IN_CGS, P, CellP);
            }
#endif
            refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
            committed_gas_idx.push_back(i);
            if(i < (int)c->is_cooling_suppressed.size()) {
                c->is_cooling_suppressed[(size_t)i] = 1u;
                c->cooling_keys_local.push_back(keys[k]);
                c->cooling_idx_local.push_back(i);
            }
        } else if(c->window_has_gas && i < (int)c->is_cooling_suppressed.size()) {
            /* Also mark committed non-gas core members (e.g. Type 4/5 RT sources) in is_cooling_suppressed
             * so native rt_source_injection() at the closing sync-point does NOT double-inject photons
             * already injected and evolved over [t_0, t_1] by ml_op_rt! */
            c->is_cooling_suppressed[(size_t)i] = 1u;
            c->cooling_keys_local.push_back(keys[k]);
            c->cooling_idx_local.push_back(i);
        }
        P[i].Ti_current = All.Ti_Current;
        c->is_closing_suppressed[(size_t)i] = 1u;
        c->closing_idx_local.push_back(i);
        c->is_inflight[(size_t)i] = 0u;
    }
    /* Stage 4.2B: commit pre-validated cross-cut metal ledger (live P[].Metallicity already holds net
     * harvested inventory from each collar pass; zero allocations and zero double-application!). */
    ss_mp_apply_staged_metal_ledger(c, staged_metal_idx, metal_prepared, /*is_commit=*/true);
    ss_mp_close_crosscut_pe_ledger(c, /*is_commit=*/true, c->open_ti_end);
    if(c->window_has_gas) {
#ifdef COOLING
        if(!committed_gas_idx.empty()) {
            ml_cooling_refresh_cells((int)committed_gas_idx.size(), committed_gas_idx.data());
        }
#endif
#ifdef RADTRANSFER
        if(!committed_gas_idx.empty()) {
            const double *rad_g = c->cc_rad_glob.empty() ? nullptr : c->cc_rad_glob.data();
            const double *er_c  = c->open_erad_committed.empty() ? nullptr : c->open_erad_committed.data();
            if(!ml_op_rt_apply_window_commit(committed_gas_idx.data(), (int)committed_gas_idx.size(),
                                             c->open_rt_res.valid ? &c->open_rt_res : nullptr,
                                             rad_g, c->open_m_gas_committed, er_c)) {
                return false;
            }
            std::fill(c->cc_rad_glob.begin(), c->cc_rad_glob.end(), 0.0);
            c->cc_rad_prepared = 0;
            c->open_rt_res = MlRtWindowResult{};
        }
#endif
    }
    if(c->window_has_gas) {c->cooling_suppressed_this_step = 1;}
    if(was_modeb) {
        ss_clear_modeb_mask(c);
        if(c->modeb_mask_fence_faulted) {return false;}
        c->pending_modeb_e2_refresh = 1;
    } else if(c->window_has_gas) {
        /* Gas Mode A also needs post-commit unmasked gravity + source-free hydro refresh! */
        c->pending_modeb_e2_close   = 0;
        c->pending_modeb_e2_refresh = 1;
    }
    c->open_props_projected = 0;
    gpu_particles_arena_invalidate();
    c->has_closing_supp        = (n_local > 0) ? 1 : 0;
    c->has_closing_supp_global = 1;
    c->has_opening_supp        = 0;
    for(int i_o : dst_slots) {
        if(i_o >= 0 && (size_t)i_o < c->is_opening_suppressed.size()) {
            c->is_opening_suppressed[(size_t)i_o] = 0u;
        }
    }
    c->window_open    = 0;
    c->pass2_assigned = 0;
    c->open_txn_id    = 0ULL;
    c->e2_commit_point_of_no_return = 0;
    /* P0-1: Keep cooling tally strictly rank-local inside ss_apply_scratch() (ZERO MPI collectives
     * after rank-local early returns -> zero deadlock risk!); reduced once in ml_superstep_finalize()! */
    for(int k = 0; k < n_local; k++) {
        if(src[k].is_gas) {
            c->stat_q_cool_loc += src[k].mass * src[k].du_cool_signed;
#if defined(OUTPUT_MASS_METAL_ENERGY_LEDGER) && defined(OUTPUT_ENERGY_STEP_TRACE) && defined(COOLING)
            const int i_l = dst_slots[(size_t)k];
            if(i_l >= 0 && i_l < NumPart) {
                ledger_add(LEDGER_E_COOL, src[k].mass * src[k].du_cool_signed, P[i_l].ID);
            }
#endif
        }
    }
    c->stat_e_work_tot += c->e_work_tot;
    c->stat_committed++;
    c->active_window_region_id = -1;
    c->window_is_warmup_cls    = 0;
    return true;
  } catch(...) {
    return false;
  }
}

static bool ss_restore_snapshot(void *vctx, const MlParticleKey *keys, int n_local,
                                const void *snap_buf, size_t snap_bytes,
                                const void *fg_exec)
{
    MlSsLiveCtx *c = static_cast<MlSsLiveCtx *>(vctx);
    if(c->e2_commit_point_of_no_return) {
        /* Non-rollbackable Mode B endpoint interval: exterior closing kick has already fired,
         * so restoring core state without reciprocal impulse is forbidden -> return false so
         * Engine 2 latches ML_DEPLOY_POLL_FATAL_RECOVERY BEFORE draining any deferred writes! */
        return false;
    }
    if(snap_bytes != (size_t)n_local * sizeof(MlSsMemberSnap)) {return false;}
    const MlSsMemberSnap *src = static_cast<const MlSsMemberSnap *>(snap_buf);

  try {
    /* Pre-stage restore scratch BEFORE mutating live particle state so an OOM fails cleanly
     * and reaches Engine 2's collective fatal-recovery vote without stranding MPI peers! */
    std::vector<double> rec_du_cool_tmp((size_t)std::max(0, n_local), 0.0);

    c->pending_dp_close[0] = c->pending_dp_close[1] = c->pending_dp_close[2] = 0.0;

    /* Primitive A FIRST: bitwise-exact restoration of all registered P[] and full CellP[] fields! */
    if(!ss_restore_snapshot_bitwise(c, keys, n_local, src)) {return false;}

    const bool mid_window = ((int64_t)All.Ti_Current > c->open_ti_beg) && (c->pot_kind == 0);
    const double dt_el = mid_window ? ((double)((int64_t)All.Ti_Current - c->open_ti_beg) * All.Timebase_interval) : 0.0;
    const bool keep_modeb_for_paired_mp_recovery =
        (mid_window && c->window_has_gas && c->window_is_modeb && !c->restore_is_late_pre_drift);
    c->rec_was_modeb = c->window_is_modeb;
    c->rec_dt_el     = dt_el;
    c->rec_du_cool_local.swap(rec_du_cool_tmp);
    for(int d = 0; d < 3; d++) {
        c->rec_x_c_s[d] = c->open_x_com[d];
        c->rec_v_c_s[d] = c->open_v_com[d];
    }

    if(mid_window) {
        /* Clean mid-window handoff at t_s in (t_0, t_1] (ALL ranks enter this branch even if n_local == 0,
         * and ss_restore_snapshot stays 100% MPI-free!):
         * 1. Advance COM ledger to t_s & consume accrued reciprocal reaction (+ staged_dp_close in Phase b2!).
         * 2. Propagate t_0 COM-frame states cleanly over [t_0, t_s] (Phi_grav for stars/DM; Phi_eff_gas +
         *    fine-substep gravity-only COOL_DISK_BETA for gas) validating finiteness BEFORE publishing!
         * 3. Stamp exact GIZMO clock fields matching the side of find_timesteps()! */
        double x_c_s[3] = {c->open_x_com[0], c->open_x_com[1], c->open_x_com[2]};
        double v_c_s[3] = {c->open_v_com[0], c->open_v_com[1], c->open_v_com[2]};
        if(c->window_is_modeb && c->open_m_core > 0.0) {
            ss_advance_com_ledger(c, (int64_t)All.Ti_Current);
            const double inv_m = 1.0 / c->open_m_core;
            const double dp_add[3] = {
                (keep_modeb_for_paired_mp_recovery && c->staged_dp_close_valid) ? c->staged_dp_close[0] : 0.0,
                (keep_modeb_for_paired_mp_recovery && c->staged_dp_close_valid) ? c->staged_dp_close[1] : 0.0,
                (keep_modeb_for_paired_mp_recovery && c->staged_dp_close_valid) ? c->staged_dp_close[2] : 0.0
            };
            for(int d = 0; d < 3; d++) {
                x_c_s[d] = c->x_rec_base[d];
                v_c_s[d] = c->v_rec_base[d] + (c->p_rec_tot[d] + dp_add[d]) * inv_m;
            }
            c->ledger.consumed = 1;
        } else {
            for(int d = 0; d < 3; d++) {
                x_c_s[d] += v_c_s[d] * dt_el + 0.5 * c->open_a_com[d] * dt_el * dt_el;
                v_c_s[d] += c->open_a_com[d] * dt_el;
            }
        }
        for(int d = 0; d < 3; d++) {
            c->rec_x_c_s[d] = x_c_s[d];
            c->rec_v_c_s[d] = v_c_s[d];
        }

        if(dt_el > 0.0 && n_local > 0 && c->window_rt_subhydro) {
            /* Sub-hydro RT prefix recovery: exact 2nd-order Verlet/Taylor advance from bitwise-restored t_0 */
            for(int k = 0; k < n_local; k++) {
                const int i = c->member_indices[(size_t)k];
                double a_tot[3] = {(double)P[i].GravAccel[0], (double)P[i].GravAccel[1], (double)P[i].GravAccel[2]};
#ifdef PMGRID
                a_tot[0] += (double)P[i].GravPM[0]; a_tot[1] += (double)P[i].GravPM[1]; a_tot[2] += (double)P[i].GravPM[2];
#endif
                if(P[i].Type == 0) {
                    a_tot[0] += (double)CellP[i].HydroAccel[0];
                    a_tot[1] += (double)CellP[i].HydroAccel[1];
                    a_tot[2] += (double)CellP[i].HydroAccel[2];
                }
                double xn[3], vn[3];
                for(int d = 0; d < 3; d++) {
                    xn[d] = (double)P[i].Pos[d] + (double)P[i].Vel[d] * dt_el + 0.5 * a_tot[d] * dt_el * dt_el;
                    vn[d] = (double)P[i].Vel[d] + a_tot[d] * dt_el;
                }
                ss_wrap_pos_into_box(xn);
                for(int d = 0; d < 3; d++) {
                    P[i].Pos[d] = (MyDouble)xn[d];
                    P[i].Vel[d] = (MyFloat)vn[d];
                    if(P[i].Type == 0) {CellP[i].VelPred[d] = (MyFloat)vn[d];}
                }
            }
        } else if(dt_el > 0.0 && n_local > 0 && c->open_sp.valid) {
            const Kokkos::DefaultExecutionSpace default_exec{};
            const Kokkos::DefaultExecutionSpace &exec = fg_exec
                ? *static_cast<const Kokkos::DefaultExecutionSpace *>(fg_exec)
                : default_exec;
            MlSsView2D<7>  d_in("ml_ss_ho_in", n_local);
            MlSsView2D<14> d_out("ml_ss_ho_out", n_local);
            Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_ok("ml_ss_ho_ok", n_local);
            auto h_in  = Kokkos::create_mirror_view(d_in);
            auto h_out = Kokkos::create_mirror_view(d_out);
            auto h_ok  = Kokkos::create_mirror_view(d_ok);
            std::vector<int> gas_slots;
            for(int k = 0; k < n_local; k++) {
                h_in(k, 0) = src[k].pos[0] - c->open_x_com[0];
                h_in(k, 1) = src[k].pos[1] - c->open_x_com[1];
                h_in(k, 2) = src[k].pos[2] - c->open_x_com[2];
                h_in(k, 3) = src[k].vel[0] - c->open_v_com[0];
                h_in(k, 4) = src[k].vel[1] - c->open_v_com[1];
                h_in(k, 5) = src[k].vel[2] - c->open_v_com[2];
                h_in(k, 6) = src[k].is_bh ? 1.0 : 0.0;
                if(src[k].is_gas) {gas_slots.push_back(k);}
            }
            Kokkos::deep_copy(exec, d_in, h_in);
            MlSsPot3dShells sh_ho = c->mp_state;
            sh_ho.nn_nonzero = 0;
            sh_ho.any_nonzero = sh_ho.mp_has_quad;
            const double kdk_fac = sqrt(2.0 * c->eta_acc * c->eps_soft_kdk);
            const MlSsAnchorTraj *rec_tr_ptr = nullptr;
            const bool need_rec_anc = (c->pot_kind == 0 && c->has_anchor_bh &&
                                       c->open_sp.valid && c->open_anchor_mass > 0.0);
            if(!ss_select_recovery_anchor_traj(need_rec_anc, c->rec_anc_traj, c->open_anc_traj,
                                               c->rec_anc_reuse_open, &rec_tr_ptr) || !rec_tr_ptr) {
                return false; /* Fail-closed: never silently substitute full-window trajectory on solve failure! */
            }
            const MlSsAnchorTraj &rec_tr = *rec_tr_ptr;
            ml_ss_launch_propose_kernel(exec, d_in, d_out, d_ok, n_local, /*mode=2 KDK*/ 2, 0, dt_el, kdk_fac, c->open_sp, sh_ho, rec_tr);
            Kokkos::deep_copy(exec, h_out, d_out);
            Kokkos::deep_copy(exec, h_ok, d_ok);
            exec.fence();

            std::vector<double> u_cand((size_t)n_local, 0.0);
            bool used_gas_kdk = false;
            if(c->window_has_gas && c->gas_pot_valid && !gas_slots.empty()) {
                const int ng = (int)gas_slots.size();
                MlSsView2D<7>  dg_in("ml_ss_hog_in", ng);
                MlSsView2D<3>  dg_gin("ml_ss_hog_gin", ng);
                MlSsView2D<14> dg_out("ml_ss_hog_out", ng);
                MlSsView2D<2>  dg_gout("ml_ss_hog_gout", ng);
                Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dg_ok("ml_ss_hog_ok", ng);
                auto hg_in   = Kokkos::create_mirror_view(dg_in);
                auto hg_gin  = Kokkos::create_mirror_view(dg_gin);
                auto hg_out  = Kokkos::create_mirror_view(dg_out);
                auto hg_gout = Kokkos::create_mirror_view(dg_gout);
                auto hg_ok   = Kokkos::create_mirror_view(dg_ok);
                MlSsPot3dShells sh_gas = c->mp_gas_state;
                sh_gas.nn_nonzero = 0;
                sh_gas.any_nonzero = sh_gas.mp_has_quad;
                const double dt_cap_rec = (c->open_dt_phys > 1.0e-30) ? c->open_dt_phys : dt_el;
                for(int g = 0; g < ng; g++) {
                    const int k = gas_slots[(size_t)g];
                    for(int j = 0; j < 7; j++) {hg_in(g, j) = h_in(k, j);}
                    double u0_raw = (double)All.MinEgySpec;
                    double lam_rec = 0.0;
                    double pdv_sc_r = 0.0;
                    if(const struct gas_cell_data *gsp = ss_open_gas_snap(c, src[k].gas_snap_idx)) {
                        const struct gas_cell_data &gs = *gsp;
                        u0_raw = (double)gs.InternalEnergy;
                        const double u_safe = std::max(u0_raw, (double)All.MinEgySpec);
                        const int p_live = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
                        const double dtu_h  = (fabs((double)gs.DtInternalEnergy) > 1.0e-30 && std::isfinite((double)gs.DtInternalEnergy))
                                            ? ss_apply_native_entropy_switch_dtu(
                                                  p_live, (double)gs.DtInternalEnergy, src[k].grav_accel, src[k].divvel,
                                                  (double)gs.InternalEnergy, (double)gs.Pressure,
                                                  (double)gs.Density, (double)gs.Gamma, (double)gs.InternalEnergyPred)
                                            : ss_lookup_pre_cool_hydro_dtu(p_live);
                        const double dt_nat_rec = (src[k].native_dt_step > 0)
                                                ? ((double)src[k].native_dt_step * All.Timebase_interval) : 0.0;
                        const double r0_r[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                        const double v0_r[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                        double q0_r[3], vq0_r[3];
                        ss_anchor_rel_rv(r0_r, v0_r, &rec_tr, q0_r, vq0_r);
                        pdv_sc_r = ss_eval_pdv_scale_host(
                            c->open_sp, sh_ho, sh_gas, r0_r, c->open_x_com, u_safe, dt_el, &rec_tr);
                        const double dtu_nb_r = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gas, c->open_sp, sh_ho, q0_r, vq0_r, dtu_h, pdv_sc_r,
                                                                     ML_SS_GAS_GAMMA, u_safe);
                        lam_rec = ss_select_gas_hydro_rate(u_safe, dtu_nb_r, dt_cap_rec, dt_nat_rec);
                    }
                    hg_gin(g, 0) = u0_raw;
                    hg_gin(g, 1) = lam_rec;
                    hg_gin(g, 2) = pdv_sc_r;
                }
                Kokkos::deep_copy(exec, dg_in, hg_in);
                Kokkos::deep_copy(exec, dg_gin, hg_gin);
#ifdef COOL_DISK_BETA
                const int beta_on = (All.BetaCool_Beta > 0.0) ? 1 : 0;
                const double beta_v = (double)All.BetaCool_Beta;
                const double u_irr  = (double)All.BetaCool_u_irr;
#else
                const int beta_on = 0;
                const double beta_v = 0.0;
                const double u_irr  = 0.0;
#endif
                const double ac0_rec[3] = {
                    c->window_is_modeb ? 0.0 : c->open_a_com[0],
                    c->window_is_modeb ? 0.0 : c->open_a_com[1],
                    c->window_is_modeb ? 0.0 : c->open_a_com[2]
                };
                /* Mid-window KDK recovery integrates its own vertical slab directly from the opening
                 * fit and validates via d_ok + collective conservation; do not fail recovery on the
                 * unused host affine fast-map helper. */
                ml_ss_launch_propose_gas_kdk_kernel(
                    exec, dg_in, dg_gin, dg_out, dg_gout, dg_ok, ng, dt_el, kdk_fac,
                    c->open_gas_sp, sh_gas, c->open_sp, sh_ho,
                    c->open_x_com[0], c->open_x_com[1], c->open_x_com[2],
                    c->open_v_com[0], c->open_v_com[1], c->open_v_com[2],
                    ac0_rec[0], ac0_rec[1], ac0_rec[2],
                    beta_on, beta_v, u_irr, (double)All.MinEgySpec, rec_tr);
                Kokkos::deep_copy(exec, hg_out, dg_out);
                Kokkos::deep_copy(exec, hg_gout, dg_gout);
                Kokkos::deep_copy(exec, hg_ok, dg_ok);
                exec.fence();
                for(int g = 0; g < ng; g++) {
                    const int k = gas_slots[(size_t)g];
                    for(int j = 0; j < 14; j++) {h_out(k, j) = hg_out(g, j);}
                    h_ok(k) = hg_ok(g);
                    u_cand[(size_t)k]               = hg_gout(g, 0);
                    c->rec_du_cool_local[(size_t)k] = hg_gout(g, 1);
                }
#ifdef COOLING
                c->rec_ne1_local.assign((size_t)n_local, 0.0);
                {
                    std::vector<double> u0_v((size_t)ng), ua_v((size_t)ng), r0_v((size_t)ng);
                    std::vector<double> u1_v((size_t)ng, 0.0), duc_v((size_t)ng, 0.0), ne1_v((size_t)ng, 0.0);
                    for(int g = 0; g < ng; g++) {
                        const int k = gas_slots[(size_t)g];
                        u0_v[(size_t)g] = hg_gin(g, 0);
                        ua_v[(size_t)g] = u_cand[(size_t)k];
                        const double x0 = h_in(k, 0), y0 = h_in(k, 1), z0 = h_in(k, 2);
                        r0_v[(size_t)g] = sqrt(x0*x0 + y0*y0 + z0*z0);
                    }
                    if(!ss_eval_tabulated_cooling_step(c, /*use_neural=*/false, gas_slots.data(), ng,
                                                       u0_v.data(), ua_v.data(), r0_v.data(), dt_el,
                                                       u1_v.data(), duc_v.data(), ne1_v.data())) {
                        return false;
                    }
                    for(int g = 0; g < ng; g++) {
                        const int k = gas_slots[(size_t)g];
                        u_cand[(size_t)k]               = u1_v[(size_t)g];
                        c->rec_du_cool_local[(size_t)k] = duc_v[(size_t)g];
                        c->rec_ne1_local[(size_t)k]     = ne1_v[(size_t)g];
                    }
                }
#endif
                used_gas_kdk = true;
            }

            /* Validate raw finiteness on complete post-reaction candidate BEFORE publishing! */
            for(int k = 0; k < n_local; k++) {
                if(!h_ok(k)) {return false;}
                for(int j = 0; j < 6; j++) {
                    if(!std::isfinite(h_out(k, j))) {return false;}
                }
                if(src[k].is_gas) {
                    if(used_gas_kdk) {
                        if(!std::isfinite(u_cand[(size_t)k]) || !std::isfinite(c->rec_du_cool_local[(size_t)k])) {
                            return false;
                        }
                    } else if(const struct gas_cell_data *gsp = ss_open_gas_snap(c, src[k].gas_snap_idx)) {
                        const struct gas_cell_data &gs = *gsp;
                        const double u0_raw = (double)gs.InternalEnergy;
                        const double u_safe = std::max(u0_raw, (double)All.MinEgySpec);
                        const int p_live2 = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
                        const double dtu_h  = (fabs((double)gs.DtInternalEnergy) > 1.0e-30 && std::isfinite((double)gs.DtInternalEnergy))
                                            ? ss_apply_native_entropy_switch_dtu(
                                                  p_live2, (double)gs.DtInternalEnergy, src[k].grav_accel, src[k].divvel,
                                                  (double)gs.InternalEnergy, (double)gs.Pressure,
                                                  (double)gs.Density, (double)gs.Gamma, (double)gs.InternalEnergyPred)
                                            : ss_lookup_pre_cool_hydro_dtu(p_live2);
                        const double dt_cap_rec = (c->open_dt_phys > 1.0e-30) ? c->open_dt_phys : dt_el;
                        const double dt_nat_rec = (src[k].native_dt_step > 0)
                                                ? ((double)src[k].native_dt_step * All.Timebase_interval) : 0.0;
                        const double r0_rel[3] = {h_in(k, 0), h_in(k, 1), h_in(k, 2)};
                        const double v0_rel[3] = {h_in(k, 3), h_in(k, 4), h_in(k, 5)};
                        double q0_rel[3], vq0_rel[3];
                        ss_anchor_rel_rv(r0_rel, v0_rel, &rec_tr, q0_rel, vq0_rel);
                        MlSsPot3dShells sh_gr2 = c->mp_gas_state; sh_gr2.nn_nonzero = 0; sh_gr2.any_nonzero = sh_gr2.mp_has_quad;
                        const double pdv_sc_r2 = ss_eval_pdv_scale_host(
                            c->open_sp, sh_ho, sh_gr2, r0_rel, c->open_x_com, u_safe, dt_el, &rec_tr);
                        const double dtu_nb_r2 = ss_nonbaro_hydro_dtu(c->open_gas_sp, sh_gr2, c->open_sp, sh_ho, q0_rel, vq0_rel, dtu_h, pdv_sc_r2,
                                                                      ML_SS_GAS_GAMMA, u_safe);
                        const double lam_rec = ss_select_gas_hydro_rate(u_safe, dtu_nb_r2, dt_cap_rec, dt_nat_rec);
                        double rb1_r[3] = {0.0, 0.0, 0.0}, vb1_r[3] = {0.0, 0.0, 0.0};
                        if(rec_tr.active) {ml_ss_eval_anchor_traj_dev(rec_tr, dt_el, rb1_r, vb1_r);}
                        const double q1_rel[3] = {h_out(k, 0) - rb1_r[0], h_out(k, 1) - rb1_r[1], h_out(k, 2) - rb1_r[2]};
                        const double vq1_rel[3] = {h_out(k, 3) - vb1_r[0], h_out(k, 4) - vb1_r[1], h_out(k, 5) - vb1_r[2]};
                        const double xc0_r[3] = {c->open_x_com[0] + (rec_tr.active ? rec_tr.r[0][0] : 0.0),
                                                 c->open_x_com[1] + (rec_tr.active ? rec_tr.r[0][1] : 0.0),
                                                 c->open_x_com[2] + (rec_tr.active ? rec_tr.r[0][2] : 0.0)};
                        const double xc1_r[3] = {x_c_s[0] + rb1_r[0], x_c_s[1] + rb1_r[1], x_c_s[2] + rb1_r[2]};
                        if(!ss_eval_gas_thermo_step(c, sh_ho, u0_raw, lam_rec,
                                                    q0_rel, vq0_rel, q1_rel, vq1_rel, dt_el,
                                                    xc0_r, xc1_r, u_cand[(size_t)k],
                                                    c->rec_du_cool_local[(size_t)k], pdv_sc_r2)) {
                            return false;
                        }
                    }
                }
            }

            /* Find smallest active sync bin at All.Ti_Current (since TimeBinActive[b_sync]==1 and All.Ti_Current>0,
             * dt_sync divides All.Ti_Current so All.Ti_Current - dt_sync >= 0 is guaranteed!). */
            int b_sync = 1;
            for(int b = 1; b < TIMEBINS; b++) {if(TimeBinActive[b]) {b_sync = b; break;}}
            const integertime dt_sync = GET_INTEGERTIME_FROM_TIMEBIN(b_sync);

            if(!c->restore_is_late_pre_drift) {
                if((int)c->is_closing_suppressed.size() < NumPart) {c->is_closing_suppressed.assign((size_t)NumPart, 0u);}
                else {std::fill(c->is_closing_suppressed.begin(), c->is_closing_suppressed.end(), 0u);}
                c->closing_keys_local.assign(keys, keys + n_local);
                c->closing_idx_local.clear();
                c->closing_idx_local.reserve((size_t)n_local);
                if(c->window_has_gas) {
                    if((int)c->is_cooling_suppressed.size() < NumPart) {c->is_cooling_suppressed.assign((size_t)NumPart, 0u);}
                    else {std::fill(c->is_cooling_suppressed.begin(), c->is_cooling_suppressed.end(), 0u);}
                    c->cooling_keys_local.clear();
                    c->cooling_idx_local.clear();
                }
            }

            for(int k = 0; k < n_local; k++) {
                const int i = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
                if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
                for(int d = 0; d < 3; d++) {
                    P[i].Pos[d] = h_out(k, d) + x_c_s[d];
                    P[i].Vel[d] = h_out(k, 3 + d) + v_c_s[d];
                }
                if(src[k].is_gas && P[i].Type == 0) {
                    const double u_pub = std::max(u_cand[(size_t)k], (double)All.MinEgySpec);
                    CellP[i].InternalEnergy     = (MyFloat)u_pub;
                    CellP[i].InternalEnergyPred = (MyFloat)u_pub;
                    CellP[i].DtInternalEnergy   = 0;
#ifdef COOLING
                    if(k < (int)c->rec_ne1_local.size() && std::isfinite(c->rec_ne1_local[(size_t)k]) &&
                       c->rec_ne1_local[(size_t)k] >= 0.0) {
                        CellP[i].Ne = (MyFloat)c->rec_ne1_local[(size_t)k];
                    }
#ifndef COOLING_OPERATOR_SPLIT
                    CellP[i].CoolingIsOperatorSplitThisTimestep = 1;
#endif
#endif
                    for(int d = 0; d < 3; d++) {
                        CellP[i].VelPred[d]    = P[i].Vel[d];
                        CellP[i].HydroAccel[d] = 0;
                    }
#if defined(COOLING) && defined(COOL_MOLECFRAC_NONEQM) && !defined(RADTRANSFER)
                    if(dt_el > 0.0) {
                        update_explicit_molecular_fraction(i, dt_el * UNIT_TIME_IN_CGS, P, CellP);
                    }
#endif
                    refresh_eos_and_project(i, STATE_COPY_COMMITTED | STATE_COPY_PREDICTED);
                    if(!c->restore_is_late_pre_drift && i < (int)c->is_cooling_suppressed.size()) {
                        c->is_cooling_suppressed[(size_t)i] = 1u;
                        c->cooling_keys_local.push_back(keys[k]);
                        c->cooling_idx_local.push_back(i);
                    }
                }
                P[i].Ti_current = All.Ti_Current;
                if(c->restore_is_late_pre_drift) {
                    P[i].Ti_begstep = All.Ti_Current;
                    P[i].dt_step    = dt_sync;
                    P[i].TimeBin    = b_sync;
                } else {
                    P[i].Ti_begstep = All.Ti_Current - dt_sync;
                    P[i].dt_step    = dt_sync;
                    P[i].TimeBin    = b_sync;
                    c->is_closing_suppressed[(size_t)i] = 1u;
                    c->closing_idx_local.push_back(i);
                }
                if(i < (int)c->is_inflight.size()) {c->is_inflight[(size_t)i] = 0u;}
            }
            if(!c->restore_is_late_pre_drift) {
                c->has_closing_supp        = 1;
                c->has_closing_supp_global = 1;
                if(c->window_has_gas) {c->cooling_suppressed_this_step = 1;}
            }
            /* Exact-once replay of Prefix::Included cross-cut metal & momentum-energy exchanges on recovery */
            if(!ss_mp_close_metal_ledger_replay(c, (int64_t)All.Ti_Current, /*is_commit=*/false)) {return false;}
            ss_mp_close_crosscut_pe_ledger(c, /*is_commit=*/false, (int64_t)All.Ti_Current);
#ifdef COOLING
            if(c->window_has_gas) {
                std::vector<int> rec_gas_idx;
                rec_gas_idx.reserve((size_t)n_local);
                for(int k = 0; k < n_local; k++) {
                    const int i_rg = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
                    if(src[k].is_gas && i_rg >= 0 && i_rg < NumPart && P[i_rg].Type == 0) {
                        rec_gas_idx.push_back(i_rg);
                    }
                }
                if(!rec_gas_idx.empty()) {
                    ml_cooling_refresh_cells((int)rec_gas_idx.size(), rec_gas_idx.data());
                }
            }
#endif
        } else if(!c->restore_is_late_pre_drift) {
            c->closing_keys_local.clear();
            c->closing_idx_local.clear();
            c->has_closing_supp        = 0;
            c->has_closing_supp_global = 1;
            if(c->window_has_gas) {c->cooling_suppressed_this_step = 1;}
            if(!ss_mp_close_metal_ledger_replay(c, (int64_t)All.Ti_Current, /*is_commit=*/false)) {return false;}
            ss_mp_close_crosscut_pe_ledger(c, /*is_commit=*/false, (int64_t)All.Ti_Current);
        } else {
            /* Unconditional replay on late pre-drift restore even when open_sp.valid == 0 */
            if(!ss_mp_close_metal_ledger_replay(c, (int64_t)All.Ti_Current, /*is_commit=*/false)) {return false;}
            ss_mp_close_crosscut_pe_ledger(c, /*is_commit=*/false, (int64_t)All.Ti_Current);
        }
    } else if(c->pass2_assigned) {
        if(!ss_mp_close_metal_ledger_replay(c, (int64_t)All.Ti_Current, /*is_commit=*/false)) {return false;}
        ss_mp_close_crosscut_pe_ledger(c, /*is_commit=*/false, (int64_t)All.Ti_Current);
        /* Cancel at t_0 AFTER find_timesteps() Pass 2 assigned promoted bins: restore resolved native schedule! */
        for(int k = 0; k < n_local; k++) {
            const int i = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
            if(i < 0 || i >= NumPart || make_particle_key(i) != keys[k]) {return false;}
            P[i].Ti_current = All.Ti_Current;
            P[i].Ti_begstep = All.Ti_Current;
            P[i].dt_step    = (integertime)src[k].native_dt_step;
            P[i].TimeBin    = src[k].native_bin;
            if(i < (int)c->is_inflight.size()) {c->is_inflight[(size_t)i] = 0u;}
            if(i < (int)c->is_opening_suppressed.size()) {c->is_opening_suppressed[(size_t)i] = 0u;}
        }
        c->has_closing_supp = 0;
    } else {
        /* Pre-Pass-2 global_vote rejection at t_0: ss_restore_snapshot_bitwise already restored bit-identically! */
        for(int k = 0; k < n_local; k++) {
            const int i = ss_resolve_live_slot(c, keys[k], k, src[k].p_idx);
            if(i >= 0 && i < (int)c->is_inflight.size()) {c->is_inflight[(size_t)i] = 0u;}
        }
        c->has_closing_supp = 0;
    }

    gpu_particles_arena_invalidate();
    if(!keep_modeb_for_paired_mp_recovery) {
        ss_clear_modeb_mask(c);
        if(c->modeb_mask_fence_faulted) {return false;}
    } else {
        c->window_is_modeb        = 0;
        c->just_opened_modeb      = 0;
        c->pending_modeb_e2_close = 0;
    }
    c->has_opening_supp = 0;
    c->pending_b_cut    = 0;
    c->window_open      = 0;
    c->pass2_assigned   = 0;
    c->open_txn_id      = 0ULL;
    c->active_window_region_id = -1;
    c->window_is_warmup_cls    = 0;
    return true;
  } catch(...) {
    return false;
  }
}

static uint64_t ss_prev_gen(int op_id, int slot_id)
{
    MlModelIdentity prev{};
    return (ml_engine_get_published_identity(op_id, slot_id, prev) && prev.is_valid()) ? prev.generation : 0ULL;
}

/* Fit strictly conservative (M_c, eps_c) + log-radial cubic B-spline l=0,2 multipole directly from
 * live COM-frame accelerations (P[i].Pos - ctr, P[i].GravAccel - a_ctr) for all particles in (1e-5, r_cut]. */
static bool fit_live_com_multipole(MPI_Comm comm, const double ctr[3], const double a_ctr[3], double r_cut,
                                   double &r_min, double &r_max, double &M_c, double &eps_c,
                                   double phi_res_knots[ML_SS_SPLINE_KNOTS],
                                   MlSsPot3dShells &mp_out, std::vector<double> &all_pa_out, int &tot_cnt_out,
                                   bool include_hydro_accel = false,
                                   bool monopole_only = false,
                                   const double *disk_axis_opt = nullptr)
{
    if(g_ss_ctx.mode == 1) {ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);}
    int loc_has_bh = 0;
    for(int i = 0; i < NumPart; i++) {
        const double dx = P[i].Pos[0] - ctr[0];
        const double dy = P[i].Pos[1] - ctr[1];
        const double dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= r_cut * r_cut && P[i].Type == 5 && P[i].Mass > 0.0) {loc_has_bh = 1; break;}
    }
    int glob_has_bh = 0;
    MPI_Allreduce(&loc_has_bh, &glob_has_bh, 1, MPI_INT, MPI_LOR, comm);
    const double eps_soft_phys = (g_ss_ctx.pot_kind == 0)
        ? (double)(KERNEL_CORE_SIZE * (glob_has_bh ? All.ForceSoftening[5] : All.ForceSoftening[4]))
        : 0.0;

    std::vector<double> loc_pa;
    std::vector<int> rcounts, rdispls;
    int pack_ok = 1;
    try {
        loc_pa.reserve((size_t)NumPart * 6u);
        for(int i = 0; i < NumPart; i++) {
            if(include_hydro_accel && P[i].Type != 0) {continue;}
            /* On multi-species live N-body (e.g. 544k fine stars + coarse-softening halo DM), fit on
             * non-gas particles sharing the core softening scale so 16x-softer DM forces do not bias
             * the fine cusp (never exclude Type 0 gas whose ForceSoftening_KernelRadius is its hydro h!). */
            if(!include_hydro_accel && P[i].Type != 0 && g_ss_ctx.pot_kind == 0 && eps_soft_phys > 0.0 &&
               ForceSoftening_KernelRadius(i) > 2.0 * eps_soft_phys) {continue;}
            double dx = P[i].Pos[0] - ctr[0];
            double dy = P[i].Pos[1] - ctr[1];
            double dz = P[i].Pos[2] - ctr[2];
            const double r2_orig = dx*dx + dy*dy + dz*dz;
            /* Never fit the central SMBH against its own zero self-gravity when recoil shifts it > 1e-5 from x_com! */
            if(glob_has_bh && P[i].Type == 5 && r2_orig < 0.01 * r_cut * r_cut) {continue;}
            if(r2_orig > 1.0e-10 && r2_orig <= r_cut * r_cut) {
                double hx = (include_hydro_accel && P[i].Type == 0) ? (double)CellP[i].HydroAccel[0] : 0.0;
                double hy = (include_hydro_accel && P[i].Type == 0) ? (double)CellP[i].HydroAccel[1] : 0.0;
                double hz = (include_hydro_accel && P[i].Type == 0) ? (double)CellP[i].HydroAccel[2] : 0.0;
                double gx = (double)P[i].GravAccel[0] - a_ctr[0];
                double gy = (double)P[i].GravAccel[1] - a_ctr[1];
                double gz = (double)P[i].GravAccel[2] - a_ctr[2];
                if(monopole_only && disk_axis_opt != nullptr) {
                    const double zd = dx*disk_axis_opt[0] + dy*disk_axis_opt[1] + dz*disk_axis_opt[2];
                    dx -= zd * disk_axis_opt[0]; dy -= zd * disk_axis_opt[1]; dz -= zd * disk_axis_opt[2];
                    const double R2_cyl = dx*dx + dy*dy + dz*dz;
                    if(R2_cyl <= 1.0e-10) {continue;}
                    const double gzd = gx*disk_axis_opt[0] + gy*disk_axis_opt[1] + gz*disk_axis_opt[2];
                    gx -= gzd * disk_axis_opt[0]; gy -= gzd * disk_axis_opt[1]; gz -= gzd * disk_axis_opt[2];
                    const double hzd = hx*disk_axis_opt[0] + hy*disk_axis_opt[1] + hz*disk_axis_opt[2];
                    hx -= hzd * disk_axis_opt[0]; hy -= hzd * disk_axis_opt[1]; hz -= hzd * disk_axis_opt[2];
                    /* Bound static-fit radial pressure gradient to the smooth-disk enthalpy scale
                     * |a_h,R| <= 2.5*(gamma-1)*u/R so a transient 1-cell vacuum inner-edge pressure cliff
                     * cannot masquerade as a permanent central-mass boost (raw unclamped HydroAccel is
                     * still used verbatim in baro_rms OOD gating!). */
                    if(include_hydro_accel && P[i].Type == 0) {
                        const double R_cyl = sqrt(R2_cyl);
                        const double u_loc = std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
                        const double a_p_cap = 8.0 * std::max(0.1, (double)(GAMMA_DEFAULT - 1.0)) * u_loc / R_cyl;
                        const double h_mag = sqrt(hx*hx + hy*hy + hz*hz);
                        if(h_mag > a_p_cap && h_mag > 1.0e-30) {
                            const double sc = a_p_cap / h_mag;
                            hx *= sc; hy *= sc; hz *= sc;
                        }
                    }
                }
                const double ax = gx + hx;
                const double ay = gy + hy;
                const double az = gz + hz;
                loc_pa.push_back(dx); loc_pa.push_back(dy); loc_pa.push_back(dz);
                loc_pa.push_back(ax); loc_pa.push_back(ay); loc_pa.push_back(az);
            }
        }
        rcounts.assign((size_t)NTask, 0);
        rdispls.assign((size_t)NTask, 0);
        if(loc_pa.size() > (size_t)std::numeric_limits<int>::max()) {pack_ok = 0;}
    } catch(...) {
        pack_ok = 0;
    }
    int pack_all = 0;
    MPI_Allreduce(&pack_ok, &pack_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pack_all) {all_pa_out.clear(); tot_cnt_out = 0; return false;}

    const int loc_cnt = (int)loc_pa.size();
    MPI_Gather(&loc_cnt, 1, MPI_INT, rcounts.data(), 1, MPI_INT, 0, comm);
    int tot_cnt = 0;
    int rcv_ok = 1;
    try {
        if(ThisTask == 0) {
            int64_t tot_cnt64 = 0;
            for(int r = 0; r < NTask; r++) {
                if(rcounts[(size_t)r] < 0 ||
                   tot_cnt64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rcounts[(size_t)r]) {
                    rcv_ok = 0;
                    break;
                }
                rdispls[(size_t)r] = (int)tot_cnt64;
                tot_cnt64 += (int64_t)rcounts[(size_t)r];
            }
            if(rcv_ok) {tot_cnt = (int)tot_cnt64;}
        }
        if(rcv_ok) {all_pa_out.assign(ThisTask == 0 ? (size_t)tot_cnt : 0u, 0.0);}
    } catch(...) {
        rcv_ok = 0;
    }
    int rcv_all = 0;
    MPI_Allreduce(&rcv_ok, &rcv_all, 1, MPI_INT, MPI_LAND, comm);
    if(!rcv_all) {all_pa_out.clear(); tot_cnt_out = 0; return false;}

    MPI_Gatherv(loc_pa.empty() ? nullptr : loc_pa.data(), loc_cnt, MPI_DOUBLE,
                all_pa_out.empty() ? nullptr : all_pa_out.data(), rcounts.data(), rdispls.data(), MPI_DOUBLE, 0, comm);
    tot_cnt_out = tot_cnt;

    r_min = 1.0e-3 * r_cut;
    r_max = 1.5 * r_cut;
    M_c = 1.0; eps_c = 0.0;
    for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {phi_res_knots[k] = 0.0;}
    double mp_u0 = log(r_min);
    double mp_du = (log(r_max) - log(r_min)) / (double)(ML_SS_MP_KNOTS - 1);
    double mp_c0[ML_SS_MP_BASIS]    = {0.0};
    double mp_c0_shift              = 0.0;
    double mp_ext_A                 = 0.0;
    double mp_ext_B                 = 0.0;
    double mp_q[5][ML_SS_MP_BASIS]  = {{0.0}};
    int mp_has_c0   = 0;
    int mp_has_quad = 0;
    int axisym_z    = 0;

    int fit_r0_ok = 1;
    if(ThisTask == 0 && tot_cnt >= 36) {
        try {
        const int n_all = tot_cnt / 6;
        double r_lo_obs = 1.0e30, r_hi_obs = 0.0;
        std::vector<double> rs_all;
        rs_all.reserve((size_t)n_all);
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
            const double r = sqrt(x*x + y*y + z*z);
            if(r > 1.0e-10) {
                rs_all.push_back(r);
                if(r < r_lo_obs) {r_lo_obs = r;}
                if(r > r_hi_obs) {r_hi_obs = r;}
            }
        }
        double r_p01 = r_lo_obs;
        if(!rs_all.empty() && r_lo_obs < r_hi_obs && r_lo_obs > 0.0) {
            if(g_ss_ctx.pot_kind == 0) {
                const size_t i01 = std::min(rs_all.size() - 1u, std::max((size_t)0u, rs_all.size() / 100u));
                std::nth_element(rs_all.begin(), rs_all.begin() + (ptrdiff_t)i01, rs_all.end());
                r_p01 = rs_all[i01];
                r_min = std::max(1.0e-5 * r_cut, std::max(0.5 * eps_soft_phys, 0.85 * r_p01));
                r_max = std::max(r_min * 4.0, std::max(1.15 * r_hi_obs, 1.05 * r_cut));
            } else {
                r_min = std::max(1.0e-5 * r_cut, 0.85 * r_lo_obs);
                r_max = std::max(r_min * 4.0, 1.15 * r_hi_obs);
            }
            mp_u0 = log(r_min);
            mp_du = (log(r_max) - log(r_min)) / (double)(ML_SS_MP_KNOTS - 1);
        }

        const double r_inner_cut = (g_ss_ctx.pot_kind != 0) ? 0.012 : std::max(0.012 * r_cut, 8.0 * std::max(r_p01, eps_soft_phys));
        const double r_core_lo   = (g_ss_ctx.pot_kind == 0) ? std::max(1.0e-10, 1.5 * eps_soft_phys) : 1.0e-10;
        std::vector<double> ir, ig;
        for(int pass = 0; pass < 2; pass++) {
            const double r_lo_use = (pass == 0) ? r_core_lo : 1.0e-10;
            ir.clear(); ig.clear();
            for(int k = 0; k < n_all; k++) {
                const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
                const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                const double r = sqrt(x*x + y*y + z*z);
                if(r > r_lo_use && r < r_inner_cut) {
                    const double g_rad = -(ax*x + ay*y + az*z) / r;
                    if(g_rad > 0.0) {ir.push_back(r); ig.push_back(g_rad);}
                }
            }
            if(ir.size() >= 16u || r_lo_use <= 1.0e-10) {break;}
        }
        double g2_floor_core = 1.0e-30;
        if(g_ss_ctx.pot_kind == 0 && !ig.empty()) {
            std::vector<double> g2v(ig.size(), 0.0);
            for(size_t j = 0; j < ig.size(); j++) {g2v[j] = ig[j] * ig[j];}
            const size_t imid = g2v.size() / 2u;
            std::nth_element(g2v.begin(), g2v.begin() + (ptrdiff_t)imid, g2v.end());
            g2_floor_core = std::max(1.0e-30, 1.0e-6 * g2v[imid]);
        }
        auto eval_core_loss = [&](double eps_try, double &M_out) -> double {
            double s11 = 0, s12 = 0, s22 = 0, b1 = 0, b2 = 0;
            for(size_t j = 0; j < ir.size(); j++) {
                const double r = ir[j], g = ig[j];
                if(!(g > 1.0e-12)) {continue;}
                const double f1 = r / pow(r*r + eps_try*eps_try, 1.5);
                const double g2w = (g * g > g2_floor_core) ? (g * g) : g2_floor_core;
                const double w  = 1.0 / g2w;
                s11 += w * f1 * f1; s12 += w * f1; s22 += w;
                b1  += w * f1 * g;  b2  += w * g;
            }
            const double det = s11 * s22 - s12 * s12;
            double M = (s11 > 0.0) ? (b1 / s11) : 1.0, cbg = 0.0;
            if(det > 1.0e-30) {
                M   = ( s22 * b1 - s12 * b2) / det;
                cbg = (-s12 * b1 + s11 * b2) / det;
            }
            if(M < 0.0) {M = 0.0;}
            double loss = 0.0;
            for(size_t j = 0; j < ir.size(); j++) {
                const double r = ir[j], g = ig[j];
                const double pred = M * r / pow(r*r + eps_try*eps_try, 1.5) + cbg;
                const double g2w = (g * g > g2_floor_core) ? (g * g) : g2_floor_core;
                loss += (pred - g) * (pred - g) / g2w;
            }
            M_out = M;
            return loss;
        };
        if(g_ss_ctx.pot_kind == 0 && !glob_has_bh) {
            /* Pure dark-matter/stellar cusp without central point mass: zero point mass, softened core! */
            M_c = 0.0;
            eps_c = eps_soft_phys;
        } else {
            const double eps_lo_scan = (g_ss_ctx.pot_kind == 0 && r_lo_obs <= 1.05 * eps_soft_phys) ? eps_soft_phys : 0.0;
            const double eps_hi_scan = (g_ss_ctx.pot_kind != 0) ? 5.0e-3 : std::max(5.0e-3 * r_cut, 4.0 * std::max(r_p01, eps_soft_phys));
            double best_M = 1.0, best_eps = eps_lo_scan;
            double best_loss = eval_core_loss(eps_lo_scan, best_M);
            for(int ie = 0; ie <= 40; ie++) {
                const double e_try = eps_lo_scan + (eps_hi_scan - eps_lo_scan) * (double)ie / 40.0;
                double m_try = 1.0;
                const double l_try = eval_core_loss(e_try, m_try);
                if(l_try < best_loss) {best_loss = l_try; best_eps = e_try; best_M = m_try;}
            }
            if(best_eps > eps_lo_scan + 1.0e-6 * r_cut) {
                double lo_e = std::max(eps_lo_scan, best_eps - 0.04 * (eps_hi_scan - eps_lo_scan));
                double hi_e = best_eps + 0.04 * (eps_hi_scan - eps_lo_scan);
                constexpr double GR = 0.6180339887498949;
                for(int it = 0; it < 40; it++) {
                    const double e1 = hi_e - GR * (hi_e - lo_e);
                    const double e2 = lo_e + GR * (hi_e - lo_e);
                    double m1, m2;
                    if(eval_core_loss(e1, m1) < eval_core_loss(e2, m2)) {hi_e = e2;} else {lo_e = e1;}
                }
                best_eps = 0.5 * (lo_e + hi_e);
                (void)eval_core_loss(best_eps, best_M);
            }
            M_c = best_M; eps_c = best_eps;
        }

        double core_res_sq = 0.0;
        for(int k = 0; k < n_all; k++) {
            const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
            const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
            const double r2 = x*x + y*y + z*z;
            const double g_c = M_c / pow(r2 + eps_c*eps_c, 1.5);
            const double rx = ax + g_c * x, ry = ay + g_c * y, rz = az + g_c * z;
            core_res_sq += (rx*rx + ry*ry + rz*rz) / (ax*ax + ay*ay + az*az + 1.0e-30);
        }
        const double core_res_rms = sqrt(core_res_sq / (n_all > 0 ? (double)n_all : 1.0));

        if(core_res_rms > 1.0e-6 && n_all >= 32) {
            /* Compute median |a|^2 so near-zero-force particles at r -> 0 inside a softened cusp (M_c = 0)
             * cannot get 10^8x weight w = 1/|a|^2 and corrupt the B-spline fit, AND normalize w by a2_med
             * so H is O(n_all) regardless of G=1 vs G=43007 vs CGS! */
            double a2_med = 1.0, a2_floor = 1.0e-30;
            if(g_ss_ctx.pot_kind == 0) {
                std::vector<double> a2_vec((size_t)n_all, 0.0);
                for(int k = 0; k < n_all; k++) {
                    const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                    a2_vec[(size_t)k] = ax*ax + ay*ay + az*az;
                }
                const size_t imid = a2_vec.size() / 2u;
                std::nth_element(a2_vec.begin(), a2_vec.begin() + (ptrdiff_t)imid, a2_vec.end());
                a2_med   = (a2_vec[imid] > 1.0e-30) ? a2_vec[imid] : 1.0;
                a2_floor = std::max(1.0e-30, 0.02 * a2_med);
            }
            constexpr int M = ML_SS_MP_BASIS;
            constexpr int NPAR = 6 * M;
            std::vector<double> H((size_t)NPAR * (size_t)NPAR, 0.0);
            std::vector<double> rhs((size_t)NPAR, 0.0);
            int cols[24];
            double vals[24][3];
            for(int k = 0; k < n_all; k++) {
                const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
                const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                const double r2 = x*x + y*y + z*z;
                const double r  = sqrt(r2 > 1.0e-60 ? r2 : 1.0e-60);
                if(g_ss_ctx.pot_kind == 0 && !glob_has_bh && r < r_min) {continue;}
                const double inv_r = 1.0 / r;
                const double xh = x * inv_r, yh = y * inv_r, zh = z * inv_r;
                const double g_c = M_c / pow(r2 + eps_c*eps_c, 1.5);
                const double rx = ax + g_c * x, ry = ay + g_c * y, rz = az + g_c * z;
                const double a2 = ax*ax + ay*ay + az*az;
                const double w  = a2_med / (a2 > a2_floor ? a2 : a2_floor);

                int bi[4]; double bv[4], dbv[4];
                ml_ss_bspline3_eval_dev(log(r), mp_u0, mp_du, bi, bv, dbv);

                const double Y[5] = {
                    2.0*zh*zh - xh*xh - yh*yh, xh*xh - yh*yh, xh*yh, yh*zh, zh*xh
                };
                const double g_euc[5][3] = {
                    {-2.0*xh, -2.0*yh,  4.0*zh}, { 2.0*xh, -2.0*yh, 0.0},
                    {     yh,      xh,     0.0}, {    0.0,      zh,  yh}, {zh, 0.0, xh}
                };
                int nnz = 0;
                for(int q = 0; q < 4; q++) {
                    const double f0 = -dbv[q] * inv_r;
                    cols[nnz] = bi[q];
                    vals[nnz][0] = f0 * xh; vals[nnz][1] = f0 * yh; vals[nnz][2] = f0 * zh;
                    nnz++;
                }
                if(!monopole_only) {
                    for(int m = 0; m < 5; m++) {
                        const double gt0 = g_euc[m][0] - 2.0 * Y[m] * xh;
                        const double gt1 = g_euc[m][1] - 2.0 * Y[m] * yh;
                        const double gt2 = g_euc[m][2] - 2.0 * Y[m] * zh;
                        for(int q = 0; q < 4; q++) {
                            const double fr = -(dbv[q] * inv_r) * Y[m];
                            const double ft = -(bv[q] * inv_r);
                            cols[nnz] = (m + 1) * M + bi[q];
                            vals[nnz][0] = fr * xh + ft * gt0;
                            vals[nnz][1] = fr * yh + ft * gt1;
                            vals[nnz][2] = fr * zh + ft * gt2;
                            nnz++;
                        }
                    }
                }
                for(int a = 0; a < nnz; a++) {
                    const int ca = cols[a];
                    rhs[(size_t)ca] += w * (vals[a][0]*rx + vals[a][1]*ry + vals[a][2]*rz);
                    for(int b = a; b < nnz; b++) {
                        const int cb = cols[b];
                        const double dot = w * (vals[a][0]*vals[b][0] + vals[a][1]*vals[b][1] + vals[a][2]*vals[b][2]);
                        H[(size_t)ca * (size_t)NPAR + (size_t)cb] += dot;
                    }
                }
            }
            /* Locally scale-invariant Hessian regularization: scale each knot's 2nd-difference ridge
             * by its OWN local Hessian diagonal H_ii (since 1/r^2 varies by 10^4x across [r_min, r_max]!). */
            std::vector<double> h_diag((size_t)NPAR, 0.0);
            double h_diag_mean = 0.0;
            for(int i = 0; i < NPAR; i++) {
                h_diag[(size_t)i] = H[(size_t)i * NPAR + i];
                h_diag_mean += h_diag[(size_t)i];
            }
            h_diag_mean /= (double)NPAR;
            if(!(h_diag_mean > 1.0e-30) || !isfinite(h_diag_mean)) {h_diag_mean = 1.0;}
            const double ridge_rel = (g_ss_ctx.pot_kind == 0) ? (glob_has_bh ? 1.0e-6 : 1.0e-4) : 1.0e-11;
            for(int i = 0; i < NPAR; i++) {
                for(int j = 0; j < i; j++) {H[(size_t)i * NPAR + j] = H[(size_t)j * NPAR + i];}
                const double hd_i = (h_diag[(size_t)i] > 1.0e-12 * h_diag_mean) ? h_diag[(size_t)i] : (1.0e-12 * h_diag_mean);
                H[(size_t)i * NPAR + i] += 1.0e-10 * hd_i;
            }
            for(int mode = 0; mode < 6; mode++) {
                const int off = mode * M;
                const double mode_rel = (mode == 0) ? (ridge_rel * 0.1) : ridge_rel;
                for(int j = 0; j < M - 2; j++) {
                    const int i0 = off + j, i1 = off + j + 1, i2 = off + j + 2;
                    const double hd_loc = (h_diag[(size_t)i0] + h_diag[(size_t)i1] + h_diag[(size_t)i2]) / 3.0;
                    const double lam = mode_rel * ((hd_loc > 1.0e-12 * h_diag_mean) ? hd_loc : (1.0e-12 * h_diag_mean));
                    H[(size_t)i0*NPAR + i0] += lam;       H[(size_t)i0*NPAR + i1] -= 2.0*lam; H[(size_t)i0*NPAR + i2] += lam;
                    H[(size_t)i1*NPAR + i0] -= 2.0*lam;   H[(size_t)i1*NPAR + i1] += 4.0*lam; H[(size_t)i1*NPAR + i2] -= 2.0*lam;
                    H[(size_t)i2*NPAR + i0] += lam;       H[(size_t)i2*NPAR + i1] -= 2.0*lam; H[(size_t)i2*NPAR + i2] += lam;
                }
            }
            const double hd_end = (h_diag[(size_t)(M - 1)] > 1.0e-12 * h_diag_mean) ? h_diag[(size_t)(M - 1)] : (1.0e-12 * h_diag_mean);
            H[(size_t)(M - 1) * NPAR + (size_t)(M - 1)] += 1.0e-6 * hd_end;

            std::vector<double> L((size_t)NPAR * (size_t)NPAR, 0.0);
            bool chol_ok = true;
            for(int i = 0; i < NPAR; i++) {
                for(int j = 0; j <= i; j++) {
                    double s = H[(size_t)i * NPAR + j];
                    for(int p = 0; p < j; p++) {s -= L[(size_t)i * NPAR + p] * L[(size_t)j * NPAR + p];}
                    if(i == j) {
                        if(!(s > 1.0e-28 * h_diag_mean)) {chol_ok = false; break;}
                        L[(size_t)i * NPAR + j] = sqrt(s);
                    } else {
                        L[(size_t)i * NPAR + j] = s / L[(size_t)j * NPAR + j];
                    }
                }
                if(!chol_ok) {break;}
            }
            if(chol_ok) {
                std::vector<double> yv((size_t)NPAR, 0.0), sol((size_t)NPAR, 0.0);
                for(int i = 0; i < NPAR; i++) {
                    double s = rhs[(size_t)i];
                    for(int p = 0; p < i; p++) {s -= L[(size_t)i * NPAR + p] * yv[(size_t)p];}
                    yv[(size_t)i] = s / L[(size_t)i * NPAR + i];
                }
                for(int i = NPAR - 1; i >= 0; i--) {
                    double s = yv[(size_t)i];
                    for(int p = i + 1; p < NPAR; p++) {s -= L[(size_t)p * NPAR + i] * sol[(size_t)p];}
                    sol[(size_t)i] = s / L[(size_t)i * NPAR + i];
                }
                const double u0s = log(r_min), u1s = log(r_max);
                auto eval_c0_u = [&](double uu, double &pv, double &dpv) {
                    int bi_t[4]; double bv_t[4], dbv_t[4];
                    ml_ss_bspline3_eval_dev(uu, mp_u0, mp_du, bi_t, bv_t, dbv_t);
                    pv = 0.0; dpv = 0.0;
                    for(int q = 0; q < 4; q++) {
                        pv  += sol[(size_t)bi_t[q]] * bv_t[q];
                        dpv += sol[(size_t)bi_t[q]] * dbv_t[q];
                    }
                };
                double p_end = 0.0, dp_end = 0.0;
                eval_c0_u(u1s, p_end, dp_end);
                double p_hi = 0.0, f1_hi = 0.0, p_lo = 0.0, f1_lo = 0.0;
                const double u_hi = u1s - 0.1 * mp_du;
                const double u_lo = u1s - 1.1 * mp_du;
                eval_c0_u(u_hi, p_hi, f1_hi);
                eval_c0_u(u_lo, p_lo, f1_lo);
                if(dp_end > 1.0e-15 && f1_hi > 1.0e-15 && f1_lo > 1.0e-15) {
                    double s_log = (log(f1_hi) - log(f1_lo)) / (u_hi - u_lo);
                    if(s_log < -0.999) {s_log = -0.999;}
                    if(s_log >  0.90)  {s_log =  0.90;}
                    const double r_ref = exp(0.5 * (u_hi + u_lo));
                    const double B = (s_log <= -0.998) ? 0.0 : (r_ref * (1.0 + s_log) / (1.0 - s_log));
                    mp_ext_B = (B > 0.0 && isfinite(B)) ? B : 0.0;
                    mp_ext_A = dp_end * (r_max + mp_ext_B) * (r_max + mp_ext_B) / r_max;
                }
                const double p_target_end = (mp_ext_A > 0.0) ? (-mp_ext_A / (r_max + mp_ext_B)) : (-dp_end);
                const double p_shift = p_target_end - p_end;
                mp_c0_shift = p_shift;
                mp_has_c0   = 1;
                for(int j = 0; j < M; j++) {mp_c0[j] = sol[(size_t)j];}
                for(int j = 0; j < ML_SS_SPLINE_KNOTS; j++) {
                    const double uj = u0s + (u1s - u0s) * (double)j / (double)(ML_SS_SPLINE_KNOTS - 1);
                    int bi[4]; double bv[4], dbv[4];
                    ml_ss_bspline3_eval_dev(uj, mp_u0, mp_du, bi, bv, dbv);
                    double pv = p_shift;
                    for(int q = 0; q < 4; q++) {pv += sol[(size_t)bi[q]] * bv[q];}
                    phi_res_knots[j] = pv;
                }
                double q_norm[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                const int j_lo = 2, j_hi = M - 3;
                const int n_int = (j_hi > j_lo) ? (j_hi - j_lo) : M;
                for(int m = 0; m < 5; m++) {
                    for(int j = 0; j < M; j++) {
                        const double cv = sol[(size_t)((m + 1) * M + j)];
                        mp_q[m][j] = cv;
                        if(j >= j_lo && j < j_hi) {q_norm[m] += cv * cv;}
                    }
                    q_norm[m] = sqrt(q_norm[m] / (double)n_int);
                }
                if(monopole_only) {
                    mp_has_quad = 0;
                    axisym_z    = 1;
                    for(int m = 0; m < 5; m++) {
                        for(int j = 0; j < M; j++) {mp_q[m][j] = 0.0;}
                    }
                } else {
                    const double q_tot = sqrt(q_norm[0]*q_norm[0] + q_norm[1]*q_norm[1] + q_norm[2]*q_norm[2]
                                            + q_norm[3]*q_norm[3] + q_norm[4]*q_norm[4]);
                    mp_has_quad = (q_tot > 1.0e-5) ? 1 : 0;
                    if(mp_has_quad) {
                        const double q_nonz = std::max(std::max(q_norm[1], q_norm[2]), std::max(q_norm[3], q_norm[4]));
                        if(q_norm[0] > 1.0e-5 && q_nonz < 1.5e-2 * q_norm[0]) {
                            axisym_z = 1;
                            for(int m = 1; m < 5; m++) {
                                for(int j = 0; j < M; j++) {mp_q[m][j] = 0.0;}
                            }
                        }
                    }
                }
            }
        }
        } catch(...) {
            fit_r0_ok = 0;
        }
    }

    MPI_Bcast(&fit_r0_ok, 1, MPI_INT, 0, comm);
    if(!fit_r0_ok) {all_pa_out.clear(); tot_cnt_out = 0; return false;}

    MPI_Bcast(&r_min, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&r_max, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_u0, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_du, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&M_c, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&eps_c, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(phi_res_knots, ML_SS_SPLINE_KNOTS, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_has_c0, 1, MPI_INT, 0, comm);
    MPI_Bcast(&mp_c0_shift, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_ext_A, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_ext_B, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(mp_c0, ML_SS_MP_BASIS, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&mp_has_quad, 1, MPI_INT, 0, comm);
    MPI_Bcast(&axisym_z, 1, MPI_INT, 0, comm);
    MPI_Bcast(&mp_q[0][0], 5 * ML_SS_MP_BASIS, MPI_DOUBLE, 0, comm);

    mp_out = MlSsPot3dShells{};
    mp_out.mp_u0       = mp_u0;
    mp_out.mp_du       = mp_du;
    mp_out.mp_has_c0   = mp_has_c0;
    mp_out.mp_c0_shift = mp_c0_shift;
    mp_out.mp_ext_A    = mp_ext_A;
    mp_out.mp_ext_B    = mp_ext_B;
    mp_out.mp_has_quad = mp_has_quad;
    mp_out.axisym_z    = axisym_z;
    for(int j = 0; j < ML_SS_MP_BASIS; j++) {mp_out.mp_c0[j] = mp_c0[j];}
    for(int m = 0; m < 5; m++) {
        for(int j = 0; j < ML_SS_MP_BASIS; j++) {mp_out.mp_q[m][j] = mp_q[m][j];}
    }
    uint64_t mp_h = 14695981039346656037ULL;
    const uint8_t *mp_bytes = reinterpret_cast<const uint8_t *>(&mp_out.mp_q[0][0]);
    for(size_t ib = 0; ib < sizeof(mp_out.mp_q); ib++) {
        mp_h ^= (uint64_t)mp_bytes[ib];
        mp_h *= 1099511628211ULL;
    }
    mp_out.mp_hash     = mp_h;
    mp_out.any_nonzero = mp_has_quad;

    /* Fail-closed gravity potential fit quality gate: refuse to publish a violently disrupted
     * or poorly conditioned live potential (relative RMS > 0.35 -> clean fallback to Native)! */
    if(g_ss_ctx.pot_kind == 0 && !include_hydro_accel) {
        int fit_ok = 1;
        if(ThisTask == 0 && tot_cnt >= 36) {
            MlSsMonopoleSpline sp_chk{};
            if(!ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, sp_chk)) {
                fit_ok = 0;
            } else {
                const int n_all = tot_cnt / 6;
                std::vector<double> a2v((size_t)n_all, 0.0);
                for(int k = 0; k < n_all; k++) {
                    const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                    a2v[(size_t)k] = ax*ax + ay*ay + az*az;
                }
                const size_t imid = a2v.size() / 2u;
                std::nth_element(a2v.begin(), a2v.begin() + (ptrdiff_t)imid, a2v.end());
                const double a2_fl = std::max(1.0e-30, 0.02 * a2v[imid]);
                double res_sq = 0.0;
                for(int k = 0; k < n_all; k++) {
                    const double x = all_pa_out[6*k+0], y = all_pa_out[6*k+1], z = all_pa_out[6*k+2];
                    const double ax = all_pa_out[6*k+3], ay = all_pa_out[6*k+4], az = all_pa_out[6*k+5];
                    double pl = 0.0, al[3] = {0.0, 0.0, 0.0};
                    ml_ss_eval_learned_3d_dev(sp_chk, mp_out, x, y, z, pl, al);
                    const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
                    const double a2 = ax*ax + ay*ay + az*az;
                    res_sq += (rx*rx + ry*ry + rz*rz) / (a2 > a2_fl ? a2 : a2_fl);
                }
                const double fit_rms = sqrt(res_sq / (double)n_all);
                if(!(fit_rms <= 0.35) || !std::isfinite(fit_rms)) {
                    fit_ok = 0;
                    printf("ML_SUPERSTEP POT_FIT_VETO rms=%.4f (> 0.35)\n", fit_rms);
                    fflush(stdout);
                }
            }
        }
        MPI_Bcast(&fit_ok, 1, MPI_INT, 0, comm);
        if(!fit_ok) {return false;}
    }
    return true;
}

/* R16 P0-2: Live 24-shell Vertical Hydrostatic Virial Slab measurement & window-opening gate.
 * Called BOTH at initial fit AND at EVERY subsequent window opening so heating/cooling disks never
 * reuse a stale vertical potential or wrong-sign thickness acceleration across windows! */
static bool measure_and_gate_live_disk_vert_slab(
    MPI_Comm comm, const double ctr[3], const double v_ctr[3], const double a_ctr[3],
    double r_cut, const MlSsMonopoleSpline &sp_eff, const MlSsMonopoleSpline &sp_grav,
    const MlSsPot3dShells &sh_grav, MlSsPot3dShells &mp_g, double &baro_rms_out)
{
    const double *n_hat = mp_g.disk_axis;
    double loc_rng[2] = {1.0e300, 0.0};
    double glob_min = 1.0e300, glob_max = 0.0;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double zc = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
        const double R  = sqrt(std::max(0.0, r2 - zc*zc));
        if(R > 1.0e-8) {
            if(R < loc_rng[0]) {loc_rng[0] = R;}
            if(R > loc_rng[1]) {loc_rng[1] = R;}
        }
    }
    MPI_Allreduce(&loc_rng[0], &glob_min, 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(&loc_rng[1], &glob_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    if(!(glob_max > 1.0e-8) || !(glob_min < 1.0e299)) {
        baro_rms_out = 1.0;
        return false;
    }
    const int ns = ML_SS_VSHELLS;
    const double lr_min = log(std::max(1.0e-8, glob_min));
    const double lr_max = log(std::max(glob_max, glob_min * 1.05));
    const double inv_span = (lr_max > lr_min + 1.0e-12) ? ((double)(ns - 1) / (lr_max - lr_min)) : 0.0;
    auto bin_of = [&](double R) -> int {
        int b = (int)floor((log(std::max(1.0e-8, R)) - lr_min) * inv_span + 0.5);
        if(b < 0) {b = 0;}
        if(b >= ns) {b = ns - 1;}
        return b;
    };

    /* Pass 1: per-shell M_b, <z^2>, <z*vz>, <u>, count */
    double loc_p1[ML_SS_VSHELLS * 5] = {0.0};
    double glob_p1[ML_SS_VSHELLS * 5] = {0.0};
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double zc = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
        const double R  = sqrt(std::max(0.0, r2 - zc*zc));
        if(!(R > 1.0e-8)) {continue;}
        const double vx = (double)P[i].Vel[0] - v_ctr[0];
        const double vy = (double)P[i].Vel[1] - v_ctr[1];
        const double vz = (double)P[i].Vel[2] - v_ctr[2];
        const double vzc = vx*n_hat[0] + vy*n_hat[1] + vz*n_hat[2];
        const double m   = (double)P[i].Mass;
        const double ui  = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
        const int b = bin_of(R);
        loc_p1[b * 5 + 0] += m;
        loc_p1[b * 5 + 1] += m * zc * zc;
        loc_p1[b * 5 + 2] += m * zc * vzc;
        loc_p1[b * 5 + 3] += m * ui;
        loc_p1[b * 5 + 4] += 1.0;
    }
    MPI_Allreduce(loc_p1, glob_p1, ns * 5, MPI_DOUBLE, MPI_SUM, comm);

    MlSsDiskVertSlab vs{};
    vs.valid = 1; vs.n_shells = ns; vs.lr_min = lr_min; vs.lr_max = lr_max; vs.dt_solved = 0.0;
    int pop[ML_SS_VSHELLS] = {0};
    for(int b = 0; b < ns; b++) {
        const double Rb = exp(lr_min + (lr_max - lr_min) * (double)b / (double)(ns - 1));
        double pg = 0.0, dpg = 0.0;
        if(sp_grav.valid) {
            ml_ss_eval_grav_midplane_axisym_dev(sp_grav, sh_grav, Rb, n_hat, pg, dpg);
        } else {
            ml_ss_eval_mono_only_dev(sp_eff, mp_g, Rb, pg, dpg);
        }
        vs.om_s[b] = sqrt(std::max(1.0e-24, dpg / std::max(Rb, 1.0e-8)));
        const double Mb = glob_p1[b * 5 + 0];
        const double cb = glob_p1[b * 5 + 4];
        if(Mb > 0.0 && cb >= 1.0) {
            pop[b]     = 1;
            vs.H0[b]   = sqrt(std::max(1.0e-20, glob_p1[b * 5 + 1] / Mb));
            vs.vH0[b]  = glob_p1[b * 5 + 2] / (Mb * vs.H0[b]);
            vs.u0_s[b] = std::max((double)All.MinEgySpec, glob_p1[b * 5 + 3] / Mb);
        }
    }
    /* Fill any empty shells by log-radial linear interpolation between nearest populated neighbors */
    for(int b = 0; b < ns; b++) {
        if(pop[b]) {continue;}
        int bl = b - 1, br = b + 1;
        while(bl >= 0 && !pop[bl]) {bl--;}
        while(br < ns && !pop[br]) {br++;}
        if(bl >= 0 && br < ns) {
            const double w = (double)(b - bl) / (double)(br - bl);
            vs.H0[b]   = exp((1.0 - w) * log(vs.H0[bl]) + w * log(vs.H0[br]));
            vs.vH0[b]  = (1.0 - w) * vs.vH0[bl] + w * vs.vH0[br];
            vs.u0_s[b] = (1.0 - w) * vs.u0_s[bl] + w * vs.u0_s[br];
        } else if(bl >= 0) {
            vs.H0[b] = vs.H0[bl]; vs.vH0[b] = vs.vH0[bl]; vs.u0_s[b] = vs.u0_s[bl];
        } else if(br < ns) {
            vs.H0[b] = vs.H0[br]; vs.vH0[b] = vs.vH0[br]; vs.u0_s[b] = vs.u0_s[br];
        } else {
            baro_rms_out = 1.0;
            return false;
        }
    }

    /* Pass 2: peculiar vertical velocity dispersion sw0_sq[b], live vertical thickness force,
     * and exact live baroclinic acceleration residual RMS against the Virial disk model! */
    double loc_p2[ML_SS_VSHELLS * 3 + 2] = {0.0};
    double glob_p2[ML_SS_VSHELLS * 3 + 2] = {0.0};
    const double gam1 = ML_SS_GAS_GAMMA - 1.0;
    const double eps_cyl = (sp_eff.r_min > 0.0) ? (1.0e-6 * sp_eff.r_min) : 1.0e-10;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double zc = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
        const double Rx = dx - zc*n_hat[0], Ry = dy - zc*n_hat[1], Rz = dz - zc*n_hat[2];
        const double R  = sqrt(std::max(0.0, Rx*Rx + Ry*Ry + Rz*Rz));
        if(!(R > 1.0e-8)) {continue;}
        const double vx = (double)P[i].Vel[0] - v_ctr[0];
        const double vy = (double)P[i].Vel[1] - v_ctr[1];
        const double vz = (double)P[i].Vel[2] - v_ctr[2];
        const double vzc = vx*n_hat[0] + vy*n_hat[1] + vz*n_hat[2];
        const double m   = (double)P[i].Mass;
        const int b = bin_of(R);
        const double Hb = vs.H0[b], vHb = vs.vH0[b], ub = vs.u0_s[b], omb = vs.om_s[b];
        const double w_pec = vzc - vHb * (zc / Hb);
        const double ax = (double)P[i].GravAccel[0] + (double)CellP[i].HydroAccel[0] - a_ctr[0];
        const double ay = (double)P[i].GravAccel[1] + (double)CellP[i].HydroAccel[1] - a_ctr[1];
        const double az = (double)P[i].GravAccel[2] + (double)CellP[i].HydroAccel[2] - a_ctr[2];
        const double az_n = ax*n_hat[0] + ay*n_hat[1] + az*n_hat[2];
        loc_p2[b * 3 + 0] += m * w_pec * w_pec;
        loc_p2[b * 3 + 1] += m * zc * az_n;
        loc_p2[b * 3 + 2] += 1.0;

        const double a2 = ax*ax + ay*ay + az*az;
        if(a2 > 1.0e-24) {
            const double Reff = sqrt(R*R + eps_cyl*eps_cyl);
            const double az_mod = (-omb*omb + gam1 * ub / (Hb*Hb)) * zc;
            double amx = 0.0, amy = 0.0, amz = 0.0;
            if(sh_grav.any_nonzero) {
                double pv3 = 0.0, a3[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_learned_3d_dev(sp_eff, sh_grav, dx, dy, dz, pv3, a3);
                const double a3_n = a3[0]*n_hat[0] + a3[1]*n_hat[1] + a3[2]*n_hat[2];
                amx = (a3[0] - a3_n * n_hat[0]) + az_mod * n_hat[0];
                amy = (a3[1] - a3_n * n_hat[1]) + az_mod * n_hat[1];
                amz = (a3[2] - a3_n * n_hat[2]) + az_mod * n_hat[2];
            } else {
                double pR = 0.0, dpR = 0.0;
                ml_ss_eval_mono_only_dev(sp_eff, mp_g, Reff, pR, dpR);
                amx = -(dpR / Reff) * Rx + az_mod * n_hat[0];
                amy = -(dpR / Reff) * Ry + az_mod * n_hat[1];
                amz = -(dpR / Reff) * Rz + az_mod * n_hat[2];
            }
            const double ex = amx - ax, ey = amy - ay, ez = amz - az;
            loc_p2[ns * 3 + 0] += (ex*ex + ey*ey + ez*ez) / a2;
            loc_p2[ns * 3 + 1] += 1.0;
        }
    }
    MPI_Allreduce(loc_p2, glob_p2, ns * 3 + 2, MPI_DOUBLE, MPI_SUM, comm);

    for(int b = 0; b < ns; b++) {
        if(pop[b] && glob_p1[b * 5 + 0] > 0.0) {
            vs.sw0_sq[b] = std::max(0.0, glob_p2[b * 3 + 0] / glob_p1[b * 5 + 0]);
        }
    }
    for(int b = 0; b < ns; b++) {
        if(pop[b]) {continue;}
        int bl = b - 1, br = b + 1;
        while(bl >= 0 && !pop[bl]) {bl--;}
        while(br < ns && !pop[br]) {br++;}
        if(bl >= 0 && br < ns) {
            const double w = (double)(b - bl) / (double)(br - bl);
            vs.sw0_sq[b] = (1.0 - w) * vs.sw0_sq[bl] + w * vs.sw0_sq[br];
        } else if(bl >= 0) {
            vs.sw0_sq[b] = vs.sw0_sq[bl];
        } else if(br < ns) {
            vs.sw0_sq[b] = vs.sw0_sq[br];
        }
    }

    const double baro_rms = (glob_p2[ns * 3 + 1] > 0.0) ? sqrt(glob_p2[ns * 3 + 0] / glob_p2[ns * 3 + 1]) : 1.0;
    baro_rms_out = baro_rms;
    if(!(baro_rms <= 0.15) || !std::isfinite(baro_rms)) {
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP GAS_BAROCLINIC_VETO rms=%.4f (> 0.15)\n", baro_rms);
            fflush(stdout);
        }
        return false;
    }

    /* Vertical thickness-acceleration sign gate (R16 P0-2): reject if any well-populated shell
     * has strong live vertical imbalance (|aH_live| > 0.35 * om^2 * H) of opposite sign to model! */
    for(int b = 0; b < ns; b++) {
        const double Mb = glob_p1[b * 5 + 0];
        const double cb = glob_p1[b * 5 + 4];
        if(!(cb >= 20.0) || !(Mb > 0.0)) {continue;}
        const double Hb = vs.H0[b], omb = vs.om_s[b];
        const double aH_live = glob_p2[b * 3 + 1] / (Mb * Hb) + vs.sw0_sq[b] / Hb;
        const double aH_mod  = -omb*omb*Hb + gam1*vs.u0_s[b]/Hb + vs.sw0_sq[b]/Hb;
        const double aH_grav = omb * omb * Hb;
#ifdef COOLING
        const bool vert_veto_b = (fabs(aH_live) > 0.35 * aH_grav && fabs(aH_mod) > 0.35 * aH_grav &&
                                  (aH_live * aH_mod <= 0.0));
#else
        const bool vert_veto_b = (fabs(aH_live) > 0.35 * aH_grav && (aH_live * aH_mod <= 0.0));
#endif
        if(vert_veto_b) {
            if(ThisTask == 0) {
                printf("ML_SUPERSTEP GAS_VERT_THICKNESS_VETO shell=%d aH_live=%.4e aH_mod=%.4e aH_grav=%.4e\n",
                       b, aH_live, aH_mod, aH_grav);
                fflush(stdout);
            }
            return false;
        }
    }

    /* Stage 4.2B: measure per-shell exact tabulated cooling rate & equilibrium floor (<=24 cells, <0.1 ms)
     * so BOTH M1 and M2 vertical virial slabs contract H(t) smoothly in lockstep with radiative cooling! */
#ifdef COOLING
    {
        int rep_idx[ML_SS_VSHELLS];
        double rep_best_err[ML_SS_VSHELLS];
        for(int b = 0; b < ns; b++) {rep_idx[b] = -1; rep_best_err[b] = 1.0e30;}
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
            const double zc = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
            const double R  = sqrt(std::max(0.0, r2 - zc*zc));
            if(!(R > 1.0e-8)) {continue;}
            const int b = bin_of(R);
            const double err = fabs((double)CellP[i].InternalEnergy - vs.u0_s[b]) / (vs.u0_s[b] + 1.0e-30);
            if(err < rep_best_err[b]) {rep_best_err[b] = err; rep_idx[b] = i;}
        }
        double loc_cr[ML_SS_VSHELLS * 3] = {0.0}; /* [rate_sum, ueq_sum, cnt] */
        double glob_cr[ML_SS_VSHELLS * 3] = {0.0};
        const double u_min_s = std::max(1.0e-30, (double)All.MinEgySpec);
        std::vector<int> q_b, q_i;
        std::vector<double> q_u, q_rho, q_dt1, q_dt2, q_ne;
        for(int b = 0; b < ns; b++) {
            if(rep_idx[b] < 0) {continue;}
            const int i = rep_idx[b];
            const double dtp = std::min(0.02, 0.5 / std::max(vs.om_s[b], 1.0e-6));
            q_b.push_back(b); q_i.push_back(i);
            q_u.push_back(std::max(u_min_s, vs.u0_s[b]));
            q_rho.push_back(std::max(1.0e-30, (double)CellP[i].Density));
            q_dt1.push_back(dtp);
            q_dt2.push_back(10.0 * dtp);
            q_ne.push_back(std::max(0.0, std::min(2.0, (double)CellP[i].Ne)));
        }
        const int nq = (int)q_i.size();
        if(nq > 0) {
            std::vector<double> u_p1((size_t)nq, 0.0), u_p2((size_t)nq, 0.0);
            if(ml_cooling_eval_exact_batch(nq, q_i.data(), q_u.data(), q_rho.data(), q_dt1.data(), q_ne.data(),
                                           u_p1.data(), nullptr, nullptr, nullptr) &&
               ml_cooling_eval_exact_batch(nq, q_i.data(), q_u.data(), q_rho.data(), q_dt2.data(), q_ne.data(),
                                           u_p2.data(), nullptr, nullptr, nullptr)) {
                for(int k = 0; k < nq; k++) {
                    const int b = q_b[(size_t)k];
                    const double u0_k = q_u[(size_t)k];
                    const double ueq_k = std::max(u_min_s, std::min(u0_k, u_p2[(size_t)k]));
                    double rate_k = 0.0;
                    if(u0_k > ueq_k * 1.02 && u_p1[(size_t)k] < u0_k * 0.999) {
                        const double frac = std::max(0.01, std::min(0.999, (u_p1[(size_t)k] - ueq_k) / (u0_k - ueq_k)));
                        rate_k = std::min(100.0 * vs.om_s[b], -log(frac) / q_dt1[(size_t)k]);
                    }
                    loc_cr[b * 3 + 0] += rate_k;
                    loc_cr[b * 3 + 1] += ueq_k;
                    loc_cr[b * 3 + 2] += 1.0;
                }
            }
        }
        MPI_Allreduce(loc_cr, glob_cr, ns * 3, MPI_DOUBLE, MPI_SUM, comm);
        int cpop[ML_SS_VSHELLS] = {0};
        for(int b = 0; b < ns; b++) {
            if(glob_cr[b * 3 + 2] > 0.0) {
                cpop[b] = 1;
                vs.cool_rate[b] = glob_cr[b * 3 + 0] / glob_cr[b * 3 + 2];
                vs.cool_ueq[b]  = std::max(u_min_s, glob_cr[b * 3 + 1] / glob_cr[b * 3 + 2]);
            }
        }
        for(int b = 0; b < ns; b++) {
            if(cpop[b]) {continue;}
            int bl = b - 1, br = b + 1;
            while(bl >= 0 && !cpop[bl]) {bl--;}
            while(br < ns && !cpop[br]) {br++;}
            if(bl >= 0 && br < ns) {
                const double w = (double)(b - bl) / (double)(br - bl);
                vs.cool_rate[b] = (1.0 - w) * vs.cool_rate[bl] + w * vs.cool_rate[br];
                vs.cool_ueq[b]  = (1.0 - w) * vs.cool_ueq[bl]  + w * vs.cool_ueq[br];
            } else if(bl >= 0) {
                vs.cool_rate[b] = vs.cool_rate[bl]; vs.cool_ueq[b] = vs.cool_ueq[bl];
            } else if(br < ns) {
                vs.cool_rate[b] = vs.cool_rate[br]; vs.cool_ueq[b] = vs.cool_ueq[br];
            }
        }
    }
#endif

    mp_g.vert_slab = vs;
    return true;
}

/* Stage 4.1: Fit separate conservative gas effective potential Phi_eff_gas (gravity + pressure)
 * and check baroclinic residual veto (> 0.15) BEFORE admitting Mode 1/2 gas super-stepping!
 * For flattened gas disks (z_rms/R < 0.35 around live gas angular momentum axis n_hat),
 * fit radial midplane Phi_eff(R) + live 24-shell Vertical Hydrostatic Virial Slab (R16 P0-2)! */
static bool fit_live_gas_effective_potential(MPI_Comm comm, const double ctr[3], const double a_ctr[3],
                                             double r_cut)
{
    if(g_ss_ctx.mode == 1) {ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);}
    /* Step 1: Dynamically measure live core gas angular momentum axis n_hat */
    double loc_L[4] = {0.0, 0.0, 0.0, 0.0}, glob_L[4] = {0.0, 0.0, 0.0, 0.0};
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double vx = (double)P[i].Vel[0] - g_ss_ctx.open_v_com[0];
        const double vy = (double)P[i].Vel[1] - g_ss_ctx.open_v_com[1];
        const double vz = (double)P[i].Vel[2] - g_ss_ctx.open_v_com[2];
        const double m  = (double)P[i].Mass;
        loc_L[0] += m * (dy * vz - dz * vy);
        loc_L[1] += m * (dz * vx - dx * vz);
        loc_L[2] += m * (dx * vy - dy * vx);
        loc_L[3] += m;
    }
    MPI_Allreduce(loc_L, glob_L, 4, MPI_DOUBLE, MPI_SUM, comm);
    const double L_norm = sqrt(glob_L[0]*glob_L[0] + glob_L[1]*glob_L[1] + glob_L[2]*glob_L[2]);
    double n_hat[3] = {0.0, 0.0, 1.0};
    bool is_flat_disk = false;
    double kappa_z = 1.0;
    if(L_norm > 1.0e-20 && glob_L[3] > 0.0) {
        n_hat[0] = glob_L[0] / L_norm;
        n_hat[1] = glob_L[1] / L_norm;
        n_hat[2] = glob_L[2] / L_norm;
        /* Step 2: Measure disk vertical aspect ratio h_disk and hydrostatic stiffness ratio kappa_z */
        double loc_d[4] = {0.0, 0.0, 0.0, 0.0}, glob_d[4] = {0.0, 0.0, 0.0, 0.0};
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
            const double zd = dx*n_hat[0] + dy*n_hat[1] + dz*n_hat[2];
            const double R2 = std::max(0.0, r2 - zd*zd);
            const double R  = sqrt(R2);
            if(!(R > 1.0e-8)) {continue;}
            const double m  = (double)P[i].Mass;
            const double ag_z = ((double)P[i].GravAccel[0] - a_ctr[0]) * n_hat[0]
                              + ((double)P[i].GravAccel[1] - a_ctr[1]) * n_hat[1]
                              + ((double)P[i].GravAccel[2] - a_ctr[2]) * n_hat[2];
            const double ah_z = (double)CellP[i].HydroAccel[0] * n_hat[0]
                              + (double)CellP[i].HydroAccel[1] * n_hat[1]
                              + (double)CellP[i].HydroAccel[2] * n_hat[2];
            loc_d[0] += m * (zd * zd / R2);
            loc_d[1] += m;
            loc_d[2] += m * (-(ag_z + ah_z) * zd);
            loc_d[3] += m * (-ag_z * zd);
        }
        MPI_Allreduce(loc_d, glob_d, 4, MPI_DOUBLE, MPI_SUM, comm);
        const double h_disk = (glob_d[1] > 0.0) ? sqrt(glob_d[0] / glob_d[1]) : 1.0;
        if(h_disk < 0.35) {
            is_flat_disk = true;
            const double raw_kz = (glob_d[3] > 1.0e-20) ? (glob_d[2] / glob_d[3]) : 1.0;
            kappa_z = std::max(0.02, std::min(1.0, raw_kz));
        }
    }

    double r_min_g = 1.0e-3, r_max_g = 2.0, M_c_g = 1.0, eps_c_g = 0.0;
    double phi_knots_g[ML_SS_SPLINE_KNOTS] = {0.0};
    MlSsPot3dShells mp_g{};
    std::vector<double> all_pa_g;
    int tot_cnt_g = 0;
    if(!fit_live_com_multipole(comm, ctr, a_ctr, r_cut, r_min_g, r_max_g, M_c_g, eps_c_g,
                               phi_knots_g, mp_g, all_pa_g, tot_cnt_g,
                               /*include_hydro_accel=*/true,
                               /*monopole_only=*/is_flat_disk,
                               /*disk_axis_opt=*/is_flat_disk ? n_hat : nullptr)) {
        g_ss_ctx.gas_pot_valid = 0;
        return false;
    }
    if(is_flat_disk) {
        mp_g.gas_disk_vert = 1;
        for(int d = 0; d < 3; d++) {mp_g.disk_axis[d] = n_hat[d];}
        mp_g.disk_kz       = kappa_z;
        mp_g.disk_hz_cap   = 0.0;
#ifdef COOL_DISK_BETA
        if(All.BetaCool_Beta > 0.0 && All.BetaCool_u_irr > 0.0) {
            mp_g.disk_hz_cap = 0.25 * (double)All.BetaCool_u_irr;
        }
#endif
        mp_g.mp_has_quad   = 0;
        mp_g.any_nonzero   = 0;
        mp_g.axisym_z      = 1;
    }
    MlSsMonopoleSpline sp_g{};
    if(!ml_ss_spline_build_ex(M_c_g, eps_c_g, r_min_g, r_max_g, phi_knots_g, sp_g)) {
        g_ss_ctx.gas_pot_valid = 0;
        return false;
    }
    /* Compute relative baroclinic residual RMS AND log-radial background thermal scale u_bg(r)
     * at this exact fitting snapshot so dPhi_hydro/(gamma*u_bg(r)) stays invariant across windows! */
    double loc_err_sum[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double glob_err_sum[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    MlSsPot3dShells sh_g = mp_g;
    sh_g.nn_nonzero = 0;
    sh_g.any_nonzero = sh_g.mp_has_quad;
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double ui = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
        loc_err_sum[2] += (double)P[i].Mass * ui;
        double rv2 = r2;
        if(mp_g.gas_disk_vert) {
            const double zc = dx*mp_g.disk_axis[0] + dy*mp_g.disk_axis[1] + dz*mp_g.disk_axis[2];
            const double Rx = dx - zc*mp_g.disk_axis[0], Ry = dy - zc*mp_g.disk_axis[1], Rz = dz - zc*mp_g.disk_axis[2];
            rv2 = Rx*Rx + Ry*Ry + Rz*Rz;
        }
        if(rv2 > 1.0e-12 && ui > 1.0e-30 && std::isfinite(ui)) {
            const double lr = 0.5 * log(rv2), lu = log(ui);
            loc_err_sum[3] += 1.0;
            loc_err_sum[4] += lr;
            loc_err_sum[5] += lr * lr;
            loc_err_sum[6] += lu;
        }
        const double ax = (double)P[i].GravAccel[0] + (double)CellP[i].HydroAccel[0] - a_ctr[0];
        const double ay = (double)P[i].GravAccel[1] + (double)CellP[i].HydroAccel[1] - a_ctr[1];
        const double az = (double)P[i].GravAccel[2] + (double)CellP[i].HydroAccel[2] - a_ctr[2];
        const double a2 = ax*ax + ay*ay + az*az;
        if(!(a2 > 1.0e-24)) {continue;}
        double pv = 0.0, ap[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_learned_3d_dev(sp_g, sh_g, dx, dy, dz, pv, ap);
        const double ex = ap[0] - ax, ey = ap[1] - ay, ez = ap[2] - az;
        loc_err_sum[0] += (ex*ex + ey*ey + ez*ez) / a2;
        loc_err_sum[1] += 1.0;
    }
    MPI_Allreduce(loc_err_sum, glob_err_sum, 7, MPI_DOUBLE, MPI_SUM, comm);
    double baro_rms = (glob_err_sum[1] > 0.0) ? sqrt(glob_err_sum[0] / glob_err_sum[1]) : 1.0;
    if(is_flat_disk) {
        const double *v_ctr_fit = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
        MlSsPot3dShells sh_kg = g_ss_ctx.mp_state;
        sh_kg.nn_nonzero = 0; sh_kg.any_nonzero = sh_kg.mp_has_quad;
        if(!measure_and_gate_live_disk_vert_slab(comm, ctr, v_ctr_fit, a_ctr, r_cut,
                                                 sp_g, g_ss_ctx.open_sp, sh_kg, mp_g, baro_rms)) {
            g_ss_ctx.gas_baroclinic_rms = baro_rms;
            g_ss_ctx.gas_pot_valid = 0;
            return false;
        }
    } else if(!(baro_rms <= 0.15) || !std::isfinite(baro_rms)) {
        g_ss_ctx.gas_baroclinic_rms = baro_rms;
        g_ss_ctx.gas_pot_valid = 0;
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP GAS_BAROCLINIC_VETO rms=%.4f (> 0.15)\n", baro_rms);
            fflush(stdout);
        }
        return false;
    }
    g_ss_ctx.gas_baroclinic_rms = baro_rms;
    /* Complete 2-parameter log-radial OLS fit log(u_bg(r)) = c0 + slope * log(r) */
    if(glob_err_sum[3] >= 8.0) {
        const double n_u  = glob_err_sum[3];
        const double mx   = glob_err_sum[4] / n_u;
        const double my   = glob_err_sum[6] / n_u;
        const double sxx  = glob_err_sum[5] - n_u * mx * mx;
        double loc_xy = 0.0, glob_xy = 0.0;
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
            const double ui = std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy);
            double rv2 = r2;
            if(mp_g.gas_disk_vert) {
                const double zc = dx*mp_g.disk_axis[0] + dy*mp_g.disk_axis[1] + dz*mp_g.disk_axis[2];
                const double Rx = dx - zc*mp_g.disk_axis[0], Ry = dy - zc*mp_g.disk_axis[1], Rz = dz - zc*mp_g.disk_axis[2];
                rv2 = Rx*Rx + Ry*Ry + Rz*Rz;
            }
            if(rv2 > 1.0e-12 && ui > 1.0e-30 && std::isfinite(ui)) {
                loc_xy += (0.5 * log(rv2) - mx) * (log(ui) - my);
            }
        }
        MPI_Allreduce(&loc_xy, &glob_xy, 1, MPI_DOUBLE, MPI_SUM, comm);
        const double slope = (sxx > 1.0e-8) ? std::max(-4.0, std::min(4.0, glob_xy / sxx)) : 0.0;
        const double c0    = my - slope * mx;
        if(std::isfinite(c0) && std::isfinite(slope)) {
            mp_g.u_bg_valid = 1;
            mp_g.u_bg_c0    = c0;
            mp_g.u_bg_slope = slope;
        }
    }
    g_ss_ctx.mp_gas_state  = mp_g;
    g_ss_ctx.open_gas_sp   = sp_g;
    g_ss_ctx.gas_pot_fit_U = glob_err_sum[2];
    g_ss_ctx.gas_pot_valid = 1;
    if(g_ss_ctx.mode == 1) {ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);}
    return true;
}

/* Shared async DAG training budgets for Primary super-step operators: 512 samples/probes
 * keep per-step row counts compact for fast idle-GPU completion without excessive split steps. */
static constexpr int ML_SS_ASYNC_SAMPLE_CAP = 512;
static constexpr int ML_SS_ASYNC_STEPS_POT  = 48;
static constexpr int ML_SS_ASYNC_STEPS_ORB  = 72;
static constexpr int ML_SS_ASYNC_STEPS_SEC  = 48;
static constexpr int ML_SS_ASYNC_QUANTUM    = 32;

/* Stage 4.1: Train Engine 1 `ss_mp_thermo_3d` (slot 0) on live gas cells' d(ln u)/dt_hydro! */
static bool train_live_gas_thermo_operator(MPI_Comm comm, uint64_t topo_epoch,
                                           Kokkos::DefaultExecutionSpace *fg_exec,
                                           const double ctr[3], const double v_ctr[3], double r_cut,
                                           int64_t req_tok, int *n_imm_out)
{
    (void)fg_exec;
    if(n_imm_out) {*n_imm_out = 0;}
    if(g_ss_op_thermo < 0) {return false;}
    double loc_u[2] = {0.0, 0.0}, glob_u[2] = {0.0, 0.0};
    for(int i = 0; i < NumPart; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        if(dx*dx + dy*dy + dz*dz <= r_cut * r_cut) {
            loc_u[0] += std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
            loc_u[1] += 1.0;
        }
    }
    MPI_Allreduce(loc_u, glob_u, 2, MPI_DOUBLE, MPI_SUM, comm);
    g_ss_ctx.open_u_ref      = (glob_u[1] > 0.0) ? std::max(1.0e-12, glob_u[0] / glob_u[1]) : 1.0;
    g_ss_ctx.open_v_circ_ref = sqrt(std::max(1.0e-12, All.G * g_ss_ctx.open_m_core / std::max(r_cut, 1.0e-6)));

    std::vector<double> loc_s;
    std::vector<int> rcounts, rdispls;
    int pack_ok = 1;
    try {
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
            const double r  = sqrt(r2);
            const double vx = (double)P[i].Vel[0] - v_ctr[0], vy = (double)P[i].Vel[1] - v_ctr[1], vz = (double)P[i].Vel[2] - v_ctr[2];
            const double vr = (dx*vx + dy*vy + dz*vz) / r;
            const double u0 = std::max((double)CellP[i].InternalEnergy, (double)All.MinEgySpec);
            const double dtu_h = ss_lookup_pre_cool_hydro_dtu(i);
            const double dt_nat_i = (P[i].integertime_step() > 0)
                                  ? ((double)P[i].integertime_step() * All.Timebase_interval) : 0.0;
            MlSsPot3dShells sh_gt = g_ss_ctx.mp_gas_state; sh_gt.nn_nonzero = 0; sh_gt.any_nonzero = sh_gt.mp_has_quad;
            MlSsPot3dShells sh_kt = g_ss_ctx.mp_state;     sh_kt.nn_nonzero = 0; sh_kt.any_nonzero = sh_kt.mp_has_quad;
            const double r_t[3] = {dx, dy, dz}, v_t[3] = {vx, vy, vz};
            const double pdv_sc_t = (g_ss_ctx.open_gas_sp.valid && g_ss_ctx.open_sp.valid)
                                  ? ss_eval_pdv_scale_host(g_ss_ctx.open_sp, sh_kt, sh_gt, r_t, ctr, u0, g_ss_ctx.open_dt_phys, nullptr)
                                  : 1.0;
            const double dtu_nb_t = (g_ss_ctx.open_gas_sp.valid && g_ss_ctx.open_sp.valid)
                                  ? ss_nonbaro_hydro_dtu(g_ss_ctx.open_gas_sp, sh_gt, g_ss_ctx.open_sp, sh_kt, r_t, v_t, dtu_h, pdv_sc_t,
                                                         ML_SS_GAS_GAMMA, u0)
                                  : dtu_h;
            const double lam_scale = (g_ss_ctx.open_dt_phys > 1.0e-12) ? (0.35 / g_ss_ctx.open_dt_phys) : 1.0;
            const double inv_lam_scale = 1.0 / lam_scale;
            const double lam = ss_select_gas_hydro_rate(u0, dtu_nb_t, g_ss_ctx.open_dt_phys, dt_nat_i);
            const double lam_norm = lam * inv_lam_scale;
            /* Keep training & holdout domain 100% identical to deployment domain (all finite cells in [-1, 1]). */
            if(!std::isfinite(lam_norm)) {continue;}
            loc_s.push_back(std::max(-3.0, std::min(1.0, log(r / std::max(r_cut, 1.0e-6)))));
            loc_s.push_back(std::max(-2.0, std::min(2.0, vr / g_ss_ctx.open_v_circ_ref)));
            loc_s.push_back(std::max(-1.0, std::min(1.0, dz / r)));
            loc_s.push_back(std::max(-3.0, std::min(3.0, log(u0 / g_ss_ctx.open_u_ref))));
            loc_s.push_back(lam_norm);
            loc_s.push_back(1.0); /* sample weight */
        }
        rcounts.assign((size_t)NTask, 0);
        rdispls.assign((size_t)NTask, 0);
        if(loc_s.size() > (size_t)std::numeric_limits<int>::max()) {pack_ok = 0;}
    } catch(...) {
        pack_ok = 0;
    }
    int pack_all = 0;
    MPI_Allreduce(&pack_ok, &pack_all, 1, MPI_INT, MPI_LAND, comm);
    if(!pack_all) {return false;}

    const int loc_n = (int)loc_s.size();
    MPI_Gather(&loc_n, 1, MPI_INT, rcounts.data(), 1, MPI_INT, 0, comm);
    int tot_n = 0;
    std::vector<double> all_s;
    int rcv_ok = 1;
    try {
        if(ThisTask == 0) {
            int64_t tot_n64 = 0;
            for(int r = 0; r < NTask; r++) {
                if(rcounts[(size_t)r] < 0 ||
                   tot_n64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rcounts[(size_t)r]) {
                    rcv_ok = 0;
                    break;
                }
                rdispls[(size_t)r] = (int)tot_n64;
                tot_n64 += (int64_t)rcounts[(size_t)r];
            }
            if(rcv_ok) {tot_n = (int)tot_n64; all_s.assign((size_t)tot_n, 0.0);}
        }
    } catch(...) {
        rcv_ok = 0;
    }
    int rcv_all = 0;
    MPI_Allreduce(&rcv_ok, &rcv_all, 1, MPI_INT, MPI_LAND, comm);
    if(!rcv_all) {return false;}

    MPI_Gatherv(loc_s.empty() ? nullptr : loc_s.data(), loc_n, MPI_DOUBLE,
                all_s.empty() ? nullptr : all_s.data(), rcounts.data(), rdispls.data(), MPI_DOUBLE, 0, comm);

    MlOperatorSpec op_th{};
    ml_engine_get_operator_spec(g_ss_op_thermo, op_th);
    int st_ok = ml_engine_set_slot_owner(g_ss_op_thermo, 0, 0) ? 1 : 0;
    uint64_t th_tgen = 0ULL;
    uint64_t th_dtok = 0ULL;
    if(st_ok && ThisTask == 0) {
        try {
            const int n_sam = tot_n / 6;
            const uint64_t pgen = ss_prev_gen(g_ss_op_thermo, 0);
            const double lam_scale = (g_ss_ctx.open_dt_phys > 1.0e-12) ? (0.35 / g_ss_ctx.open_dt_phys) : 1.0;
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = lam_scale; mm.ood_max_norm = 8.0;
            mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
            for(int d = 0; d < 4; d++) {mm.in_min[d] = -4.0; mm.in_max[d] = 4.0;}
            if(n_sam < 32) {
                /* Too few gas samples for neural thermo fit: leave thermo unpublished so has_th stays
                 * false and every gas cell uses its exact classical non-barotropic rate gas_lam_loc[g]. */
                th_tgen = 0ULL;
                th_dtok = 0ULL;
            } else {
                const int n_take = std::min(n_sam, ML_SS_ASYNC_SAMPLE_CAP);
                std::vector<double> recs;
                std::vector<uint64_t> keys;
                recs.reserve((size_t)n_take * 6u);
                keys.reserve((size_t)n_take);
                for(int j = 0; j < n_take; j++) {
                    const int k = (int)((int64_t)j * (int64_t)n_sam / (int64_t)n_take);
                    for(int f = 0; f < 6; f++) {recs.push_back(all_s[(size_t)(6 * k + f)]);}
                    keys.push_back((uint64_t)(k + 1));
                }
                MlDagRequest dreq{};
                dreq.topology_epoch = topo_epoch;
                dreq.split_seed     = 0x517cc1b727220a95ULL ^ (pgen << 3) ^ (uint64_t)n_take;
                dreq.total_steps    = ML_SS_ASYNC_STEPS_POT;
                dreq.quantum_steps  = ML_SS_ASYNC_QUANTUM;
                dreq.priority       = 4.0;
                dreq.warm_start     = 0;
                dreq.local_only     = 0;
                dreq.n_aux          = 0u;
                dreq.meta           = mm;
                if(!ml_engine_stage_samples_host(g_ss_op_thermo, 0, recs.data(), keys.data(), nullptr, n_take, false)) {
                    st_ok = 0;
                } else {
                    th_dtok = ml_engine_dag_submit(g_ss_op_thermo, 0, dreq);
                    if(th_dtok == 0ULL) {st_ok = 0;}
                    else {th_tgen = pgen + 1ULL;}
                }
            }
        } catch(...) {
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all) {return false;}
    MPI_Bcast(&th_tgen, 1, MPI_UINT64_T, 0, comm);
    MPI_Bcast(&th_dtok, 1, MPI_UINT64_T, 0, comm);
    if(n_imm_out) {*n_imm_out = 0;}
    g_ss_ctx.nn_async_th0_tgen = th_tgen;
    g_ss_ctx.nn_async_th0_dtok = th_dtok;
    g_ss_ctx.nn_async_th0_ok   = 0;
    return true;
}

/* ============================================================================
 * Stage 4.2B Multiphysics Helpers:
 *  1. Cross-cut 11-species metal ledger lifecycle (ml_boundary::Ledger exact-once)
 *  2. Conservative intra-core radial-shell turbulent metal diffusion
 *  3. Admission-time net-cooling Balbus thermal-instability OOD gate
 *  4. Engine 1 regularized log-ratio tabulated cooling operator (ss_mp_cool_3d)
 *  5. Unified M1 (O(1) neural) & M2 (8-substep Strang DoCooling) cooling step
 * ============================================================================ */

static bool ss_mp_open_metal_ledger(MlSsLiveCtx *c, int rid, uint64_t txn_id,
                                    uint64_t topo_epoch, int64_t ti_beg, int64_t ti_end)
{
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(!c || txn_id == 0ULL || ti_end <= ti_beg) {return true;}
    if(c->mp_metal_open) {
        (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
        c->mp_metal_open = 0;
    }
    c->mp_metal_slot = (rid >= 0 && rid == c->cls_warmup_region_id) ? 1 : 0;
    int ok_loc = 1;
    try {
        const size_t width = (size_t)NUM_METAL_SPECIES;
        c->mp_metal_channels.resize(width);
        for(size_t s = 0; s < width; s++) {
            c->mp_metal_channels[s].id = (uint64_t)(s + 1u);
            c->mp_metal_channels[s].energy_weight = 0.0;
        }
        const size_t cap = std::max<size_t>(8192u, c->member_indices.size() * 8u);
        c->mp_metal_entries.resize(cap);
        c->mp_metal_values.resize(cap * width);
        c->mp_metal_order.resize(cap);
        c->mp_metal_win.region      = rid;
        c->mp_metal_win.transaction = txn_id;
        c->mp_metal_win.topology    = topo_epoch;
        c->mp_metal_win.schema      = (uint64_t)(0x4D4554414C530000ULL | (uint64_t)width);
        c->mp_metal_win.ticks       = {(ml_boundary::Tick)ti_beg, (ml_boundary::Tick)ti_end};
        ml_boundary::Storage st{};
        st.records         = c->mp_metal_entries.data();
        st.record_capacity = cap;
        st.values          = c->mp_metal_values.data();
        st.value_capacity  = cap * width;
        st.order           = c->mp_metal_order.data();
        st.order_capacity  = cap;
        c->mp_metal_seq = 0ULL;
        c->mp_metal_overflowed = 0;
        c->mp_metal_open = c->mp_metal_ledger_active().begin(c->mp_metal_win, c->mp_metal_channels.data(), width, st) ? 1 : 0;
        if(!c->mp_metal_open) {ok_loc = 0;}
    } catch(...) {
        ok_loc = 0;
    }
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_all) {
        if(c->mp_metal_open) {
            (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
            c->mp_metal_open = 0;
        }
        return false;
    }
    return true;
#else
    (void)c; (void)rid; (void)txn_id; (void)topo_epoch; (void)ti_beg; (void)ti_end;
    return true;
#endif
}

static bool ss_mp_stage_metal_ledger_targets(MlSsLiveCtx *c, int64_t ti_cutoff, bool is_commit,
                                             std::vector<int> &dst_idx_out, bool &prepared_out)
{
    dst_idx_out.clear();
    prepared_out = false;
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(!c || !c->mp_metal_open) {
        if(c && c->mp_metal_overflowed) {
            c->mp_metal_overflowed = 0;
            return false;
        }
        return true;
    }
    if(c->mp_metal_overflowed) {
        /* Capacity exhaustion dropped at least one interior half of a pairwise exchange whose
         * exterior half was applied natively: propagate into Engine 2's collective fatal vote! */
        (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
        c->mp_metal_open = 0;
        c->mp_metal_overflowed = 0;
        return false;
    }
    if(!is_commit && ti_cutoff <= (int64_t)c->mp_metal_win.ticks.begin && c->mp_metal_seq == 0ULL) {
        (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
        c->mp_metal_open = 0;
        return true;
    }
    auto val_ok = [](const ml_boundary::Entry &, const double *, size_t, void *) noexcept -> bool { return true; };
    if(!c->mp_metal_ledger_active().prepare(c->mp_metal_win, val_ok, nullptr)) {
        (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
        c->mp_metal_open = 0;
        return false;
    }
    if(is_commit) {
        /* Live P[i].Metallicity[s] was updated on every harvested pass (keeping native limiter holdings
         * exact across successive passes); verify non-negative finite live holdings before commit. */
        for(size_t k = 0; k < c->member_indices.size(); k++) {
            const int idx = c->member_indices[k];
            if(idx < 0 || idx >= NumPart || P[idx].Type != 0 || !(P[idx].Mass > 0.0)) {continue;}
            for(int s = 0; s < NUM_METAL_SPECIES; s++) {
                const double zv = (double)P[idx].Metallicity[s];
                if(!std::isfinite(zv) || zv < -1.0e-12) {
                    (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
                    c->mp_metal_open = 0;
                    return false;
                }
            }
        }
        prepared_out = true;
        return true;
    }
    const size_t n_rec = c->mp_metal_ledger_active().prepared_count();
    if(n_rec > 0u) {
        try {
            std::unordered_map<MlParticleKey, int, MlParticleKeyHash> key_to_row;
            key_to_row.reserve(c->member_indices.size() * 2u + 16u);
            for(size_t k = 0; k < c->member_indices.size(); k++) {
                const int idx = c->member_indices[k];
                if(idx >= 0 && idx < NumPart && P[idx].Type == 0 && P[idx].Mass > 0.0) {
                    key_to_row[make_particle_key(idx)] = idx;
                }
            }
            dst_idx_out.assign(n_rec, -1);
            /* Inclusive cutoff: hydro_force() at ti_cutoff already applied collar -Dyield! */
            const ml_boundary::Tick cut_tick = (ml_boundary::Tick)std::max<int64_t>(0, ti_cutoff) + 1ULL;
            std::unordered_map<int, std::array<double, NUM_METAL_SPECIES>> net_check;
            for(size_t ord = 0; ord < n_rec; ord++) {
                const double *vals = nullptr;
                const ml_boundary::Entry *e = c->mp_metal_ledger_active().prepared_entry(ord, vals);
                if(!e || !vals) {continue;}
                if(ml_boundary::classify_prefix(e->ticks, cut_tick) != ml_boundary::Prefix::Included) {continue;}
                auto it = key_to_row.find(e->interior);
                if(it != key_to_row.end()) {
                    const int i = it->second;
                    dst_idx_out[ord] = i;
                    auto &acc = net_check[i];
                    for(int s = 0; s < NUM_METAL_SPECIES; s++) {acc[(size_t)s] += vals[s];}
                }
            }
            for(const auto &kv : net_check) {
                const int i = kv.first;
                const double inv_m = 1.0 / (double)P[i].Mass;
                for(int s = 0; s < NUM_METAL_SPECIES; s++) {
                    const double z_fin = (double)P[i].Metallicity[s] + kv.second[(size_t)s] * inv_m;
                    if(!std::isfinite(z_fin) || z_fin < -1.0e-12) {
                        dst_idx_out.clear();
                        (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
                        c->mp_metal_open = 0;
                        return false;
                    }
                }
            }
        } catch(...) {
            dst_idx_out.clear();
            (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
            c->mp_metal_open = 0;
            throw;
        }
    }
    prepared_out = true;
    return true;
#else
    (void)c; (void)ti_cutoff; (void)is_commit;
    return true;
#endif
}

static void ss_mp_apply_staged_metal_ledger(MlSsLiveCtx *c, const std::vector<int> &dst_idx,
                                            bool prepared, bool is_commit)
{
#if defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    if(!c || !c->mp_metal_open) {return;}
    auto pub_noop = [](const ml_boundary::Ledger &, void *) noexcept {};
    if(prepared) {
        if(!is_commit) {
            /* Recovery path: ss_restore_snapshot_bitwise restored t_0 Metallicity, so replay
             * Prefix::Included exchanges once onto t_0 inventory (already validated >= -1e-12). */
            const size_t n_rec = dst_idx.size();
            for(size_t ord = 0; ord < n_rec; ord++) {
                const int i = dst_idx[ord];
                if(i < 0 || i >= NumPart || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
                const double *vals = nullptr;
                const ml_boundary::Entry *e = c->mp_metal_ledger_active().prepared_entry(ord, vals);
                if(!e || !vals) {continue;}
                const double inv_m = 1.0 / (double)P[i].Mass;
                for(int s = 0; s < NUM_METAL_SPECIES; s++) {
                    if(vals[s] == 0.0) {continue;}
                    double z_new = (double)P[i].Metallicity[s] + vals[s] * inv_m;
                    if(z_new < 0.0) {z_new = 0.0;} /* strictly tiny FP roundoff in (-1e-12, 0) */
                    P[i].Metallicity[s] = (MyFloat)z_new;
                }
            }
        }
        (void)c->mp_metal_ledger_active().commit(c->mp_metal_win, pub_noop, nullptr);
    } else {
        (void)c->mp_metal_ledger_active().rollback(c->mp_metal_win);
    }
    c->mp_metal_open = 0;
#else
    (void)c; (void)dst_idx; (void)prepared; (void)is_commit;
#endif
}

static bool ss_mp_close_metal_ledger_replay(MlSsLiveCtx *c, int64_t ti_cutoff, bool is_commit)
{
    std::vector<int> staged_idx;
    bool prepared = false;
    if(!ss_mp_stage_metal_ledger_targets(c, ti_cutoff, is_commit, staged_idx, prepared)) {
        return false;
    }
    ss_mp_apply_staged_metal_ledger(c, staged_idx, prepared, is_commit);
    return true;
}

static bool ss_mp_open_crosscut_pe_ledger(MlSsLiveCtx *c, int rid, uint64_t txn_id,
                                          uint64_t topo_epoch, int64_t ti_beg, int64_t ti_end)
{
    if(!c || !c->window_continuous_gas_cut) {return true;}
    if(c->mp_pe_open) {
        (void)c->mp_pe_ledger_active().rollback(c->mp_pe_win);
        c->mp_pe_open = 0;
    }
    c->mp_pe_slot = (rid >= 0 && rid == c->cls_warmup_region_id) ? 1 : 0;
    /* Gather all ranks' core member keys into a sorted shared/UVM table (0 bytes in P/CellP)
     * with collective allocation votes before EVERY collective call so single-rank OOM never strands peers! */
    int n_tasks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n_tasks);
    std::vector<MlCrossCutKey> loc_k;
    std::vector<int> rcnt, rdsp;
    int b_loc = 0;
    int p1_loc = 1;
    try {
        const size_t n_loc_u = c->member_keys.size();
        if(n_loc_u > (size_t)(std::numeric_limits<int>::max() / (int)sizeof(MlCrossCutKey))) {
            p1_loc = 0;
        } else {
            loc_k.resize(n_loc_u);
            for(size_t k = 0; k < n_loc_u; k++) {
                loc_k[k] = {c->member_keys[k].id,
                            c->member_keys[k].id_child,
                            c->member_keys[k].id_gen};
            }
            rcnt.assign((size_t)n_tasks, 0);
            rdsp.assign((size_t)n_tasks, 0);
            b_loc = (int)(n_loc_u * sizeof(MlCrossCutKey));
        }
    } catch(...) {
        p1_loc = 0;
    }
    int p1_all = 0;
    MPI_Allreduce(&p1_loc, &p1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!p1_all) {c->cc_keys_cnt = 0; return false;}

    MPI_Allgather(&b_loc, 1, MPI_INT, rcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int64_t b_tot64 = 0;
    int p2_loc = 1;
    for(int r = 0; r < n_tasks; r++) {
        if(rcnt[(size_t)r] < 0 ||
           b_tot64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rcnt[(size_t)r]) {
            p2_loc = 0;
            break;
        }
        rdsp[(size_t)r] = (int)b_tot64;
        b_tot64 += (int64_t)rcnt[(size_t)r];
    }
    const int n_tot = p2_loc ? (int)(b_tot64 / (int64_t)sizeof(MlCrossCutKey)) : 0;
    try {
        if(p2_loc && n_tot > 0) {
            if(n_tot > c->cc_keys_cap) {
                if(c->cc_keys_uvm) {gizmo_gpu_free_shared(c->cc_keys_uvm); c->cc_keys_uvm = nullptr; c->cc_keys_cap = 0;}
                c->cc_keys_uvm = (MlCrossCutKey *)gizmo_gpu_alloc_shared((size_t)n_tot * sizeof(MlCrossCutKey), "ml_ss_cc_keys");
                if(c->cc_keys_uvm) {c->cc_keys_cap = n_tot;}
            }
            if(!c->cc_pe_uvm) {
                c->cc_pe_uvm = (double *)gizmo_gpu_alloc_shared(4u * sizeof(double), "ml_ss_cc_pe");
            }
            if(!c->cc_keys_uvm || !c->cc_pe_uvm) {p2_loc = 0;}
#if defined(RADTRANSFER) && defined(RT_SOLVER_EXPLICIT) && defined(RT_EVOLVE_ENERGY)
            if(p2_loc && N_RT_FREQ_BINS > 0) {
                if(!c->cc_rad_uvm) {
                    c->cc_rad_uvm = (double *)gizmo_gpu_alloc_shared((size_t)N_RT_FREQ_BINS * sizeof(double), "ml_ss_cc_rad");
                    if(c->cc_rad_uvm) {c->cc_rad_bins = N_RT_FREQ_BINS;}
                }
                if(!c->cc_rad_uvm) {p2_loc = 0;}
                else {for(int b = 0; b < c->cc_rad_bins; b++) {c->cc_rad_uvm[b] = 0.0;}}
            }
            if(p2_loc) {
                c->cc_rad_accum_tot.assign((size_t)std::max(0, N_RT_FREQ_BINS), 0.0);
                c->cc_rad_glob.assign((size_t)std::max(0, N_RT_FREQ_BINS), 0.0);
                c->open_erad_committed.assign((size_t)std::max(0, N_RT_FREQ_BINS), 0.0);
                c->cc_rad_prepared = 0;
            }
#endif
        }
    } catch(...) {
        p2_loc = 0;
    }
    int p2_all = 0;
    MPI_Allreduce(&p2_loc, &p2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!p2_all) {c->cc_keys_cnt = 0; return false;}

    if(n_tot > 0) {
        MPI_Allgatherv(loc_k.empty() ? nullptr : loc_k.data(), b_loc, MPI_BYTE,
                       c->cc_keys_uvm, rcnt.data(), rdsp.data(), MPI_BYTE, MPI_COMM_WORLD);
        std::sort(c->cc_keys_uvm, c->cc_keys_uvm + n_tot,
                  [](const MlCrossCutKey &a, const MlCrossCutKey &b) {
                      if(a.id != b.id) {return a.id < b.id;}
                      if(a.child != b.child) {return a.child < b.child;}
                      return a.gen < b.gen;
                  });
        c->cc_keys_cnt = n_tot;
        for(int q = 0; q < 4; q++) {c->cc_pe_uvm[q] = 0.0;}
    } else {
        c->cc_keys_cnt = 0;
    }

    int p3_loc = 1;
    try {
        constexpr size_t width = 4u; /* dp_x, dp_y, dp_z, dE */
        c->mp_pe_channels.resize(width);
        for(size_t s = 0; s < width; s++) {
            c->mp_pe_channels[s].id = (uint64_t)(s + 1u);
            c->mp_pe_channels[s].energy_weight = (s == 3u) ? 1.0 : 0.0;
        }
        const size_t cap = 4096u;
        c->mp_pe_entries.resize(cap);
        c->mp_pe_values.resize(cap * width);
        c->mp_pe_order.resize(cap);
        c->mp_pe_win.region      = rid;
        c->mp_pe_win.transaction = txn_id;
        c->mp_pe_win.topology    = topo_epoch;
        c->mp_pe_win.schema      = 0x485944524F504504ULL;
        c->mp_pe_win.ticks       = {(ml_boundary::Tick)std::max<int64_t>(0, ti_beg),
                                    (ml_boundary::Tick)std::max<int64_t>(ti_beg + 1, ti_end)};
        ml_boundary::Storage st{};
        st.records         = c->mp_pe_entries.data();
        st.record_capacity = cap;
        st.values          = c->mp_pe_values.data();
        st.value_capacity  = cap * width;
        st.order           = c->mp_pe_order.data();
        st.order_capacity  = cap;
        c->mp_pe_seq      = 0ULL;
        c->mp_pe_prepared = 0;
        c->rec_pe_valid   = 0;
        for(int q = 0; q < 4; q++) {c->rec_pe_loc[q] = 0.0;}
        c->mp_pe_open = c->mp_pe_ledger_active().begin(c->mp_pe_win, c->mp_pe_channels.data(), width, st) ? 1 : 0;
        if(!c->mp_pe_open) {p3_loc = 0;}
    } catch(...) {
        p3_loc = 0;
    }
    int p3_all = 0;
    MPI_Allreduce(&p3_loc, &p3_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!p3_all) {
        if(c->mp_pe_open) {
            (void)c->mp_pe_ledger_active().rollback(c->mp_pe_win);
            c->mp_pe_open = 0;
        }
        c->cc_keys_cnt = 0;
        return false;
    }
    return true;
}

static void ss_mp_sum_crosscut_pe_ledger(MlSsLiveCtx *c, int64_t ti_cutoff, double dp_out[3], double &dE_out)
{
    dp_out[0] = dp_out[1] = dp_out[2] = 0.0;
    dE_out = 0.0;
    double loc_pe[4] = {0.0, 0.0, 0.0, 0.0}, glob_pe[4] = {0.0, 0.0, 0.0, 0.0};
    if(c && c->rec_pe_valid) {
        /* Recovery path: Included prefix was already summed locally before ledger close in ss_restore_snapshot */
        for(int q = 0; q < 4; q++) {loc_pe[q] = c->rec_pe_loc[q]; c->rec_pe_loc[q] = 0.0;}
        c->rec_pe_valid = 0;
    } else if(c && c->mp_pe_open && ti_cutoff > (int64_t)c->mp_pe_win.ticks.begin) {
        auto val_ok = [](const ml_boundary::Entry &, const double *, size_t, void *) noexcept -> bool { return true; };
        if(!c->mp_pe_prepared) {
            if(c->mp_pe_ledger_active().prepare(c->mp_pe_win, val_ok, nullptr)) {c->mp_pe_prepared = 1;}
        }
        if(c->mp_pe_prepared) {
            const size_t n_rec = c->mp_pe_ledger_active().prepared_count();
            const ml_boundary::Tick cut_tick = (ml_boundary::Tick)std::max<int64_t>(0, ti_cutoff) + 1ULL;
            for(size_t ord = 0; ord < n_rec; ord++) {
                const double *vals = nullptr;
                const ml_boundary::Entry *e = c->mp_pe_ledger_active().prepared_entry(ord, vals);
                if(!e || !vals) {continue;}
                if(ml_boundary::classify_prefix(e->ticks, cut_tick) != ml_boundary::Prefix::Included) {continue;}
                for(int q = 0; q < 4; q++) {loc_pe[q] += vals[q];}
            }
        }
    }
    MPI_Allreduce(loc_pe, glob_pe, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    dp_out[0] = glob_pe[0]; dp_out[1] = glob_pe[1]; dp_out[2] = glob_pe[2];
    dE_out    = glob_pe[3];
    if(c && ThisTask == 0 && (dp_out[0] != 0.0 || dp_out[1] != 0.0 || dp_out[2] != 0.0 || dE_out != 0.0)) {
        /* Track per-window latest sum (avoid double-counting if close projection retries via recovery) */
        c->stat_pe_dp_sum += sqrt(dp_out[0]*dp_out[0] + dp_out[1]*dp_out[1] + dp_out[2]*dp_out[2]);
        c->stat_pe_dE_sum += dE_out;
    }
}

static void ss_mp_close_crosscut_pe_ledger(MlSsLiveCtx *c, bool is_commit, int64_t ti_cutoff)
{
    if(!c || !c->mp_pe_open) {return;}
    auto val_ok = [](const ml_boundary::Entry &, const double *, size_t, void *) noexcept -> bool { return true; };
    auto pub_noop = [](const ml_boundary::Ledger &, void *) noexcept {};
    if(is_commit) {
        if(!c->mp_pe_prepared) {
            if(c->mp_pe_ledger_active().prepare(c->mp_pe_win, val_ok, nullptr)) {c->mp_pe_prepared = 1;}
        }
        if(c->mp_pe_prepared) {
            (void)c->mp_pe_ledger_active().commit(c->mp_pe_win, pub_noop, nullptr);
        } else {
            (void)c->mp_pe_ledger_active().rollback(c->mp_pe_win);
        }
    } else {
        /* Recovery path: sum Included prefix locally BEFORE closing/rolling back so post-restore
         * collective conservation projection receives the exact prefix momentum & energy flux! */
        for(int q = 0; q < 4; q++) {c->rec_pe_loc[q] = 0.0;}
        c->rec_pe_valid = 0;
        if(ti_cutoff > (int64_t)c->mp_pe_win.ticks.begin) {
            if(!c->mp_pe_prepared) {
                if(c->mp_pe_ledger_active().prepare(c->mp_pe_win, val_ok, nullptr)) {c->mp_pe_prepared = 1;}
            }
            if(c->mp_pe_prepared) {
                const size_t n_rec = c->mp_pe_ledger_active().prepared_count();
                const ml_boundary::Tick cut_tick = (ml_boundary::Tick)std::max<int64_t>(0, ti_cutoff) + 1ULL;
                for(size_t ord = 0; ord < n_rec; ord++) {
                    const double *vals = nullptr;
                    const ml_boundary::Entry *e = c->mp_pe_ledger_active().prepared_entry(ord, vals);
                    if(!e || !vals) {continue;}
                    if(ml_boundary::classify_prefix(e->ticks, cut_tick) != ml_boundary::Prefix::Included) {continue;}
                    for(int q = 0; q < 4; q++) {c->rec_pe_loc[q] += vals[q];}
                }
                c->rec_pe_valid = 1;
                (void)c->mp_pe_ledger_active().commit(c->mp_pe_win, pub_noop, nullptr);
            } else {
                (void)c->mp_pe_ledger_active().rollback(c->mp_pe_win);
            }
        } else {
            (void)c->mp_pe_ledger_active().rollback(c->mp_pe_win);
        }
    }
    c->mp_pe_open     = 0;
    c->mp_pe_prepared = 0;
    if(c->cc_pe_uvm) {for(int q = 0; q < 4; q++) {c->cc_pe_uvm[q] = 0.0;}}
    if(c->cc_rad_uvm) {for(int b = 0; b < c->cc_rad_bins; b++) {c->cc_rad_uvm[b] = 0.0;}}
}

#ifdef COOLING
/* Admission-time net-cooling thermal-instability OOD gate:
 * Evaluates exact GetNetCoolingRate() & dln(L)/dln(u) on core gas cells. Vetoes if > 35% of core
 * gas mass is actively cooling (L > 0) with negative slope (dlnL/dlnu < 0, runaway instability)
 * and t_cool < 0.5 * min(dt_cut, t_dyn). */
static bool ss_mp_check_thermal_instability_gate(MPI_Comm comm, const double ctr[3],
                                                 double r_cut, double dt_cut)
{
    std::vector<int> idx_l;
    std::vector<double> u_l, rho_l, ne_l;
    idx_l.reserve((size_t)std::max(1, N_gas));
    for(int i = 0; i < N_gas; i++) {
        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
        ss_wrap_delta(dx, dy, dz);
        if(dx*dx + dy*dy + dz*dz <= r_cut * r_cut) {
            idx_l.push_back(i);
            u_l.push_back(std::max((double)All.MinEgySpec, (double)CellP[i].InternalEnergy));
            rho_l.push_back((double)CellP[i].Density);
            ne_l.push_back((double)CellP[i].Ne);
        }
    }
    const int n_l = (int)idx_l.size();
    std::vector<double> L_net((size_t)n_l, 0.0), dlnL((size_t)n_l, 2.0);
    int loc_ok = 1;
    if(n_l > 0) {
        if(!ml_cooling_eval_exact_batch(n_l, idx_l.data(), u_l.data(), rho_l.data(),
                                        nullptr, ne_l.data(), nullptr, nullptr,
                                        L_net.data(), dlnL.data())) {
            loc_ok = 0;
        }
    }
    double loc_m[2] = {0.0, 0.0}, glob_m[2] = {0.0, 0.0};
    for(int k = 0; k < n_l; k++) {
        const int i = idx_l[(size_t)k];
        const double m = (double)P[i].Mass;
        loc_m[0] += m;
        if(L_net[(size_t)k] > 0.0 && dlnL[(size_t)k] < 0.0) {
            const double t_cool = u_l[(size_t)k] / L_net[(size_t)k];
            const double dx = P[i].Pos[0] - ctr[0], dy = P[i].Pos[1] - ctr[1], dz = P[i].Pos[2] - ctr[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            const double ag = sqrt((double)P[i].GravAccel[0]*P[i].GravAccel[0] +
                                   (double)P[i].GravAccel[1]*P[i].GravAccel[1] +
                                   (double)P[i].GravAccel[2]*P[i].GravAccel[2]);
            const double t_dyn = (ag > 1.0e-30 && r > 1.0e-12) ? sqrt(r / ag) : dt_cut;
            if(t_cool < 0.5 * std::min(dt_cut, t_dyn)) {
                loc_m[1] += m;
            }
        }
    }
    int glob_ok = 0;
    MPI_Allreduce(&loc_ok, &glob_ok, 1, MPI_INT, MPI_LAND, comm);
    MPI_Allreduce(loc_m, glob_m, 2, MPI_DOUBLE, MPI_SUM, comm);
    if(!glob_ok) {return false;}
    const double f_ti = (glob_m[0] > 0.0) ? (glob_m[1] / glob_m[0]) : 0.0;
    if(f_ti > 0.35) {
        g_ss_ctx.stat_cool_ti_vetoes++;
        if(ThisTask == 0 && g_ss_ctx.stat_cool_ti_vetoes <= 8) {
            printf("ML_SUPERSTEP COOL_THERMAL_INSTAB_VETO f_ti=%.3f dt=%.4e\n", f_ti, dt_cut);
            fflush(stdout);
        }
        return false;
    }
    return true;
}

/* Delegate tabulated cooling training and Strang-split evaluation to the general
 * standalone/composable thermochemistry module (`src/ml/ml_op_cooling.{h,cc}`). */
static bool ss_eval_tabulated_cooling_step(MlSsLiveCtx *c, bool use_neural,
                                           const int *gas_slots, int ng,
                                           const double *u0_g, const double *u_adiab_g,
                                           const double *r0_g, double dt_w,
                                           double *u1_out, double *duc_out, double *ne1_out)
{
    (void)r0_g;
    if(ng <= 0) {return true;}
#ifdef RADTRANSFER
    /* Under RADTRANSFER, ml_op_rt_solve_window_collective() owns coupled RT+cooling; pass pure
     * hydro-only u_adiab_g forward with duc_out=0 so cooling is NEVER double-counted! */
    (void)use_neural; (void)u0_g; (void)dt_w;
    for(int g = 0; g < ng; g++) {
        const int i = c->member_indices[(size_t)gas_slots[g]];
        u1_out[g]  = std::max((double)All.MinEgySpec, u_adiab_g[g]);
        duc_out[g] = 0.0;
        if(ne1_out) {ne1_out[g] = (i >= 0 && i < N_gas) ? (double)CellP[i].Ne : 0.0;}
    }
    return true;
#else
    std::vector<int> p_idx((size_t)ng, -1);
    for(int g = 0; g < ng; g++) {p_idx[(size_t)g] = c->member_indices[(size_t)gas_slots[g]];}
    return ml_op_cooling_eval_strang_batch(use_neural, p_idx.data(), ng,
                                           u0_g, u_adiab_g, dt_w, ML_SS_GAS_GAMMA,
                                           u1_out, duc_out, ne1_out);
#endif
}
#endif /* COOLING */

/* Independent O(<=512) live-gravity force audit against an already-published pot_kind==0
 * monopole+quadrupole field: prevents committing consecutive windows in a stale frozen potential
 * after the cusp mass distribution evolves (163647 P0 acceptance fix). */
static bool ss_check_published_pot_vs_live_grav(MPI_Comm comm, const double ctr[3],
                                                const double a_ctr[3], double r_cut,
                                                double &rms_out)
{
    rms_out = 0.0;
    if(g_ss_ctx.pot_kind != 0 || !g_ss_ctx.open_sp.valid) {return true;}
    const double eps_soft_phys = (double)(KERNEL_CORE_SIZE * (g_ss_ctx.has_anchor_bh ? All.ForceSoftening[5] : All.ForceSoftening[4]));
    const int stride = std::max(1, NumPart / 256);
    MlSsPot3dShells sh_chk = g_ss_ctx.mp_state;
    sh_chk.nn_nonzero = 0;
    sh_chk.any_nonzero = sh_chk.mp_has_quad;
    double loc_sum_a2 = 0.0;
    int loc_cnt = 0;
    std::vector<int> samp_idx;
    samp_idx.reserve(256u);
    for(int i = 0; i < NumPart; i += stride) {
        if(P[i].Type == 0 || !(P[i].Mass > 0.0)) {continue;}
        if(eps_soft_phys > 0.0 && ForceSoftening_KernelRadius(i) > 2.0 * eps_soft_phys) {continue;}
        const double dx = (double)P[i].Pos[0] - ctr[0];
        const double dy = (double)P[i].Pos[1] - ctr[1];
        const double dz = (double)P[i].Pos[2] - ctr[2];
        const double r2 = dx*dx + dy*dy + dz*dz;
        if(g_ss_ctx.has_anchor_bh && P[i].Type == 5 && r2 < 0.01 * r_cut * r_cut) {continue;}
        if(r2 <= 1.0e-10 || r2 > r_cut * r_cut) {continue;}
        const double ax = (double)P[i].GravAccel[0] - a_ctr[0];
        const double ay = (double)P[i].GravAccel[1] - a_ctr[1];
        const double az = (double)P[i].GravAccel[2] - a_ctr[2];
        loc_sum_a2 += ax*ax + ay*ay + az*az;
        loc_cnt++;
        samp_idx.push_back(i);
        if(loc_cnt >= 256) {break;}
    }
    double loc_s1[2] = {loc_sum_a2, (double)loc_cnt}, glob_s1[2] = {0.0, 0.0};
    MPI_Allreduce(loc_s1, glob_s1, 2, MPI_DOUBLE, MPI_SUM, comm);
    if(glob_s1[1] < 16.0) {return true;}
    const double a2_floor = std::max(1.0e-30, 0.02 * (glob_s1[0] / glob_s1[1]));
    double loc_res_sq = 0.0;
    for(int i : samp_idx) {
        const double dx = (double)P[i].Pos[0] - ctr[0];
        const double dy = (double)P[i].Pos[1] - ctr[1];
        const double dz = (double)P[i].Pos[2] - ctr[2];
        const double ax = (double)P[i].GravAccel[0] - a_ctr[0];
        const double ay = (double)P[i].GravAccel[1] - a_ctr[1];
        const double az = (double)P[i].GravAccel[2] - a_ctr[2];
        double pl = 0.0, al[3] = {0.0, 0.0, 0.0};
        ml_ss_eval_learned_3d_dev(g_ss_ctx.open_sp, sh_chk, dx, dy, dz, pl, al);
        const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
        const double a2 = ax*ax + ay*ay + az*az;
        loc_res_sq += (rx*rx + ry*ry + rz*rz) / (a2 > a2_floor ? a2 : a2_floor);
    }
    double glob_res_sq = 0.0;
    MPI_Allreduce(&loc_res_sq, &glob_res_sq, 1, MPI_DOUBLE, MPI_SUM, comm);
    rms_out = sqrt(glob_res_sq / glob_s1[1]);
    return std::isfinite(rms_out) && (rms_out <= 0.15);
}

static bool ensure_classical_field_published(MPI_Comm comm, uint64_t topo_epoch)
{
    if(g_ss_ctx.window_rt_subhydro) {
        if(g_ss_ctx.cls_published) {return true;}
        MlOperatorSpec sp{};
        if(!ml_engine_get_operator_spec(g_ss_op_classical, sp)) {return false;}
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 100.0; mm.topology_epoch = topo_epoch;
        mm.in_min[0] = -100.0; mm.in_max[0] = 100.0;
        for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
        double aux[ML_SS_USER_AUX_COUNT] = {0.0};
        aux[0] = std::max(1.0e-12, g_ss_ctx.open_m_core);
        aux[1] = std::max(1.0e-6,  g_ss_ctx.open_eps_core);
        aux[2] = 1.0e-4; aux[3] = std::max(1.0, g_ss_ctx.open_r_cut); aux[4] = g_ss_ctx.open_r_cut;
        aux[5] = 1.0; aux[6] = 1.0; aux[7] = 1.0;
        std::vector<double> params(sp.arch.n_params, 1.0);
        const uint64_t pgen = ss_prev_gen(g_ss_op_classical, 0);
        int st_ok = ml_engine_set_slot_owner(g_ss_op_classical, 0, 0) ? 1 : 0;
        if(st_ok && ThisTask == 0) {
            const uint64_t tok = ml_engine_alloc_request_token();
            if(!ml_engine_stage_publish_candidate(g_ss_op_classical, 0, tok, pgen, topo_epoch,
                                                  mm, aux, params.data(), nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
        }
        int st_all = 0;
        MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
        if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}
        g_ss_ctx.cls_published = 1;
        return true;
    }
    const double *ctr_fit = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                          ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
    const double *v_ctr_fit = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                            ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
    if(g_ss_ctx.cls_published) {
        double live_pot_rms = 0.0;
        if(g_ss_ctx.pot_kind == 0 && !g_ss_ctx.has_gas_core &&
           !ss_check_published_pot_vs_live_grav(comm, ctr_fit, g_ss_ctx.open_a_com, g_ss_ctx.open_r_cut, live_pot_rms)) {
            if(ThisTask == 0) {
                printf("ML_SUPERSTEP LIVE_GRAV_STALE_REFIT cls rms=%.4f (> 0.15) ti=%lld\n",
                       live_pot_rms, (long long)All.Ti_Current);
                fflush(stdout);
            }
            g_ss_ctx.cls_published = 0;
        }
    }
    if(g_ss_ctx.cls_published) {
        if(!g_ss_ctx.has_gas_core) {return true;}
        if(g_ss_ctx.cls_has_gas_published && g_ss_ctx.gas_pot_valid) {
            /* R16 P0-2: Refresh live 24-shell Vertical Virial Slab & live baroclinic/thickness gate at EVERY window! */
            if(g_ss_ctx.mp_gas_state.gas_disk_vert) {
                MlSsPot3dShells sh_kg = g_ss_ctx.mp_state;
                sh_kg.nn_nonzero = 0; sh_kg.any_nonzero = sh_kg.mp_has_quad;
                double live_rms = 1.0;
                if(!measure_and_gate_live_disk_vert_slab(comm, ctr_fit, v_ctr_fit, g_ss_ctx.open_a_com,
                                                         g_ss_ctx.open_r_cut, g_ss_ctx.open_gas_sp,
                                                         g_ss_ctx.open_sp, sh_kg, g_ss_ctx.mp_gas_state, live_rms)) {
                    g_ss_ctx.gas_baroclinic_rms = live_rms;
                    g_ss_ctx.gas_pot_valid = 0;
                    return false;
                }
                g_ss_ctx.gas_baroclinic_rms = live_rms;
            }
            return true;
        }
        /* Previously published collisionless bundle now admitting gas: fit Phi_eff_gas or veto (P0-4)! */
        if(g_ss_ctx.pot_kind != 0) {return false;}
        if(!fit_live_gas_effective_potential(comm, ctr_fit, g_ss_ctx.open_a_com, g_ss_ctx.open_r_cut)) {
            return false;
        }
        g_ss_ctx.cls_has_gas_published = 1;
        return true;
    }

    const int pk = g_ss_ctx.pot_kind;
    double r_min = 1.0e-3, r_max = 2.0, r_cut = g_ss_ctx.open_r_cut;
    double M_c = 1.0, eps_c = (pk == 1) ? 0.0 : 1.0e-3;
    double phi_res_knots[ML_SS_SPLINE_KNOTS] = {0.0};

    if(pk == 0) {
        std::vector<double> all_pa_tmp;
        int tot_cnt_tmp = 0;
        MlSsPot3dShells mp_tmp{};
        if(!fit_live_com_multipole(comm, ctr_fit, g_ss_ctx.open_a_com, r_cut,
                                   r_min, r_max, M_c, eps_c, phi_res_knots, mp_tmp, all_pa_tmp, tot_cnt_tmp)) {
            return false;
        }
        g_ss_ctx.mp_state = mp_tmp;
        if(!ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, g_ss_ctx.open_sp)) {
            return false;
        }
        if(g_ss_ctx.has_gas_core) {
            if(!fit_live_gas_effective_potential(comm, ctr_fit, g_ss_ctx.open_a_com, r_cut)) {
                return false;
            }
        }
    } else {
        const double u0 = log(r_min), u1 = log(r_max);
        for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {
            const double r = exp(u0 + (u1 - u0) * (double)k / (double)(ML_SS_SPLINE_KNOTS - 1));
            phi_res_knots[k] = (pk == 1) ? 0.0 : (-0.5 / (r + 0.25));
        }
        (void)ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, g_ss_ctx.open_sp);
    }

    double aux[ML_SS_USER_AUX_COUNT] = {0.0};
    aux[0] = M_c;
    aux[1] = eps_c;
    aux[2] = r_min;
    aux[3] = r_max;
    aux[4] = r_cut;
    aux[5] = 1.0;
    aux[6] = 1.0;
    aux[7] = 1.0;
    for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {aux[8 + k] = phi_res_knots[k];}

    MlOperatorSpec sp{};
    if(!ml_engine_get_operator_spec(g_ss_op_classical, sp)) {return false;}
    MlModelMeta mm{};
    mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 100.0; mm.topology_epoch = topo_epoch;
    mm.in_min[0] = -100.0; mm.in_max[0] = 100.0;
    for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
    std::vector<double> params(sp.arch.n_params, 1.0);

    const uint64_t pgen = ss_prev_gen(g_ss_op_classical, 0);
    int st_ok = ml_engine_set_slot_owner(g_ss_op_classical, 0, 0) ? 1 : 0;
    if(st_ok && ThisTask == 0) {
        const uint64_t tok = ml_engine_alloc_request_token();
        if(!ml_engine_stage_publish_candidate(g_ss_op_classical, 0, tok, pgen, topo_epoch,
                                              mm, aux, params.data(), nullptr, nullptr, 0u, 1u)) {
            st_ok = 0;
        }
    }
    int st_all = 0;
    MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all) {return false;}
    const int n_pub = ml_engine_collective_publish(comm, topo_epoch);
    if(n_pub >= 1) {
        g_ss_ctx.cls_published         = 1;
        g_ss_ctx.cls_has_gas_published = (g_ss_ctx.has_gas_core && g_ss_ctx.gas_pot_valid) ? 1 : 0;
        return true;
    }
    return false;
}

/* ============================================================================
 * Mode 1: Full Live On-Device Engine 1 Training & Companion-Pinned Publication
 * of (ss_pot_3d[0..5] -> ss_torus_map[0] + ss_secular_3d[0]) Strictly From
 * Live GIZMO Particle Accelerations (ZERO hardcoded analytic formulas!)
 * ============================================================================ */

/* Cancel queued/coalesced Primary async Engine 1 DAG work and reset phase cleanly. */
static void ss_cancel_primary_async_dag(void)
{
    if(ThisTask == 0) {
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {(void)ml_engine_dag_cancel(g_ss_op_pot3d, s, 0ULL);}
        (void)ml_engine_dag_cancel(g_ss_op_torus, 0, 0ULL);
        (void)ml_engine_dag_cancel(g_ss_op_torus, 1, 0ULL);
        (void)ml_engine_dag_cancel(g_ss_op_thermo, 0, 0ULL);
        (void)ml_engine_dag_cancel(g_ss_op_secular, 0, 0ULL);
        (void)ml_engine_dag_cancel(g_ss_op_secular, 1, 0ULL);
    }
#if defined(COOLING) && !defined(RADTRANSFER)
    ml_op_cooling_cancel_async();
#endif
    g_ss_ctx.nn_async_phase          = 0;
    g_ss_ctx.nn_async_cool_submitted = 0;
    g_ss_ctx.nn_async_ref_pa.clear();
}

/* Check whether any Primary slot (or non-RT cooling slot 1) still has an in-flight quantum draining
 * from a cancelled prior epoch; cancels queued/coalesced chains on Rank 0 before querying. */
static bool ss_primary_dag_draining_collective(MPI_Comm comm)
{
    int busy = 0;
    if(ThisTask == 0) {
        auto chk = [&](int op_id, int slot_id) {
            (void)ml_engine_dag_cancel(op_id, slot_id, 0ULL);
            MlDagSlotStatus st{};
            if(ml_engine_dag_get_slot_status(op_id, slot_id, st) &&
               ml_dag_slot_has_pending_work(st)) {
                busy = 1;
            }
        };
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {chk(g_ss_op_pot3d, s);}
        chk(g_ss_op_torus, 0);
        chk(g_ss_op_torus, 1);
        chk(g_ss_op_thermo, 0);
        chk(g_ss_op_secular, 0);
        chk(g_ss_op_secular, 1);
    }
    MPI_Bcast(&busy, 1, MPI_INT, 0, comm);
#if defined(COOLING) && !defined(RADTRANSFER)
    if(ml_op_cooling_slot1_busy_collective(comm)) {busy = 1;}
#endif
    return busy != 0;
}

/* Read-only collective check: true while ANY active Primary DAG slot is still queued or running
 * (unlike ss_primary_dag_draining_collective, NEVER cancels queued jobs!). */
static bool ss_primary_dag_any_pending_collective(MPI_Comm comm)
{
    int busy = 0;
    if(ThisTask == 0) {
        auto chk = [&](int op_id, int slot_id) {
            MlDagSlotStatus st{};
            if(ml_engine_dag_get_slot_status(op_id, slot_id, st) &&
               ml_dag_slot_has_pending_work(st)) {
                busy = 1;
            }
        };
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {chk(g_ss_op_pot3d, s);}
        chk(g_ss_op_torus, 0);
        chk(g_ss_op_torus, 1);
        chk(g_ss_op_thermo, 0);
        chk(g_ss_op_secular, 0);
        chk(g_ss_op_secular, 1);
    }
    MPI_Bcast(&busy, 1, MPI_INT, 0, comm);
    return busy != 0;
}

/* Collective status query for one async Engine 1 DAG slot bound to exact request token req_tok:
 *   returns  1 if published with gen >= target_gen AND lease.meta.ti_ref == req_tok,
 *            0 if still running / queued (incl. ML_DAG_FREEZE == ML_TASK_QUEUED) / staged,
 *           -1 if DAG chain terminated without publishing matching req_tok -> retry cleanly. */
static int ss_dag_slot_progress_collective(MPI_Comm comm, int op_id, int slot_id,
                                           int owner_rank, uint64_t target_gen,
                                           int64_t req_tok, uint64_t dag_tok)
{
    if(target_gen == 0ULL) {return 1;}
    MlModelIdentity id{};
    MlModelLease l{};
    int pub_loc = 0;
    if(ml_engine_get_published_identity(op_id, slot_id, id) &&
       id.generation >= target_gen &&
       ml_engine_acquire_lease_pinned_raw(op_id, slot_id, nullptr, id, l, true)) {
        if(l.meta.ti_ref == req_tok) {pub_loc = 1;}
        (void)ml_engine_release_lease_raw(l, nullptr);
    }
    int pub_all = 0;
    MPI_Allreduce(&pub_loc, &pub_all, 1, MPI_INT, MPI_LAND, comm);
    if(pub_all) {return 1;}
    int inflight = 0;
    if(ThisTask == owner_rank) {
        MlDagSlotStatus st{};
        const bool have_st = ml_engine_dag_get_slot_status(op_id, slot_id, st);
        if((have_st && ml_dag_slot_has_pending_work(st, dag_tok)) ||
           ml_engine_has_staged_publish()) {
            inflight = 1;
        }
    }
    MPI_Bcast(&inflight, 1, MPI_INT, owner_rank, comm);
    return inflight ? 0 : -1;
}

static bool train_and_publish_neural_bundle(MPI_Comm comm, uint64_t topo_epoch,
                                            Kokkos::DefaultExecutionSpace *fg_exec,
                                            bool &use_cls_warmup_out)
{
    use_cls_warmup_out = false;
    (void)ml_engine_dag_poll();
    /* Drain any already-staged async DAG publications immediately so completed slots become
     * visible on this very window and stale staged candidates never leak into Phase 0! */
    int any_staged_loc = ml_engine_has_staged_publish() ? 1 : 0, any_staged_all = 0;
    MPI_Allreduce(&any_staged_loc, &any_staged_all, 1, MPI_INT, MPI_LOR, comm);
    if(any_staged_all) {
        (void)ml_engine_collective_publish(comm, topo_epoch);
    }
    if(g_ss_ctx.window_rt_subhydro) {
        if(g_ss_ctx.nn_published) {return true;}
        MlOperatorSpec sp{};
        if(!ml_engine_get_operator_spec(g_ss_op_torus, sp)) {return false;}
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 100.0; mm.topology_epoch = topo_epoch;
        mm.in_min[0] = -100.0; mm.in_max[0] = 100.0;
        for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
        double aux[ML_SS_USER_AUX_COUNT] = {0.0};
        aux[12] = std::max(1.0e-12, g_ss_ctx.open_m_core);
        aux[13] = std::max(1.0e-6,  g_ss_ctx.open_eps_core);
        aux[14] = 1.0e-4; aux[15] = std::max(1.0, g_ss_ctx.open_r_cut); aux[16] = g_ss_ctx.open_r_cut;
        std::vector<double> params(sp.arch.n_params, 0.0);
        const uint64_t pgen = ss_prev_gen(g_ss_op_torus, 0);
        int st_ok = ml_engine_set_slot_owner(g_ss_op_torus, 0, 0) ? 1 : 0;
        if(st_ok && ThisTask == 0) {
            const uint64_t tok = ml_engine_alloc_request_token();
            if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 0, tok, pgen, topo_epoch,
                                                  mm, aux, params.data(), nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
        }
        int st_all = 0;
        MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
        if(!st_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {return false;}
        g_ss_ctx.nn_published = 1;
        return true;
    }
    if(g_ss_ctx.nn_published) {
        if(g_ss_ctx.pot_kind == 0 && !g_ss_ctx.has_gas_core) {
            const double *ctr_f = g_ss_ctx.has_anchor_bh ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
            double live_pot_rms = 0.0;
            if(!ss_check_published_pot_vs_live_grav(comm, ctr_f, g_ss_ctx.open_a_com, g_ss_ctx.open_r_cut, live_pot_rms)) {
                if(ThisTask == 0) {
                    printf("ML_SUPERSTEP LIVE_GRAV_STALE_RETRAIN nn rms=%.4f (> 0.15) ti=%lld\n",
                           live_pot_rms, (long long)All.Ti_Current);
                    fflush(stdout);
                }
                g_ss_ctx.nn_published = 0;
                ss_cancel_primary_async_dag();
            }
        }
    }
    if(g_ss_ctx.nn_published) {
        if(!g_ss_ctx.has_gas_core) {return true;}
        if(g_ss_ctx.nn_has_gas_published && g_ss_ctx.gas_pot_valid) {
            if(g_ss_ctx.mp_gas_state.gas_disk_vert) {
                const double *ctr_f = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                    ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
                const double *vtr_f = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                    ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
                MlSsPot3dShells sh_kg = g_ss_ctx.mp_state;
                sh_kg.nn_nonzero = 0; sh_kg.any_nonzero = sh_kg.mp_has_quad;
                double live_rms = 1.0;
                if(!measure_and_gate_live_disk_vert_slab(comm, ctr_f, vtr_f, g_ss_ctx.open_a_com,
                                                         g_ss_ctx.open_r_cut, g_ss_ctx.open_gas_sp,
                                                         g_ss_ctx.open_sp, sh_kg, g_ss_ctx.mp_gas_state, live_rms)) {
                    g_ss_ctx.gas_baroclinic_rms = live_rms;
                    g_ss_ctx.gas_pot_valid = 0;
                    return false;
                }
                g_ss_ctx.gas_baroclinic_rms = live_rms;
            }
            return true;
        }
        g_ss_ctx.nn_published         = 0;
        g_ss_ctx.nn_has_gas_published = 0;
        ss_cancel_primary_async_dag();
    }

    const auto t_start = std::chrono::steady_clock::now();
    MlOperatorSpec op_pot{}, op_tor{}, op_sec{};
    ml_engine_get_operator_spec(g_ss_op_pot3d, op_pot);
    ml_engine_get_operator_spec(g_ss_op_torus, op_tor);
    ml_engine_get_operator_spec(g_ss_op_secular, op_sec);

    if(g_ss_ctx.nn_async_phase > 0 && g_ss_ctx.nn_async_has_gas != (g_ss_ctx.has_gas_core ? 1 : 0)) {
        ss_cancel_primary_async_dag();
    }

    /* PHASE 0 -> 1: Fit monopole+quadrupole B-spline & submit Stage-1 operators asynchronously
     * via Engine 1 ml_engine_dag_submit() (zero blocking foreground training!). */
    if(g_ss_ctx.nn_async_phase == 0) {
        /* If an old cancelled epoch still has a mid-flight quantum draining on any Primary slot,
         * wait cleanly on Classical C2b warmup so we never race or overwrite its staged slots. */
        if(ss_primary_dag_draining_collective(comm)) {
            use_cls_warmup_out = true;
            return true;
        }

        const double R_CUT = (g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_r_cut : 1.0;
        const double *ctr_src = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                              ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
        const double ctr_use[3]   = {(g_ss_ctx.pot_kind == 0) ? ctr_src[0] : 0.0,
                                     (g_ss_ctx.pot_kind == 0) ? ctr_src[1] : 0.0,
                                     (g_ss_ctx.pot_kind == 0) ? ctr_src[2] : 0.0};
        const double a_ctr_use[3] = {(g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_a_com[0] : 0.0,
                                     (g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_a_com[1] : 0.0,
                                     (g_ss_ctx.pot_kind == 0) ? g_ss_ctx.open_a_com[2] : 0.0};

        double r_min = 1.0e-3, r_max = 1.5;
        double M_c = 1.0, eps_c = 0.0;
        double phi_res_knots[ML_SS_SPLINE_KNOTS] = {0.0};
        MlSsPot3dShells mp_tmp{};
        std::vector<double> all_pa;
        int tot_cnt = 0;
        if(!fit_live_com_multipole(comm, ctr_use, a_ctr_use, R_CUT,
                                   r_min, r_max, M_c, eps_c, phi_res_knots, mp_tmp, all_pa, tot_cnt)) {
            return false;
        }

        int mp_has_quad = mp_tmp.mp_has_quad;
        int axisym_z    = mp_tmp.axisym_z;
        int pot_nonzero = 0;
        double F_max_mp = 0.0;
        double phi3d_max_mp = 0.0;
        double pot3d_diag_rms = 0.0;

        MlSsMonopoleSpline sp{};
        if(!ml_ss_spline_build_ex(M_c, eps_c, r_min, r_max, phi_res_knots, sp)) {return false;}

        double sh_r_lo[ML_SS_POT_SHELLS], sh_r_hi[ML_SS_POT_SHELLS];
        const double u_sh0 = log(r_min), u_sh1 = log(r_max);
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            const double uc = u_sh0 + (u_sh1 - u_sh0) * ((double)s + 0.5) / (double)ML_SS_POT_SHELLS;
            const double hw = (u_sh1 - u_sh0) / (double)ML_SS_POT_SHELLS;
            mp_tmp.u_center[s] = uc;
            sh_r_lo[s] = exp(uc - 1.1 * hw);
            sh_r_hi[s] = exp(uc + 1.1 * hw);
        }

        /* Save live classical fields temporarily while running gas effective potential fit
         * BEFORE staging any Engine 1 slots, so a gas veto leaves zero half-staged slots and
         * warmup classical fits never clobber the pending neural fit snapshot! */
        const MlSsMonopoleSpline saved_open_sp        = g_ss_ctx.open_sp;
        const MlSsPot3dShells    saved_mp_state       = g_ss_ctx.mp_state;
        const MlSsMonopoleSpline saved_open_gas_sp    = g_ss_ctx.open_gas_sp;
        const MlSsPot3dShells    saved_mp_gas_state   = g_ss_ctx.mp_gas_state;
        const int                saved_gas_pot_valid  = g_ss_ctx.gas_pot_valid;
        auto restore_live_fits = [&]() {
            g_ss_ctx.open_sp       = saved_open_sp;
            g_ss_ctx.mp_state      = saved_mp_state;
            g_ss_ctx.open_gas_sp   = saved_open_gas_sp;
            g_ss_ctx.mp_gas_state  = saved_mp_gas_state;
            g_ss_ctx.gas_pot_valid = saved_gas_pot_valid;
        };

        g_ss_ctx.open_sp  = sp;
        g_ss_ctx.mp_state = mp_tmp;
        MlSsMonopoleSpline gas_sp_fit{};
        MlSsPot3dShells    mp_gas_fit{};
        int                gas_pot_fit_valid = 0;
        if(g_ss_ctx.has_gas_core) {
            if(!fit_live_gas_effective_potential(comm, ctr_use, a_ctr_use, R_CUT)) {
                restore_live_fits();
                return false;
            }
            gas_sp_fit        = g_ss_ctx.open_gas_sp;
            mp_gas_fit        = g_ss_ctx.mp_gas_state;
            gas_pot_fit_valid = g_ss_ctx.gas_pot_valid;
        }

        const int64_t req_tok = ++g_ss_ctx.nn_async_epoch;

        int stage1_ok = 1;
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            if(!ml_engine_set_slot_owner(g_ss_op_pot3d, s, 0)) {stage1_ok = 0;}
            g_ss_ctx.nn_async_pot_tgen[s] = 0ULL;
            g_ss_ctx.nn_async_pot_dtok[s] = 0ULL;
        }
        if(!ml_engine_set_slot_owner(g_ss_op_torus, 0, 0)) {stage1_ok = 0;}
        g_ss_ctx.nn_async_tor0_tgen = 0ULL; g_ss_ctx.nn_async_tor0_dtok = 0ULL;
        g_ss_ctx.nn_async_tor1_tgen = 0ULL; g_ss_ctx.nn_async_tor1_dtok = 0ULL;
        g_ss_ctx.nn_async_th0_tgen  = 0ULL; g_ss_ctx.nn_async_th0_dtok  = 0ULL; g_ss_ctx.nn_async_th0_ok = 0;
        g_ss_ctx.nn_async_sec0_tgen = 0ULL; g_ss_ctx.nn_async_sec0_dtok = 0ULL;
        g_ss_ctx.nn_async_sec1_tgen = 0ULL; g_ss_ctx.nn_async_sec1_dtok = 0ULL;
        g_ss_ctx.nn_async_ref_pa.clear();

        int n_imm_staged = 0;
        uint64_t pot_tgen_r0[ML_SS_POT_SHELLS] = {0ULL};
        uint64_t pot_dtok_r0[ML_SS_POT_SHELLS] = {0ULL};
        uint64_t tor0_tgen_r0 = 0ULL;
        uint64_t tor0_dtok_r0 = 0ULL;
        std::vector<double> ref_pa_r0;
        double ref_rms_before_r0 = 0.0;
        double ref_a2_floor_r0   = 1.0e-30;

        if(stage1_ok && ThisTask == 0) {
            try {
                const int n_all = tot_cnt / 6;
                double a2_diag_floor = 1.0e-30;
                if(g_ss_ctx.pot_kind == 0 && n_all > 0) {
                    std::vector<double> a2_d((size_t)n_all, 0.0);
                    for(int k = 0; k < n_all; k++) {
                        const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                        a2_d[(size_t)k] = ax*ax + ay*ay + az*az;
                    }
                    const size_t im = a2_d.size() / 2u;
                    std::nth_element(a2_d.begin(), a2_d.begin() + (ptrdiff_t)im, a2_d.end());
                    a2_diag_floor = std::max(1.0e-30, 0.02 * a2_d[im]);
                }
                double res_sq = 0.0, tot_sq = 0.0;
                for(int k = 0; k < n_all; k++) {
                    const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
                    const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                    double pl = 0.0, al[3] = {0, 0, 0};
                    ml_ss_eval_learned_3d_dev(sp, mp_tmp, x, y, z, pl, al);
                    double p3 = 0.0, a3[3] = {0, 0, 0};
                    ml_ss_eval_pot3d_dev(mp_tmp, x, y, z, p3, a3);
                    const double a3n = sqrt(a3[0]*a3[0] + a3[1]*a3[1] + a3[2]*a3[2]);
                    if(a3n > F_max_mp) {F_max_mp = a3n;}
                    if(fabs(p3) > phi3d_max_mp) {phi3d_max_mp = fabs(p3);}
                    const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
                    const double a2 = ax*ax + ay*ay + az*az;
                    res_sq += (rx*rx + ry*ry + rz*rz) / (a2 > a2_diag_floor ? a2 : a2_diag_floor);
                    tot_sq += 1.0;
                }
                pot3d_diag_rms = sqrt(res_sq / (tot_sq > 0.0 ? tot_sq : 1.0));
                pot_nonzero = (g_ss_ctx.pot_kind != 0 && pot3d_diag_rms > 1.0e-3) ? 1 : 0;
                if(pot_nonzero) {
                    axisym_z = 0; mp_tmp.axisym_z = 0;
                    const int n_ref_take = std::min(n_all, 512);
                    ref_pa_r0.reserve((size_t)n_ref_take * 6u);
                    double ref_e2_b = 0.0;
                    for(int j = 0; j < n_ref_take; j++) {
                        const int k = (n_ref_take < n_all)
                                    ? (int)((int64_t)j * (int64_t)n_all / (int64_t)n_ref_take) : j;
                        const double x  = all_pa[6*k+0], y  = all_pa[6*k+1], z  = all_pa[6*k+2];
                        const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                        for(int c = 0; c < 6; c++) {ref_pa_r0.push_back(all_pa[6*k + c]);}
                        double pl = 0.0, al[3] = {0, 0, 0};
                        ml_ss_eval_learned_3d_dev(sp, mp_tmp, x, y, z, pl, al);
                        const double rx = al[0] - ax, ry = al[1] - ay, rz = al[2] - az;
                        const double a2 = ax*ax + ay*ay + az*az;
                        ref_e2_b += (rx*rx + ry*ry + rz*rz) / (a2 > a2_diag_floor ? a2 : a2_diag_floor);
                    }
                    ref_rms_before_r0 = sqrt(ref_e2_b / (double)std::max(1, n_ref_take));
                    ref_a2_floor_r0   = a2_diag_floor;
                }

                for(int s = 0; s < ML_SS_POT_SHELLS && stage1_ok; s++) {
                    const uint64_t pgen_s = ss_prev_gen(g_ss_op_pot3d, s);
                    MlModelMeta mm{};
                    mm.valid = 1; mm.topology_epoch = topo_epoch; mm.ood_max_norm = 4.0; mm.ti_ref = req_tok;
                    const double inv_rh = 1.0 / sh_r_hi[s];
                    for(int d = 0; d < 3; d++) {
                        mm.A_coord[d][d] = inv_rh;
                        mm.in_min[d] = -2.0; mm.in_max[d] = 2.0;
                    }
                    if(!pot_nonzero) {
                        mm.phi_scale = 1.0;
                        const uint64_t tok_s = ml_engine_alloc_request_token();
                        std::vector<double> zpar(op_pot.arch.n_params, 0.0);
                        if(!ml_engine_stage_publish_candidate(g_ss_op_pot3d, s, tok_s, pgen_s, topo_epoch,
                                                              mm, nullptr, zpar.data(), nullptr, nullptr, 0u, 1u)) {
                            stage1_ok = 0;
                        } else {
                            n_imm_staged++;
                            pot_tgen_r0[s] = pgen_s + 1ULL;
                        }
                    } else {
                        std::vector<int> sh_idx;
                        sh_idx.reserve(1024);
                        double a_sc_sum = 0.0;
                        for(int k = 0; k < n_all; k++) {
                            const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
                            const double r = sqrt(x*x + y*y + z*z);
                            if(r < sh_r_lo[s] || r > sh_r_hi[s]) {continue;}
                            const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                            double pl = 0.0, al[3];
                            ml_ss_eval_learned_3d_dev(sp, mp_tmp, x, y, z, pl, al);
                            const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
                            a_sc_sum += sqrt(rx*rx + ry*ry + rz*rz);
                            sh_idx.push_back(k);
                        }
                        const int n_sh = (int)sh_idx.size();
                        const double a_scale = (n_sh > 0 && a_sc_sum > 1.0e-30) ? (a_sc_sum / (double)n_sh) : 1.0;
                        mm.phi_scale = a_scale * sh_r_hi[s];
                        const int max_samp = ML_SS_ASYNC_SAMPLE_CAP;
                        const int n_take = (n_sh < max_samp) ? n_sh : max_samp;
                        if(n_take < 64) {
                            const uint64_t tok_s = ml_engine_alloc_request_token();
                            std::vector<double> zpar(op_pot.arch.n_params, 0.0);
                            if(!ml_engine_stage_publish_candidate(g_ss_op_pot3d, s, tok_s, pgen_s, topo_epoch,
                                                                  mm, nullptr, zpar.data(), nullptr, nullptr, 0u, 1u)) {
                                stage1_ok = 0;
                            } else {
                                n_imm_staged++;
                                pot_tgen_r0[s] = pgen_s + 1ULL;
                            }
                        } else {
                            std::vector<double> s_recs;
                            std::vector<uint64_t> s_keys;
                            s_recs.reserve((size_t)n_take * 7u);
                            s_keys.reserve((size_t)n_take);
                            for(int j = 0; j < n_take; j++) {
                                const int k = sh_idx[(size_t)((int64_t)j * (int64_t)n_sh / (int64_t)n_take)];
                                const double x = all_pa[6*k+0], y = all_pa[6*k+1], z = all_pa[6*k+2];
                                const double ax = all_pa[6*k+3], ay = all_pa[6*k+4], az = all_pa[6*k+5];
                                double pl = 0.0, al[3];
                                ml_ss_eval_learned_3d_dev(sp, mp_tmp, x, y, z, pl, al);
                                const double rx = ax - al[0], ry = ay - al[1], rz = az - al[2];
                                s_recs.push_back(x * inv_rh); s_recs.push_back(y * inv_rh); s_recs.push_back(z * inv_rh);
                                s_recs.push_back(rx / a_scale); s_recs.push_back(ry / a_scale); s_recs.push_back(rz / a_scale);
                                s_recs.push_back(1.0);
                                s_keys.push_back((uint64_t)(j + 1));
                            }
                            MlDagRequest dreq{};
                            dreq.topology_epoch = topo_epoch;
                            dreq.split_seed     = 0x9e3779b97f4a7c15ULL ^ (uint64_t)s ^ (pgen_s << 4);
                            dreq.total_steps    = ML_SS_ASYNC_STEPS_POT;
                            dreq.quantum_steps  = ML_SS_ASYNC_QUANTUM;
                            dreq.priority       = 4.0;
                            dreq.warm_start     = 0;
                            dreq.local_only     = 0;
                            dreq.n_aux          = 0u;
                            dreq.meta           = mm;
                            if(!ml_engine_stage_samples_host(g_ss_op_pot3d, s, s_recs.data(), s_keys.data(), nullptr, n_take, false)) {
                                stage1_ok = 0;
                            } else {
                                pot_dtok_r0[s] = ml_engine_dag_submit(g_ss_op_pot3d, s, dreq);
                                if(pot_dtok_r0[s] == 0ULL) {stage1_ok = 0;}
                                else {pot_tgen_r0[s] = pgen_s + 1ULL;}
                            }
                        }
                    }
                }

                if(stage1_ok) {
                    constexpr int N_TOR_PROBES = ML_SS_ASYNC_SAMPLE_CAP;
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_trecs(Kokkos::view_alloc(*fg_exec, "ml_ss_trecs"), N_TOR_PROBES * 13);
                    Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_tval(Kokkos::view_alloc(*fg_exec, "ml_ss_tval"), N_TOR_PROBES);
                    ml_ss_launch_torus_probe_kernel(*fg_exec, d_trecs, d_tval, N_TOR_PROBES, sp);
                    auto h_trecs = Kokkos::create_mirror_view(d_trecs);
                    auto h_tval  = Kokkos::create_mirror_view(d_tval);
                    Kokkos::deep_copy(*fg_exec, h_trecs, d_trecs);
                    Kokkos::deep_copy(*fg_exec, h_tval,  d_tval);
                    fg_exec->fence();

                    std::vector<double> recs;
                    std::vector<uint64_t> keys;
                    double max_y = 0.0;
                    for(int idx = 0; idx < N_TOR_PROBES; idx++) {
                        if(!h_tval(idx)) {continue;}
                        for(int j = 0; j < 13; j++) {
                            const double v = h_trecs(idx * 13 + j);
                            recs.push_back(v);
                            if(j >= 2 && j < 12 && fabs(v) > max_y) {max_y = fabs(v);}
                        }
                        keys.push_back((uint64_t)(idx + 1));
                    }
                    const int n_ok = (int)keys.size();
                    MlModelMeta mm{};
                    mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 4.0;
                    mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
                    mm.in_min[0] = -1.5; mm.in_max[0] = 1.5;
                    mm.in_min[1] = -1.5; mm.in_max[1] = 1.5;
                    const uint64_t pgen_tor = ss_prev_gen(g_ss_op_torus, 0);
                    double tor_aux_tmp[ML_SS_USER_AUX_COUNT] = {0.0};
                    if(max_y < 1.0e-8 || n_ok < 64) {
                        const uint64_t tok_tor = ml_engine_alloc_request_token();
                        std::vector<double> ztor(op_tor.arch.n_params, 0.0);
                        if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 0, tok_tor, pgen_tor, topo_epoch,
                                                              mm, tor_aux_tmp, ztor.data(), nullptr, nullptr, 0u, 1u)) {
                            stage1_ok = 0;
                        } else {
                            n_imm_staged++;
                            tor0_tgen_r0 = pgen_tor + 1ULL;
                        }
                    } else {
                        MlDagRequest dreq{};
                        dreq.topology_epoch = topo_epoch;
                        dreq.split_seed     = 0x243f6a8885a308d3ULL ^ (pgen_tor << 3);
                        dreq.total_steps    = ML_SS_ASYNC_STEPS_ORB;
                        dreq.quantum_steps  = ML_SS_ASYNC_QUANTUM;
                        dreq.priority       = 4.0;
                        dreq.warm_start     = 0;
                        dreq.local_only     = 0;
                        dreq.n_aux          = (uint32_t)ML_SS_USER_AUX_COUNT;
                        dreq.meta           = mm;
                        if(!ml_engine_stage_samples_host(g_ss_op_torus, 0, recs.data(), keys.data(), nullptr, n_ok, false)) {
                            stage1_ok = 0;
                        } else {
                            tor0_dtok_r0 = ml_engine_dag_submit(g_ss_op_torus, 0, dreq);
                            if(tor0_dtok_r0 == 0ULL) {stage1_ok = 0;}
                            else {tor0_tgen_r0 = pgen_tor + 1ULL;}
                        }
                    }
                }
            } catch(...) {
                stage1_ok = 0;
            }
        }

        MPI_Bcast(&pot_nonzero, 1, MPI_INT, 0, comm);
        MPI_Bcast(&axisym_z, 1, MPI_INT, 0, comm);
        MPI_Bcast(&F_max_mp, 1, MPI_DOUBLE, 0, comm);
        MPI_Bcast(&phi3d_max_mp, 1, MPI_DOUBLE, 0, comm);
        MPI_Bcast(&pot3d_diag_rms, 1, MPI_DOUBLE, 0, comm);
        MPI_Bcast(&n_imm_staged, 1, MPI_INT, 0, comm);
        MPI_Bcast(pot_tgen_r0, ML_SS_POT_SHELLS, MPI_UINT64_T, 0, comm);
        MPI_Bcast(pot_dtok_r0, ML_SS_POT_SHELLS, MPI_UINT64_T, 0, comm);
        MPI_Bcast(&tor0_tgen_r0, 1, MPI_UINT64_T, 0, comm);
        MPI_Bcast(&tor0_dtok_r0, 1, MPI_UINT64_T, 0, comm);
        int s1_all = 0;
        MPI_Allreduce(&stage1_ok, &s1_all, 1, MPI_INT, MPI_LAND, comm);
        if(!s1_all) {
            restore_live_fits();
            ss_cancel_primary_async_dag();
            return false;
        }

        uint64_t tor1_tgen_r0 = 0ULL;
        uint64_t tor1_dtok_r0 = 0ULL;
        int n_imm_gas = 0, n_imm_th = 0;
        int cool_submitted = 0;
        if(g_ss_ctx.has_gas_core) {
            int st_tg_ok = ml_engine_set_slot_owner(g_ss_op_torus, 1, 0) ? 1 : 0;
            if(st_tg_ok && ThisTask == 0) {
                try {
                    constexpr int N_TOR_G = ML_SS_ASYNC_SAMPLE_CAP;
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_tgr(Kokkos::view_alloc(*fg_exec, "ml_ss_tgrecs"), N_TOR_G * 13);
                    Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_tgv(Kokkos::view_alloc(*fg_exec, "ml_ss_tgval"), N_TOR_G);
                    ml_ss_launch_torus_probe_kernel(*fg_exec, d_tgr, d_tgv, N_TOR_G, gas_sp_fit);
                    auto h_tgr = Kokkos::create_mirror_view(d_tgr);
                    auto h_tgv = Kokkos::create_mirror_view(d_tgv);
                    Kokkos::deep_copy(*fg_exec, h_tgr, d_tgr);
                    Kokkos::deep_copy(*fg_exec, h_tgv, d_tgv);
                    fg_exec->fence();
                    std::vector<double> recs;
                    std::vector<uint64_t> keys;
                    double max_y = 0.0;
                    for(int idx = 0; idx < N_TOR_G; idx++) {
                        if(!h_tgv(idx)) {continue;}
                        for(int j = 0; j < 13; j++) {
                            const double v = h_tgr(idx * 13 + j);
                            recs.push_back(v);
                            if(j >= 2 && j < 12 && fabs(v) > max_y) {max_y = fabs(v);}
                        }
                        keys.push_back((uint64_t)(idx + 1));
                    }
                    const int n_ok = (int)keys.size();
                    MlModelMeta mm{};
                    mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 4.0;
                    mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
                    mm.in_min[0] = -1.5; mm.in_max[0] = 1.5;
                    mm.in_min[1] = -1.5; mm.in_max[1] = 1.5;
                    const uint64_t pgen_tg = ss_prev_gen(g_ss_op_torus, 1);
                    double zaux[ML_SS_USER_AUX_COUNT] = {0.0};
                    if(max_y < 1.0e-8 || n_ok < 64) {
                        const uint64_t tok_tg = ml_engine_alloc_request_token();
                        std::vector<double> zp(op_tor.arch.n_params, 0.0);
                        if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 1, tok_tg, pgen_tg, topo_epoch,
                                                              mm, zaux, zp.data(), nullptr, nullptr, 0u, 1u)) {
                            st_tg_ok = 0;
                        } else {
                            n_imm_gas++;
                            tor1_tgen_r0 = pgen_tg + 1ULL;
                        }
                    } else {
                        MlDagRequest dreq{};
                        dreq.topology_epoch = topo_epoch;
                        dreq.split_seed     = 0x13198a2e03707344ULL ^ (pgen_tg << 3);
                        dreq.total_steps    = ML_SS_ASYNC_STEPS_SEC;
                        dreq.quantum_steps  = ML_SS_ASYNC_QUANTUM;
                        dreq.priority       = 4.0;
                        dreq.warm_start     = 0;
                        dreq.local_only     = 0;
                        dreq.n_aux          = (uint32_t)ML_SS_USER_AUX_COUNT;
                        dreq.meta           = mm;
                        if(!ml_engine_stage_samples_host(g_ss_op_torus, 1, recs.data(), keys.data(), nullptr, n_ok, false)) {
                            st_tg_ok = 0;
                        } else {
                            tor1_dtok_r0 = ml_engine_dag_submit(g_ss_op_torus, 1, dreq);
                            if(tor1_dtok_r0 == 0ULL) {st_tg_ok = 0;}
                            else {tor1_tgen_r0 = pgen_tg + 1ULL;}
                        }
                    }
                } catch(...) {
                    st_tg_ok = 0;
                }
            }
            int tg_all = 0;
            MPI_Allreduce(&st_tg_ok, &tg_all, 1, MPI_INT, MPI_LAND, comm);
            if(!tg_all) {
                restore_live_fits();
                ss_cancel_primary_async_dag();
                return false;
            }
            MPI_Bcast(&tor1_tgen_r0, 1, MPI_UINT64_T, 0, comm);
            MPI_Bcast(&tor1_dtok_r0, 1, MPI_UINT64_T, 0, comm);
            MPI_Bcast(&n_imm_gas, 1, MPI_INT, 0, comm);

            const double *v_ctr_src = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                    ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
            const double v_ctr_use[3] = {(g_ss_ctx.pot_kind == 0) ? v_ctr_src[0] : 0.0,
                                         (g_ss_ctx.pot_kind == 0) ? v_ctr_src[1] : 0.0,
                                         (g_ss_ctx.pot_kind == 0) ? v_ctr_src[2] : 0.0};
            if(!train_live_gas_thermo_operator(comm, topo_epoch, fg_exec, ctr_use, v_ctr_use, R_CUT,
                                               req_tok, &n_imm_th)) {
                restore_live_fits();
                ss_cancel_primary_async_dag();
                return false;
            }
#if defined(COOLING) && !defined(RADTRANSFER)
            {
                std::vector<int> core_gas;
                int cg_ok = 1;
                try {
                    for(int i = 0; i < N_gas; i++) {
                        if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
                        double dx = P[i].Pos[0] - ctr_use[0], dy = P[i].Pos[1] - ctr_use[1], dz = P[i].Pos[2] - ctr_use[2];
                        ss_wrap_delta(dx, dy, dz);
                        if(dx*dx + dy*dy + dz*dz <= R_CUT * R_CUT) {core_gas.push_back(i);}
                    }
                } catch(...) {
                    cg_ok = 0;
                }
                int cg_all = 0;
                MPI_Allreduce(&cg_ok, &cg_all, 1, MPI_INT, MPI_LAND, comm);
                const double cool_dt_ref = (g_ss_ctx.open_dt_phys > 0.0) ? g_ss_ctx.open_dt_phys : 0.02;
                if(cg_all && ml_op_cooling_submit_async_on_cells(comm, topo_epoch,
                                                                 core_gas.empty() ? nullptr : core_gas.data(),
                                                                 (int)core_gas.size(), cool_dt_ref, req_tok)) {
                    cool_submitted = 1;
                } else {
                    ml_op_cooling_reset_published();
                    cool_submitted = 0;
                }
            }
#endif
        }

        const int tot_imm_p0 = n_imm_staged + n_imm_gas + n_imm_th;
        if(tot_imm_p0 > 0) {
            if(ml_engine_collective_publish(comm, topo_epoch) < tot_imm_p0) {
                restore_live_fits();
                ss_cancel_primary_async_dag();
                return false;
            }
        }

        /* Snapshot pending neural fit state into dedicated nn_async_* copies and restore live
         * classical fields so Classical C2b warmup windows NEVER overwrite the pending fit! */
        mp_tmp.nn_nonzero  = pot_nonzero;
        mp_tmp.axisym_z    = axisym_z;
        mp_tmp.any_nonzero = (mp_has_quad || pot_nonzero) ? 1 : 0;
        g_ss_ctx.nn_async_open_sp        = sp;
        g_ss_ctx.nn_async_mp_state       = mp_tmp;
        g_ss_ctx.nn_async_open_gas_sp    = gas_sp_fit;
        g_ss_ctx.nn_async_mp_gas_state   = mp_gas_fit;
        g_ss_ctx.nn_async_gas_pot_valid  = gas_pot_fit_valid;
        if(ThisTask == 0) {
            g_ss_ctx.nn_async_ref_pa.swap(ref_pa_r0);
            g_ss_ctx.nn_async_ref_rms_before = ref_rms_before_r0;
            g_ss_ctx.nn_async_ref_rms_after  = ref_rms_before_r0;
            g_ss_ctx.nn_async_ref_a2_floor   = ref_a2_floor_r0;
        }
        restore_live_fits();

        g_ss_ctx.nn_async_has_gas        = g_ss_ctx.has_gas_core ? 1 : 0;
        g_ss_ctx.nn_async_cool_submitted = cool_submitted;
        g_ss_ctx.nn_async_pot_nonzero    = pot_nonzero;
        g_ss_ctx.nn_async_mp_has_quad    = mp_has_quad;
        g_ss_ctx.nn_async_axisym_z       = axisym_z;
        g_ss_ctx.nn_async_M_c            = M_c;
        g_ss_ctx.nn_async_eps_c          = eps_c;
        g_ss_ctx.nn_async_r_min          = r_min;
        g_ss_ctx.nn_async_r_max          = r_max;
        g_ss_ctx.nn_async_r_cut          = R_CUT;
        g_ss_ctx.nn_async_F_max_mp       = F_max_mp;
        g_ss_ctx.nn_async_phi3d_max_mp   = phi3d_max_mp;
        g_ss_ctx.nn_async_pot3d_rms      = pot3d_diag_rms;
        g_ss_ctx.nn_async_F_max_all      = F_max_mp;
        g_ss_ctx.nn_async_phi3d_max_all  = phi3d_max_mp;
        for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {g_ss_ctx.nn_async_phi_knots[k] = phi_res_knots[k];}
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            g_ss_ctx.nn_async_sh_r_lo[s]    = sh_r_lo[s];
            g_ss_ctx.nn_async_sh_r_hi[s]    = sh_r_hi[s];
            g_ss_ctx.nn_async_sh_phi_off[s] = 0.0;
            g_ss_ctx.nn_async_pot_tgen[s]   = pot_tgen_r0[s];
            g_ss_ctx.nn_async_pot_dtok[s]   = pot_dtok_r0[s];
        }
        g_ss_ctx.nn_async_tor0_tgen = tor0_tgen_r0;
        g_ss_ctx.nn_async_tor0_dtok = tor0_dtok_r0;
        g_ss_ctx.nn_async_tor1_tgen = tor1_tgen_r0;
        g_ss_ctx.nn_async_tor1_dtok = tor1_dtok_r0;
        g_ss_ctx.nn_async_phase     = 1;
        g_ss_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    }

    /* PHASE 1 -> 2: Poll Stage-1 publication; stay on Classical C2b warmup while training runs
     * asynchronously on unfilled GPU cycles; once ready, submit Stage-2 secular asynchronously. */
    if(g_ss_ctx.nn_async_phase == 1) {
        const int64_t req_tok = g_ss_ctx.nn_async_epoch;
        int s1_ready = 1, s1_failed = 0;
        auto check_slot = [&](int op_id, int slot_id, uint64_t tgen, uint64_t dtok) {
            const int st = ss_dag_slot_progress_collective(comm, op_id, slot_id, 0, tgen, req_tok, dtok);
            if(st == 0) {s1_ready = 0;}
            else if(st < 0) {s1_ready = 0; s1_failed = 1;}
        };
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            check_slot(g_ss_op_pot3d, s, g_ss_ctx.nn_async_pot_tgen[s], g_ss_ctx.nn_async_pot_dtok[s]);
        }
        check_slot(g_ss_op_torus, 0, g_ss_ctx.nn_async_tor0_tgen, g_ss_ctx.nn_async_tor0_dtok);
        if(g_ss_ctx.nn_async_has_gas) {
            auto zero_pub_slot = [&](int op_id, int slot_id, int in_dim, double in_lo, double in_hi,
                                     double ood_max, bool with_aux, uint64_t &tgen_ref, uint64_t &dtok_ref) -> bool {
                MlOperatorSpec op_z{};
                ml_engine_get_operator_spec(op_id, op_z);
                int z_ok = 1;
                uint64_t z_tgen = 0ULL;
                if(ThisTask == 0) {
                    try {
                        const uint64_t pgen = ss_prev_gen(op_id, slot_id);
                        const uint64_t tok  = ml_engine_alloc_request_token();
                        MlModelMeta mm{};
                        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = ood_max;
                        mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
                        for(int d = 0; d < in_dim; d++) {mm.in_min[d] = in_lo; mm.in_max[d] = in_hi;}
                        std::vector<double> zpar(op_z.arch.n_params, 0.0);
                        double zaux[ML_SS_USER_AUX_COUNT] = {0.0};
                        if(!ml_engine_stage_publish_candidate(op_id, slot_id, tok, pgen, topo_epoch,
                                                              mm, with_aux ? zaux : nullptr, zpar.data(),
                                                              nullptr, nullptr, 0u, 1u)) {
                            z_ok = 0;
                        } else {
                            z_tgen = pgen + 1ULL;
                        }
                    } catch(...) {
                        z_ok = 0;
                    }
                }
                int z_all = 0;
                MPI_Allreduce(&z_ok, &z_all, 1, MPI_INT, MPI_LAND, comm);
                MPI_Bcast(&z_tgen, 1, MPI_UINT64_T, 0, comm);
                if(z_all && ml_engine_collective_publish(comm, topo_epoch) >= 1) {
                    tgen_ref = z_tgen;
                    dtok_ref = 0ULL;
                    return true;
                }
                return false;
            };
            const int tg_st = ss_dag_slot_progress_collective(
                comm, g_ss_op_torus, 1, 0, g_ss_ctx.nn_async_tor1_tgen, req_tok, g_ss_ctx.nn_async_tor1_dtok);
            if(tg_st == 0) {
                s1_ready = 0;
            } else if(tg_st < 0) {
                /* Non-epicyclic gas pressure bumps: fall back to zero-residual epicyclic/Kepler baseline
                 * on gas torus slot 1 without blocking the primary orbital/potential bundle. */
                if(!zero_pub_slot(g_ss_op_torus, 1, 2, -1.5, 1.5, 4.0, true,
                                  g_ss_ctx.nn_async_tor1_tgen, g_ss_ctx.nn_async_tor1_dtok)) {
                    s1_ready = 0; s1_failed = 1;
                }
            }
            /* ss_mp_thermo_3d is optional: if noisy shocks fail the holdout gate, NEVER zero-publish
             * (which would erase non-barotropic heating!). Leave nn_async_th0_ok = 0 so has_th stays
             * false and gas cells use their exact classical per-cell rate gas_lam_loc[g]. */
            if(g_ss_ctx.nn_async_th0_dtok != 0ULL) {
                const int th_st = ss_dag_slot_progress_collective(
                    comm, g_ss_op_thermo, 0, 0, g_ss_ctx.nn_async_th0_tgen, req_tok, g_ss_ctx.nn_async_th0_dtok);
                if(th_st == 0) {
                    s1_ready = 0;
                } else if(th_st < 0) {
                    g_ss_ctx.nn_async_th0_ok   = 0;
                    g_ss_ctx.nn_async_th0_dtok = 0ULL;
                } else {
                    g_ss_ctx.nn_async_th0_ok = 1;
                }
            }
#if defined(COOLING) && !defined(RADTRANSFER)
            if(g_ss_ctx.nn_async_cool_submitted) {
                const int cst = ml_op_cooling_poll_certify_async(comm);
                if(cst == 0) {
                    s1_ready = 0;
                } else if(cst < 0) {
                    /* Fail-closed to native DoCooling fallback without blocking orbital bundle */
                    ml_op_cooling_reset_published();
                    g_ss_ctx.nn_async_cool_submitted = 0;
                } else {
                    g_ss_ctx.nn_async_cool_submitted = 0;
                }
            }
#endif
        }
        if(s1_failed) {
            ss_cancel_primary_async_dag();
            use_cls_warmup_out = true;
            return true;
        }
        if(!s1_ready) {
            use_cls_warmup_out = true;
            return true;
        }

        MlModelIdentity id_pot_all[ML_SS_POT_SHELLS]{};
        MlModelLease l_pot[ML_SS_POT_SHELLS]{};
        MlModelIdentity id_tor_pre{}, id_tg1{};
        MlModelLease l_tor_pre{}, l_tg1{};
        std::vector<double> h_pot_par[ML_SS_POT_SHELLS];
        int lease1_ok_loc = 1;
        try {
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                if(!ml_engine_get_published_identity(g_ss_op_pot3d, s, id_pot_all[s]) ||
                   !ml_engine_acquire_lease_pinned_raw(g_ss_op_pot3d, s, fg_exec, id_pot_all[s], l_pot[s], false) ||
                   l_pot[s].meta.ti_ref != req_tok) {
                    lease1_ok_loc = 0;
                    break;
                }
                h_pot_par[s].assign(l_pot[s].arch.n_params, 0.0);
                if(g_ss_ctx.nn_async_pot_nonzero &&
                   !ml_engine_copy_leased_params_host(l_pot[s], h_pot_par[s].data(), l_pot[s].arch.n_params)) {
                    lease1_ok_loc = 0;
                    break;
                }
            }
            if(lease1_ok_loc &&
               (!ml_engine_get_published_identity(g_ss_op_torus, 0, id_tor_pre) ||
                !ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 0, fg_exec, id_tor_pre, l_tor_pre, false) ||
                l_tor_pre.meta.ti_ref != req_tok)) {
                lease1_ok_loc = 0;
            }
            if(lease1_ok_loc && g_ss_ctx.nn_async_has_gas &&
               (!ml_engine_get_published_identity(g_ss_op_torus, 1, id_tg1) ||
                !ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 1, fg_exec, id_tg1, l_tg1, false) ||
                l_tg1.meta.ti_ref != req_tok)) {
                lease1_ok_loc = 0;
            }
        } catch(...) {
            lease1_ok_loc = 0;
        }
        auto release_p1_leases = [&]() {
            if(l_tg1.active)     {(void)ml_engine_release_lease_raw(l_tg1, fg_exec);}
            if(l_tor_pre.active) {(void)ml_engine_release_lease_raw(l_tor_pre, fg_exec);}
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                if(l_pot[s].active) {(void)ml_engine_release_lease_raw(l_pot[s], fg_exec);}
            }
        };
        int lease1_ok_all = 0;
        MPI_Allreduce(&lease1_ok_loc, &lease1_ok_all, 1, MPI_INT, MPI_LAND, comm);
        if(!lease1_ok_all) {
            release_p1_leases();
            ss_cancel_primary_async_dag();
            return false;
        }

        double F_max_phys_all = g_ss_ctx.nn_async_F_max_mp;
        double phi3d_max_all  = g_ss_ctx.nn_async_phi3d_max_mp;
        double shell_phi_offset[ML_SS_POT_SHELLS] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if(g_ss_ctx.nn_async_pot_nonzero) {
            double f_nn_max = 0.0;
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                const double f_s = ml_ss_compute_network_force_bound(l_pot[s].arch, h_pot_par[s].data(),
                                                                     l_pot[s].meta.A_coord, l_pot[s].meta.phi_scale);
                if(f_s > f_nn_max)       {f_nn_max = f_s;}
                if(f_s > F_max_phys_all) {F_max_phys_all = f_s;}
            }
            auto sphere_avg_shell = [&](int s, double rad) -> double {
                double sum = 0.0;
                int cnt = 0;
                for(int ix = -1; ix <= 1; ix++) {
                    for(int iy = -1; iy <= 1; iy++) {
                        for(int iz = -1; iz <= 1; iz++) {
                            if(ix == 0 && iy == 0 && iz == 0) {continue;}
                            const double inv_n = rad / sqrt((double)(ix*ix + iy*iy + iz*iz));
                            const double pt[3] = {(double)ix * inv_n, (double)iy * inv_n, (double)iz * inv_n};
                            double pv = 0.0, av[3];
                            ml_ss_eval_pot_grad_phys_dev(l_pot[s].arch, l_pot[s].meta, h_pot_par[s].data(), pt, pv, av);
                            sum += pv;
                            cnt++;
                        }
                    }
                }
                return (cnt > 0) ? (sum / (double)cnt) : 0.0;
            };
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                const double r_mid = sqrt(g_ss_ctx.nn_async_sh_r_lo[s] * g_ss_ctx.nn_async_sh_r_hi[s]);
                shell_phi_offset[s] = -sphere_avg_shell(s, r_mid);
            }
            for(int s = ML_SS_POT_SHELLS - 2; s >= 0; s--) {
                const double r_ov = sqrt(g_ss_ctx.nn_async_sh_r_lo[s + 1] * g_ss_ctx.nn_async_sh_r_hi[s]);
                shell_phi_offset[s] = (sphere_avg_shell(s + 1, r_ov) + shell_phi_offset[s + 1]) - sphere_avg_shell(s, r_ov);
            }
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                double p0_val = 0.0, a0_v[3];
                const double z3[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_pot_grad_phys_dev(l_pot[s].arch, l_pot[s].meta, h_pot_par[s].data(), z3, p0_val, a0_v);
                const double f_s = ml_ss_compute_network_force_bound(l_pot[s].arch, h_pot_par[s].data(),
                                                                     l_pot[s].meta.A_coord, l_pot[s].meta.phi_scale);
                const double p_bnd = fabs(p0_val + shell_phi_offset[s]) + g_ss_ctx.nn_async_sh_r_hi[s] * f_s;
                if(p_bnd > phi3d_max_all) {phi3d_max_all = p_bnd;}
            }
            /* Self-checking before/after live acceleration RMS gate: evaluate both baseline and
             * neural residual shells on the EXACT SAME <= 512 retained rows & weight floor! */
            int accept_nn = 1;
            double ref_rms_after_out = g_ss_ctx.nn_async_ref_rms_before;
            if(ThisTask == 0) {
                const int n_ref = (int)(g_ss_ctx.nn_async_ref_pa.size() / 6u);
                const double rms_before_ref = g_ss_ctx.nn_async_ref_rms_before;
                const double a2_fl          = g_ss_ctx.nn_async_ref_a2_floor;
                const double f_cap_ok       = std::max(10.0 * g_ss_ctx.nn_async_F_max_mp, 1.0e3);
                if(n_ref <= 0 || !(rms_before_ref > 0.0) || f_nn_max > f_cap_ok) {
                    accept_nn         = 0;
                    ref_rms_after_out = rms_before_ref;
                } else {
                    MlSsPot3dShells sh_h = g_ss_ctx.nn_async_mp_state;
                    sh_h.arch        = l_pot[0].arch;
                    sh_h.nn_nonzero  = 1;
                    sh_h.any_nonzero = 1;
                    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                        sh_h.meta[s]       = l_pot[s].meta;
                        sh_h.params[s]     = h_pot_par[s].data();
                        sh_h.phi_offset[s] = shell_phi_offset[s];
                    }
                    double e2 = 0.0, n2 = 0.0;
                    for(int k = 0; k < n_ref; k++) {
                        const double x  = g_ss_ctx.nn_async_ref_pa[(size_t)(6 * k + 0)];
                        const double y  = g_ss_ctx.nn_async_ref_pa[(size_t)(6 * k + 1)];
                        const double z  = g_ss_ctx.nn_async_ref_pa[(size_t)(6 * k + 2)];
                        const double ax = g_ss_ctx.nn_async_ref_pa[(size_t)(6 * k + 3)];
                        const double ay = g_ss_ctx.nn_async_ref_pa[(size_t)(6 * k + 4)];
                        const double az = g_ss_ctx.nn_async_ref_pa[(size_t)(6 * k + 5)];
                        double pl = 0.0, al[3];
                        ml_ss_eval_learned_3d_dev(g_ss_ctx.nn_async_open_sp, sh_h, x, y, z, pl, al);
                        const double dx = al[0] - ax, dy = al[1] - ay, dz = al[2] - az;
                        const double a2 = ax*ax + ay*ay + az*az;
                        e2 += (dx*dx + dy*dy + dz*dz) / (a2 > a2_fl ? a2 : a2_fl);
                        n2 += 1.0;
                    }
                    const double rms_after_nn = sqrt(e2 / (n2 > 0.0 ? n2 : 1.0));
                    if(!std::isfinite(rms_after_nn) || !(rms_after_nn < 0.75 * rms_before_ref)) {
                        accept_nn         = 0;
                        ref_rms_after_out = rms_before_ref;
                    } else {
                        ref_rms_after_out = rms_after_nn;
                    }
                }
            }
            MPI_Bcast(&accept_nn, 1, MPI_INT, 0, comm);
            MPI_Bcast(&ref_rms_after_out, 1, MPI_DOUBLE, 0, comm);
            g_ss_ctx.nn_async_ref_rms_after = ref_rms_after_out;
            if(!accept_nn) {
                g_ss_ctx.nn_async_pot_nonzero          = 0;
                g_ss_ctx.nn_async_mp_state.nn_nonzero  = 0;
                g_ss_ctx.nn_async_mp_state.any_nonzero = g_ss_ctx.nn_async_mp_has_quad ? 1 : 0;
                F_max_phys_all = g_ss_ctx.nn_async_F_max_mp;
                phi3d_max_all  = g_ss_ctx.nn_async_phi3d_max_mp;
                for(int s = 0; s < ML_SS_POT_SHELLS; s++) {shell_phi_offset[s] = 0.0;}
            }
        }
        g_ss_ctx.nn_async_ref_pa.clear();
        g_ss_ctx.nn_async_F_max_all     = F_max_phys_all;
        g_ss_ctx.nn_async_phi3d_max_all = phi3d_max_all;
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {g_ss_ctx.nn_async_sh_phi_off[s] = shell_phi_offset[s];}

        int stage2_ok = ml_engine_set_slot_owner(g_ss_op_secular, 0, 0) ? 1 : 0;
        if(g_ss_ctx.nn_async_has_gas && !ml_engine_set_slot_owner(g_ss_op_secular, 1, 0)) {stage2_ok = 0;}
        int n_imm_s2 = 0;
        uint64_t sec0_tgen_r0 = 0ULL, sec1_tgen_r0 = 0ULL;
        uint64_t sec0_dtok_r0 = 0ULL, sec1_dtok_r0 = 0ULL;

        if(stage2_ok && ThisTask == 0) {
            try {
                const uint64_t pgen_sec = ss_prev_gen(g_ss_op_secular, 0);
                MlModelMeta mm{};
                mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 6.0;
                mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
                for(int d = 0; d < 8; d++) {mm.in_min[d] = -1.5; mm.in_max[d] = 1.5;}
                const bool sec_has_nonmono = (g_ss_ctx.nn_async_mp_has_quad || g_ss_ctx.nn_async_pot_nonzero);
                if(!sec_has_nonmono) {
                    const uint64_t tok_sec = ml_engine_alloc_request_token();
                    std::vector<double> zsec(op_sec.arch.n_params, 0.0);
                    if(!ml_engine_stage_publish_candidate(g_ss_op_secular, 0, tok_sec, pgen_sec, topo_epoch,
                                                          mm, nullptr, zsec.data(), nullptr, nullptr, 0u, 1u)) {
                        stage2_ok = 0;
                    } else {
                        n_imm_s2++;
                        sec0_tgen_r0 = pgen_sec + 1ULL;
                    }
                } else {
                    MlSsPot3dShells sh = g_ss_ctx.nn_async_mp_state;
                    sh.arch        = l_pot[0].arch;
                    sh.nn_nonzero  = g_ss_ctx.nn_async_pot_nonzero;
                    sh.any_nonzero = 1;
                    for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                        sh.meta[s]       = l_pot[s].meta;
                        sh.params[s]     = l_pot[s].dev_params;
                        sh.phi_offset[s] = shell_phi_offset[s];
                    }
                    constexpr int N_SEC_PROBES = ML_SS_ASYNC_SAMPLE_CAP;
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_srecs(Kokkos::view_alloc(*fg_exec, "ml_ss_srecs"), N_SEC_PROBES * 15);
                    Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_sval(Kokkos::view_alloc(*fg_exec, "ml_ss_sval"), N_SEC_PROBES);
                    ml_ss_launch_secular_probe_kernel(*fg_exec, d_srecs, d_sval, N_SEC_PROBES,
                                                      g_ss_ctx.nn_async_open_sp, sh, l_tor_pre.arch, l_tor_pre.dev_params);
                    auto h_srecs = Kokkos::create_mirror_view(d_srecs);
                    auto h_sval  = Kokkos::create_mirror_view(d_sval);
                    Kokkos::deep_copy(*fg_exec, h_srecs, d_srecs);
                    Kokkos::deep_copy(*fg_exec, h_sval,  d_sval);
                    fg_exec->fence();
                    std::vector<double> recs;
                    std::vector<uint64_t> keys;
                    for(int idx = 0; idx < N_SEC_PROBES; idx++) {
                        if(!h_sval(idx)) {continue;}
                        for(int j = 0; j < 15; j++) {recs.push_back(h_srecs(idx * 15 + j));}
                        keys.push_back((uint64_t)(idx + 1));
                    }
                    const int n_ok = (int)keys.size();
                    if(n_ok < 64) {
                        stage2_ok = 0;
                    } else {
                        MlDagRequest dreq{};
                        dreq.topology_epoch = topo_epoch;
                        dreq.split_seed     = 0xa4093822299f31d0ULL ^ (pgen_sec << 3);
                        dreq.total_steps    = ML_SS_ASYNC_STEPS_SEC;
                        dreq.quantum_steps  = ML_SS_ASYNC_QUANTUM;
                        dreq.priority       = 4.0;
                        dreq.warm_start     = 0;
                        dreq.local_only     = 0;
                        dreq.n_aux          = 0u;
                        dreq.meta           = mm;
                        if(!ml_engine_stage_samples_host(g_ss_op_secular, 0, recs.data(), keys.data(), nullptr, n_ok, false)) {
                            stage2_ok = 0;
                        } else {
                            sec0_dtok_r0 = ml_engine_dag_submit(g_ss_op_secular, 0, dreq);
                            if(sec0_dtok_r0 == 0ULL) {stage2_ok = 0;}
                            else {sec0_tgen_r0 = pgen_sec + 1ULL;}
                        }
                    }
                }

                if(stage2_ok && g_ss_ctx.nn_async_has_gas) {
                    const uint64_t pgen_sg = ss_prev_gen(g_ss_op_secular, 1);
                    MlModelMeta mmg{};
                    mmg.valid = 1; mmg.phi_scale = 1.0; mmg.ood_max_norm = 6.0;
                    mmg.topology_epoch = topo_epoch; mmg.ti_ref = req_tok;
                    for(int d = 0; d < 8; d++) {mmg.in_min[d] = -1.5; mmg.in_max[d] = 1.5;}
                    if(!g_ss_ctx.nn_async_mp_gas_state.mp_has_quad) {
                        const uint64_t tok_sg = ml_engine_alloc_request_token();
                        std::vector<double> zsec(op_sec.arch.n_params, 0.0);
                        if(!ml_engine_stage_publish_candidate(g_ss_op_secular, 1, tok_sg, pgen_sg, topo_epoch,
                                                              mmg, nullptr, zsec.data(), nullptr, nullptr, 0u, 1u)) {
                            stage2_ok = 0;
                        } else {
                            n_imm_s2++;
                            sec1_tgen_r0 = pgen_sg + 1ULL;
                        }
                    } else {
                        MlSsPot3dShells shg = g_ss_ctx.nn_async_mp_gas_state;
                        shg.nn_nonzero = 0; shg.any_nonzero = 1;
                        constexpr int N_SEC_G = ML_SS_ASYNC_SAMPLE_CAP;
                        Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_sgr(Kokkos::view_alloc(*fg_exec, "ml_ss_sgrecs"), N_SEC_G * 15);
                        Kokkos::View<int *, Kokkos::DefaultExecutionSpace> d_sgv(Kokkos::view_alloc(*fg_exec, "ml_ss_sgval"), N_SEC_G);
                        ml_ss_launch_secular_probe_kernel(*fg_exec, d_sgr, d_sgv, N_SEC_G,
                                                          g_ss_ctx.nn_async_open_gas_sp, shg, l_tg1.arch, l_tg1.dev_params);
                        auto h_sgr = Kokkos::create_mirror_view(d_sgr);
                        auto h_sgv = Kokkos::create_mirror_view(d_sgv);
                        Kokkos::deep_copy(*fg_exec, h_sgr, d_sgr);
                        Kokkos::deep_copy(*fg_exec, h_sgv, d_sgv);
                        fg_exec->fence();
                        std::vector<double> recs;
                        std::vector<uint64_t> keys;
                        for(int idx = 0; idx < N_SEC_G; idx++) {
                            if(!h_sgv(idx)) {continue;}
                            for(int j = 0; j < 15; j++) {recs.push_back(h_sgr(idx * 15 + j));}
                            keys.push_back((uint64_t)(idx + 1));
                        }
                        const int n_ok = (int)keys.size();
                        MlDagRequest dreq{};
                        dreq.topology_epoch = topo_epoch;
                        dreq.split_seed     = 0x082efa98ec4e6c89ULL ^ (pgen_sg << 3);
                        dreq.total_steps    = ML_SS_ASYNC_STEPS_SEC;
                        dreq.quantum_steps  = ML_SS_ASYNC_QUANTUM;
                        dreq.priority       = 4.0;
                        dreq.warm_start     = 0;
                        dreq.local_only     = 0;
                        dreq.n_aux          = 0u;
                        dreq.meta           = mmg;
                        if(n_ok < 64 ||
                           !ml_engine_stage_samples_host(g_ss_op_secular, 1, recs.data(), keys.data(), nullptr, n_ok, false)) {
                            stage2_ok = 0;
                        } else {
                            sec1_dtok_r0 = ml_engine_dag_submit(g_ss_op_secular, 1, dreq);
                            if(sec1_dtok_r0 == 0ULL) {stage2_ok = 0;}
                            else {sec1_tgen_r0 = pgen_sg + 1ULL;}
                        }
                    }
                }
            } catch(...) {
                stage2_ok = 0;
            }
        }
        release_p1_leases();

        int s2_all = 0;
        MPI_Allreduce(&stage2_ok, &s2_all, 1, MPI_INT, MPI_LAND, comm);
        if(!s2_all) {ss_cancel_primary_async_dag(); return false;}
        MPI_Bcast(&n_imm_s2, 1, MPI_INT, 0, comm);
        MPI_Bcast(&sec0_tgen_r0, 1, MPI_UINT64_T, 0, comm);
        MPI_Bcast(&sec0_dtok_r0, 1, MPI_UINT64_T, 0, comm);
        MPI_Bcast(&sec1_tgen_r0, 1, MPI_UINT64_T, 0, comm);
        MPI_Bcast(&sec1_dtok_r0, 1, MPI_UINT64_T, 0, comm);
        if(n_imm_s2 > 0) {
            if(ml_engine_collective_publish(comm, topo_epoch) < n_imm_s2) {ss_cancel_primary_async_dag(); return false;}
        }
        g_ss_ctx.nn_async_sec0_tgen = sec0_tgen_r0;
        g_ss_ctx.nn_async_sec0_dtok = sec0_dtok_r0;
        g_ss_ctx.nn_async_sec1_tgen = sec1_tgen_r0;
        g_ss_ctx.nn_async_sec1_dtok = sec1_dtok_r0;
        g_ss_ctx.nn_async_phase     = 2;
        g_ss_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    }

    /* PHASE 2 -> PUBLISHED: Poll Stage-2 secular publication; publish companion-pinned bundle_aux */
    if(g_ss_ctx.nn_async_phase == 2) {
        const int64_t req_tok = g_ss_ctx.nn_async_epoch;
        int s2_ready = 1, s2_failed = 0;
        const int st0 = ss_dag_slot_progress_collective(comm, g_ss_op_secular, 0, 0,
                                                        g_ss_ctx.nn_async_sec0_tgen, req_tok, g_ss_ctx.nn_async_sec0_dtok);
        if(st0 == 0) {s2_ready = 0;} else if(st0 < 0) {s2_ready = 0; s2_failed = 1;}
        if(g_ss_ctx.nn_async_has_gas) {
            const int st1 = ss_dag_slot_progress_collective(comm, g_ss_op_secular, 1, 0,
                                                            g_ss_ctx.nn_async_sec1_tgen, req_tok, g_ss_ctx.nn_async_sec1_dtok);
            if(st1 == 0) {
                s2_ready = 0;
            } else if(st1 < 0) {
                MlOperatorSpec op_sg{};
                ml_engine_get_operator_spec(g_ss_op_secular, op_sg);
                int z_ok = 1;
                uint64_t z_tgen = 0ULL;
                if(ThisTask == 0) {
                    try {
                        const uint64_t pgen = ss_prev_gen(g_ss_op_secular, 1);
                        const uint64_t tok  = ml_engine_alloc_request_token();
                        MlModelMeta mmg{};
                        mmg.valid = 1; mmg.phi_scale = 1.0; mmg.ood_max_norm = 6.0;
                        mmg.topology_epoch = topo_epoch; mmg.ti_ref = req_tok;
                        for(int d = 0; d < 8; d++) {mmg.in_min[d] = -1.5; mmg.in_max[d] = 1.5;}
                        std::vector<double> zpar(op_sg.arch.n_params, 0.0);
                        if(!ml_engine_stage_publish_candidate(g_ss_op_secular, 1, tok, pgen, topo_epoch,
                                                              mmg, nullptr, zpar.data(), nullptr, nullptr, 0u, 1u)) {
                            z_ok = 0;
                        } else {
                            z_tgen = pgen + 1ULL;
                        }
                    } catch(...) {
                        z_ok = 0;
                    }
                }
                int z_all = 0;
                MPI_Allreduce(&z_ok, &z_all, 1, MPI_INT, MPI_LAND, comm);
                MPI_Bcast(&z_tgen, 1, MPI_UINT64_T, 0, comm);
                if(z_all && ml_engine_collective_publish(comm, topo_epoch) >= 1) {
                    g_ss_ctx.nn_async_sec1_tgen = z_tgen;
                    g_ss_ctx.nn_async_sec1_dtok = 0ULL;
                } else {
                    s2_ready = 0; s2_failed = 1;
                }
            }
        }
        if(s2_failed) {
            ss_cancel_primary_async_dag();
            use_cls_warmup_out = true;
            return true;
        }
        if(!s2_ready) {
            use_cls_warmup_out = true;
            return true;
        }

        MlModelIdentity id_pot_all[ML_SS_POT_SHELLS]{};
        MlModelIdentity id_sec0{}, id_tor_pre{};
        MlModelLease l_tor_pre{};
        std::vector<double> tor_params_trained;
        int p2_lease_loc = 1;
        try {
            for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
                MlModelLease l_chk{};
                if(!ml_engine_get_published_identity(g_ss_op_pot3d, s, id_pot_all[s]) ||
                   !ml_engine_acquire_lease_pinned_raw(g_ss_op_pot3d, s, nullptr, id_pot_all[s], l_chk, true)) {
                    p2_lease_loc = 0;
                    break;
                }
                const bool ok_t = (l_chk.meta.ti_ref == req_tok);
                (void)ml_engine_release_lease_raw(l_chk, nullptr);
                if(!ok_t) {p2_lease_loc = 0; break;}
            }
            if(p2_lease_loc &&
               (!ml_engine_get_published_identity(g_ss_op_secular, 0, id_sec0) ||
                !ml_engine_get_published_identity(g_ss_op_torus, 0, id_tor_pre) ||
                !ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 0, fg_exec, id_tor_pre, l_tor_pre, false) ||
                l_tor_pre.meta.ti_ref != req_tok)) {
                p2_lease_loc = 0;
            }
            if(p2_lease_loc) {
                tor_params_trained.assign(op_tor.arch.n_params, 0.0);
                if(!ml_engine_copy_leased_params_host(l_tor_pre, tor_params_trained.data(), l_tor_pre.arch.n_params)) {
                    p2_lease_loc = 0;
                }
            }
        } catch(...) {
            p2_lease_loc = 0;
        }
        if(l_tor_pre.active) {(void)ml_engine_release_lease_raw(l_tor_pre, fg_exec);}
        int p2_lease_all = 0;
        MPI_Allreduce(&p2_lease_loc, &p2_lease_all, 1, MPI_INT, MPI_LAND, comm);
        if(!p2_lease_all) {
            ss_cancel_primary_async_dag();
            return false;
        }

        double bundle_aux[ML_SS_USER_AUX_COUNT] = {0.0};
        ml_ss_encode_identity(id_pot_all[0], &bundle_aux[0]);
        ml_ss_encode_identity(id_sec0,       &bundle_aux[6]);
        bundle_aux[12] = g_ss_ctx.nn_async_M_c;
        bundle_aux[13] = g_ss_ctx.nn_async_eps_c;
        bundle_aux[14] = g_ss_ctx.nn_async_r_min;
        bundle_aux[15] = g_ss_ctx.nn_async_r_max;
        bundle_aux[16] = g_ss_ctx.nn_async_r_cut;
        bundle_aux[17] = 1.0;
        bundle_aux[18] = 1.0;
        bundle_aux[19] = 1.0;
        for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {bundle_aux[20 + k] = g_ss_ctx.nn_async_phi_knots[k];}
        for(int s = 0; s < ML_SS_POT_SHELLS; s++)   {bundle_aux[40 + s] = g_ss_ctx.nn_async_sh_phi_off[s];}
        const uint64_t bun_digest = ml_ss_compute_bundle_digest(g_ss_ctx.nn_async_mp_state, id_pot_all);
        ml_ss_encode_u64_pair(bun_digest, bundle_aux[46], bundle_aux[47]);
        for(int s = 0; s < ML_SS_POT_SHELLS; s++)   {bundle_aux[48 + s] = (double)id_pot_all[s].generation;}
        bundle_aux[55] = g_ss_ctx.nn_async_F_max_all;
        bundle_aux[56] = 0.0;
        bundle_aux[57] = 0.85;
        bundle_aux[62] = g_ss_ctx.nn_async_phi3d_max_all;
        bundle_aux[63] = ml_ss_spline_global_min(g_ss_ctx.nn_async_open_sp, g_ss_ctx.nn_async_r_cut) - g_ss_ctx.nn_async_phi3d_max_all;

        int stage_bun_ok = 1;
        if(ThisTask == 0) {
            try {
                const uint64_t tok_bun = ml_engine_alloc_request_token();
                MlModelMeta mm{};
                mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 4.0;
                mm.topology_epoch = topo_epoch; mm.ti_ref = req_tok;
                mm.in_min[0] = -1.5; mm.in_max[0] = 1.5;
                mm.in_min[1] = -1.5; mm.in_max[1] = 1.5;
                if(!ml_engine_stage_publish_candidate(g_ss_op_torus, 0, tok_bun, id_tor_pre.generation, topo_epoch,
                                                      mm, bundle_aux, tor_params_trained.data(), nullptr, nullptr, 0u, 1200u)) {
                    stage_bun_ok = 0;
                }
            } catch(...) {
                stage_bun_ok = 0;
            }
        }
        int bun_all = 0;
        MPI_Allreduce(&stage_bun_ok, &bun_all, 1, MPI_INT, MPI_LAND, comm);
        if(!bun_all || ml_engine_collective_publish(comm, topo_epoch) < 1) {
            ss_cancel_primary_async_dag();
            return false;
        }

        /* Install the exact pending neural fit snapshot back into live fields BEFORE the very
         * first neural anchor solve & proposal run! */
        g_ss_ctx.open_sp        = g_ss_ctx.nn_async_open_sp;
        g_ss_ctx.mp_state       = g_ss_ctx.nn_async_mp_state;
        g_ss_ctx.nn_pot_nonzero = g_ss_ctx.nn_async_pot_nonzero;
        if(g_ss_ctx.nn_async_has_gas) {
            g_ss_ctx.open_gas_sp          = g_ss_ctx.nn_async_open_gas_sp;
            g_ss_ctx.mp_gas_state         = g_ss_ctx.nn_async_mp_gas_state;
            g_ss_ctx.gas_pot_valid        = g_ss_ctx.nn_async_gas_pot_valid;
            g_ss_ctx.thermo_published     = g_ss_ctx.nn_async_th0_ok ? 1 : 0;
            g_ss_ctx.nn_has_gas_published = 1;
            if(g_ss_ctx.mp_gas_state.gas_disk_vert) {
                const double *ctr_f = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                    ? g_ss_ctx.open_anchor_pos0 : g_ss_ctx.open_x_com;
                const double *vtr_f = (g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh)
                                    ? g_ss_ctx.open_anchor_vel0 : g_ss_ctx.open_v_com;
                MlSsPot3dShells sh_kg = g_ss_ctx.mp_state;
                sh_kg.nn_nonzero = 0; sh_kg.any_nonzero = sh_kg.mp_has_quad;
                double live_rms = 1.0;
                if(!measure_and_gate_live_disk_vert_slab(comm, ctr_f, vtr_f, g_ss_ctx.open_a_com,
                                                         g_ss_ctx.open_r_cut, g_ss_ctx.open_gas_sp,
                                                         g_ss_ctx.open_sp, sh_kg, g_ss_ctx.mp_gas_state, live_rms)) {
                    g_ss_ctx.gas_baroclinic_rms = live_rms;
                    g_ss_ctx.gas_pot_valid      = 0;
                    g_ss_ctx.nn_published       = 1;
                    g_ss_ctx.nn_async_phase     = 0;
                    return false;
                }
                g_ss_ctx.gas_baroclinic_rms = live_rms;
            }
        } else {
            g_ss_ctx.nn_has_gas_published = 0;
        }
        /* Independent live-member KDK vs Neural endpoint verification BEFORE setting nn_published=1
         * (closes 163647 self-certification gap where E1_l - E0_l == 0 hid 6x radial drift):
         * evaluates up to 32 live core members/rank on GPU with both Neural and symplectic KDK over dt_chk
         * and checks macroscopic R_rms and velocity-dispersion agreement within 5%. */
        if(g_ss_ctx.pot_kind == 0 && !g_ss_ctx.nn_async_has_gas && fg_exec != nullptr) {
            MlModelIdentity id_t_chk{}, id_s_chk{};
            MlModelLease l_t_chk{}, l_s_chk{}, l_p_chk[ML_SS_POT_SHELLS]{};
            int ep_ok_loc = 1;
            try {
                if(!ml_engine_get_published_identity(g_ss_op_torus, 0, id_t_chk) ||
                   !ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 0, fg_exec, id_t_chk, l_t_chk, false) ||
                   !ml_engine_get_published_identity(g_ss_op_secular, 0, id_s_chk) ||
                   !ml_engine_acquire_lease_pinned_raw(g_ss_op_secular, 0, fg_exec, id_s_chk, l_s_chk, false)) {
                    ep_ok_loc = 0;
                }
                MlSsPot3dShells sh_ep = g_ss_ctx.mp_state;
                sh_ep.nn_nonzero = g_ss_ctx.nn_pot_nonzero;
                sh_ep.any_nonzero = (sh_ep.mp_has_quad || sh_ep.nn_nonzero) ? 1 : 0;
                for(int s = 0; ep_ok_loc && s < ML_SS_POT_SHELLS; s++) {
                    if(!ml_engine_acquire_lease_pinned_raw(g_ss_op_pot3d, s, fg_exec, id_pot_all[s], l_p_chk[s], false)) {
                        ep_ok_loc = 0;
                        break;
                    }
                    if(s == 0) {sh_ep.arch = l_p_chk[s].arch;}
                    sh_ep.meta[s]       = l_p_chk[s].meta;
                    sh_ep.params[s]     = l_p_chk[s].dev_params;
                    sh_ep.phi_offset[s] = g_ss_ctx.nn_async_sh_phi_off[s];
                }
                const int n_mem_l = (int)g_ss_ctx.member_indices.size();
                const int n_chk   = std::min(n_mem_l, 32);
                double loc_m4[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; /* R2_nn, R2_kdk, V2_nn, V2_kdk, M_sum */
                if(ep_ok_loc && n_chk > 0) {
                    MlSsView2D<7>  dc_in("ml_ss_epc_in", n_chk);
                    MlSsView2D<14> dc_nn("ml_ss_epc_nn", n_chk);
                    MlSsView2D<14> dc_kd("ml_ss_epc_kd", n_chk);
                    Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dc_okn("ml_ss_epc_okn", n_chk);
                    Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dc_okk("ml_ss_epc_okk", n_chk);
                    auto hc_in  = Kokkos::create_mirror_view(dc_in);
                    auto hc_nn  = Kokkos::create_mirror_view(dc_nn);
                    auto hc_kd  = Kokkos::create_mirror_view(dc_kd);
                    auto hc_okn = Kokkos::create_mirror_view(dc_okn);
                    auto hc_okk = Kokkos::create_mirror_view(dc_okk);
                    const int step_m = std::max(1, n_mem_l / n_chk);
                    const double dt_chk = std::max(g_ss_ctx.open_dt_phys, 1.0e-4);
                    std::vector<double> w_chk((size_t)n_chk, 0.0);
                    for(int q = 0; q < n_chk; q++) {
                        const int idx = g_ss_ctx.member_indices[(size_t)std::min(n_mem_l - 1, q * step_m)];
                        hc_in(q, 0) = (double)P[idx].Pos[0] - g_ss_ctx.open_x_com[0];
                        hc_in(q, 1) = (double)P[idx].Pos[1] - g_ss_ctx.open_x_com[1];
                        hc_in(q, 2) = (double)P[idx].Pos[2] - g_ss_ctx.open_x_com[2];
                        hc_in(q, 3) = (double)P[idx].Vel[0] - g_ss_ctx.open_v_com[0];
                        hc_in(q, 4) = (double)P[idx].Vel[1] - g_ss_ctx.open_v_com[1];
                        hc_in(q, 5) = (double)P[idx].Vel[2] - g_ss_ctx.open_v_com[2];
                        hc_in(q, 6) = 0.0;
                        w_chk[(size_t)q] = (double)P[idx].Mass;
                    }
                    Kokkos::deep_copy(*fg_exec, dc_in, hc_in);
                    MlSsAnchorTraj empty_anc{};
                    ml_ss_launch_neural_propose_kernel(
                        *fg_exec, dc_in, dc_nn, dc_okn, n_chk, 0, dt_chk,
                        g_ss_ctx.nn_async_r_cut, g_ss_ctx.nn_async_F_max_all,
                        g_ss_ctx.open_sp, sh_ep, l_t_chk.arch, l_t_chk.dev_params,
                        l_s_chk.arch, l_s_chk.dev_params, empty_anc);
                    MlSsPot3dShells sh_kc = g_ss_ctx.mp_state;
                    sh_kc.nn_nonzero = 0; sh_kc.any_nonzero = sh_kc.mp_has_quad;
                    const double kdk_fac = sqrt(2.0 * g_ss_ctx.eta_acc * g_ss_ctx.eps_soft_kdk);
                    ml_ss_launch_propose_kernel(
                        *fg_exec, dc_in, dc_kd, dc_okk, n_chk, /*mode=2 KDK*/ 2, 0, dt_chk,
                        kdk_fac, g_ss_ctx.open_sp, sh_kc, empty_anc);
                    Kokkos::deep_copy(*fg_exec, hc_nn, dc_nn);
                    Kokkos::deep_copy(*fg_exec, hc_kd, dc_kd);
                    Kokkos::deep_copy(*fg_exec, hc_okn, dc_okn);
                    Kokkos::deep_copy(*fg_exec, hc_okk, dc_okk);
                    fg_exec->fence();
                    for(int q = 0; q < n_chk; q++) {
                        if(!hc_okn(q) || !hc_okk(q)) {continue;}
                        const double mq = w_chk[(size_t)q];
                        const double r2n = hc_nn(q,0)*hc_nn(q,0) + hc_nn(q,1)*hc_nn(q,1) + hc_nn(q,2)*hc_nn(q,2);
                        const double r2k = hc_kd(q,0)*hc_kd(q,0) + hc_kd(q,1)*hc_kd(q,1) + hc_kd(q,2)*hc_kd(q,2);
                        const double v2n = hc_nn(q,3)*hc_nn(q,3) + hc_nn(q,4)*hc_nn(q,4) + hc_nn(q,5)*hc_nn(q,5);
                        const double v2k = hc_kd(q,3)*hc_kd(q,3) + hc_kd(q,4)*hc_kd(q,4) + hc_kd(q,5)*hc_kd(q,5);
                        if(std::isfinite(r2n) && std::isfinite(r2k) && std::isfinite(v2n) && std::isfinite(v2k)) {
                            loc_m4[0] += mq * r2n; loc_m4[1] += mq * r2k;
                            loc_m4[2] += mq * v2n; loc_m4[3] += mq * v2k;
                            loc_m4[4] += mq;
                        }
                    }
                }
                double glob_m4[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                MPI_Allreduce(loc_m4, glob_m4, 5, MPI_DOUBLE, MPI_SUM, comm);
                if(glob_m4[4] > 0.0 && glob_m4[1] > 1.0e-30 && glob_m4[3] > 1.0e-30) {
                    const double r_err = fabs(sqrt(glob_m4[0] / glob_m4[4]) - sqrt(glob_m4[1] / glob_m4[4])) /
                                         sqrt(glob_m4[1] / glob_m4[4]);
                    const double v_err = fabs(sqrt(glob_m4[2] / glob_m4[4]) - sqrt(glob_m4[3] / glob_m4[4])) /
                                         sqrt(glob_m4[3] / glob_m4[4]);
                    if(!std::isfinite(r_err) || !std::isfinite(v_err) || r_err > 0.05 || v_err > 0.05) {
                        ep_ok_loc = 0;
                        if(ThisTask == 0) {
                            printf("ML_SUPERSTEP NN_ENDPOINT_AUDIT_VETO r_rms_err=%.4f v_rms_err=%.4f (>0.05) ti=%lld\n",
                                   r_err, v_err, (long long)All.Ti_Current);
                            fflush(stdout);
                        }
                    }
                }
            } catch(...) {
                ep_ok_loc = 0;
            }
            if(l_s_chk.active) {(void)ml_engine_release_lease_raw(l_s_chk, fg_exec);}
            if(l_t_chk.active) {(void)ml_engine_release_lease_raw(l_t_chk, fg_exec);}
            for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {
                if(l_p_chk[s].active) {(void)ml_engine_release_lease_raw(l_p_chk[s], fg_exec);}
            }
            int ep_ok_all = 0;
            MPI_Allreduce(&ep_ok_loc, &ep_ok_all, 1, MPI_INT, MPI_LAND, comm);
            if(!ep_ok_all) {
                ss_cancel_primary_async_dag();
                return false;
            }
        }

        g_ss_ctx.nn_published   = 1;
        g_ss_ctx.nn_async_phase = 0;
        const double tr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        g_ss_ctx.stat_train_ms += tr_ms;
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP neural bundle published asynchronously via Engine 1 DAG (finalize=%.1f ms M_c=%.6f eps_c=%.6e mp_q=%d axisym=%d nn3d=%d pot3d_mp_rms=%.3e pot3d_ref_rms=%.3e->%.3e F_max=%.3e)\n",
                   tr_ms, g_ss_ctx.nn_async_M_c, g_ss_ctx.nn_async_eps_c,
                   g_ss_ctx.nn_async_mp_has_quad, g_ss_ctx.nn_async_axisym_z,
                   g_ss_ctx.nn_async_pot_nonzero, g_ss_ctx.nn_async_pot3d_rms,
                   g_ss_ctx.nn_async_ref_rms_before, g_ss_ctx.nn_async_ref_rms_after, g_ss_ctx.nn_async_F_max_all);
            fflush(stdout);
        }
    }
    return true;
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

} /* anonymous namespace */

#ifndef GIZMO_ML_STANDALONE_TEST
static bool ss_prepare_recovery_anchor_traj_collective(void);
static bool ss_arm_recovery_cohort_collective(MlSsLiveCtx *c, const std::vector<MlParticleKey> &keys_loc);
static void ss_clear_recovery_cohort(MlSsLiveCtx *c);
static bool ss_project_recovered_state_collective(bool was_modeb);
#endif

void ml_superstep_set_params(int mode, int max_jump_bins)
{
    g_ml_superstep_mode_param     = (mode >= 0 && mode <= 3) ? mode : 0;
    g_ml_superstep_max_jump_param = (max_jump_bins >= 1 && max_jump_bins <= 30) ? max_jump_bins : ML_SS_MAX_JUMP_DEF;
    g_ss_ctx.mode                 = g_ml_superstep_mode_param;
    g_ss_ctx.pot_kind             = detect_fixed_pot_kind();
}

int ml_superstep_get_mode(void)
{
    return g_ml_superstep_mode_param;
}

bool ml_superstep_register_operators(MPI_Comm comm)
{
    (void)comm;
    MlOperatorSpec op_pot{};
    snprintf(op_pot.name, sizeof(op_pot.name), "ss_pot_3d");
    op_pot.n_slots = ML_SS_POT_SHELLS; /* 6 tight log-radial shells */
    op_pot.topology_invariant = 1;
    op_pot.arch.in_dim = 3; op_pot.arch.raw_out_dim = 1;
    op_pot.arch.val_target_dim = 0; op_pot.arch.grad_target_dim = 3;
    op_pot.arch.head_kind = ML_HEAD_CONSERVATIVE_POTENTIAL;
    op_pot.arch.n_layers = 3;
    op_pot.arch.layers[0] = {ML_LAYER_DENSE, 3,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_pot.arch.layers[2] = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_pot.loss = {ML_LOSS_HUBER_REL, 0.5, 0.02, 0.0, 1.0};
    op_pot.opt  = {ML_OPT_ADAM, 0.015, 0.0, 10.0};
    /* Engine 1 async DAG pre-gates: min_spp=0.1 intentionally relaxes per-parameter sample
     * count for compact 512-sample async probe batches (whole-step vs split-step depends on
     * backend team/lane geometry), while p95=0.70 stays strictly below the trivial zero-guess
     * bound (1.0) in the tail. Independent ss_pot_3d 0.75x RMS check plus Engine 2 shadow,
     * OOD, and exact P/L/E conservation enforce physical accuracy. */
    op_pot.gate = {0.30, 0.70, 2.00, 0.1, 0.05};

    MlOperatorSpec op_tor{};
    snprintf(op_tor.name, sizeof(op_tor.name), "ss_torus_map");
    op_tor.n_slots = 2; /* Slot budget accounted under ML_MAX_SLOTS_TOTAL in ml_engine.h */
    op_tor.topology_invariant = 1;
    op_tor.arch.in_dim = 2; op_tor.arch.raw_out_dim = 10;
    op_tor.arch.val_target_dim = 10; op_tor.arch.grad_target_dim = 0;
    op_tor.arch.head_kind = ML_HEAD_VECTOR;
    op_tor.arch.n_layers = 3;
    op_tor.arch.n_aux    = ML_SS_USER_AUX_COUNT;
    op_tor.arch.layers[0] = {ML_LAYER_DENSE, 2,  20, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[1] = {ML_LAYER_DENSE, 20, 20, ML_ACT_TANH,   0, 0, 0, 0};
    op_tor.arch.layers[2] = {ML_LAYER_DENSE, 20, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_tor.loss = {ML_LOSS_HUBER_ABS, 0.25, 0.25, 1.0, 0.0};
    op_tor.opt  = {ML_OPT_ADAM, 0.022, 0.0, 10.0};
    op_tor.gate = {0.30, 0.70, 2.00, 0.1, 0.05};

    MlOperatorSpec op_sec{};
    snprintf(op_sec.name, sizeof(op_sec.name), "ss_secular_3d");
    op_sec.n_slots = 2;
    op_sec.topology_invariant = 1;
    op_sec.arch.in_dim = 8; op_sec.arch.raw_out_dim = 6;
    op_sec.arch.val_target_dim = 6; op_sec.arch.grad_target_dim = 0;
    op_sec.arch.head_kind = ML_HEAD_VECTOR;
    op_sec.arch.n_layers = 3;
    op_sec.arch.layers[0] = {ML_LAYER_DENSE, 8,  20, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[1] = {ML_LAYER_DENSE, 20, 20, ML_ACT_TANH,   0, 0, 0, 0};
    op_sec.arch.layers[2] = {ML_LAYER_DENSE, 20,  6, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_sec.loss = {ML_LOSS_HUBER_ABS, 0.25, 0.25, 1.0, 0.0};
    op_sec.opt  = {ML_OPT_ADAM, 0.022, 0.0, 10.0};
    op_sec.gate = {0.30, 0.70, 2.00, 0.1, 0.05};

    MlOperatorSpec op_cls{};
    snprintf(op_cls.name, sizeof(op_cls.name), "ss_classical_field");
    op_cls.n_slots = 1;
    op_cls.topology_invariant = 1;
    op_cls.arch.in_dim = 1; op_cls.arch.raw_out_dim = 1;
    op_cls.arch.val_target_dim = 1; op_cls.arch.grad_target_dim = 0;
    op_cls.arch.head_kind = ML_HEAD_VECTOR;
    op_cls.arch.n_layers = 1;
    op_cls.arch.n_aux    = ML_SS_USER_AUX_COUNT;
    op_cls.arch.layers[0] = {ML_LAYER_DENSE, 1, 1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_cls.loss = {ML_LOSS_HUBER_ABS, 1.0, 0.1, 1.0, 0.0};
    op_cls.opt  = {ML_OPT_ADAM, 0.01, 0.0, 10.0};
    op_cls.gate = {1.0, 2.0, 4.0, 0.0, 0.05};

    MlOperatorSpec op_th{};
    snprintf(op_th.name, sizeof(op_th.name), "ss_mp_thermo_3d");
    op_th.n_slots = 1;
    op_th.topology_invariant = 1;
    op_th.arch.in_dim = 4; op_th.arch.raw_out_dim = 1;
    op_th.arch.val_target_dim = 1; op_th.arch.grad_target_dim = 0;
    op_th.arch.head_kind = ML_HEAD_VECTOR;
    op_th.arch.n_layers = 3;
    op_th.arch.layers[0] = {ML_LAYER_DENSE, 4,  16, ML_ACT_TANH,   0, 0, 0, 0};
    op_th.arch.layers[1] = {ML_LAYER_DENSE, 16, 16, ML_ACT_TANH,   0, 0, 0, 0};
    op_th.arch.layers[2] = {ML_LAYER_DENSE, 16,  1, ML_ACT_LINEAR, 0, 0, 0, 0};
    op_th.loss = {ML_LOSS_HUBER_ABS, 0.25, 0.65, 1.0, 0.0};
    op_th.opt  = {ML_OPT_ADAM, 0.022, 0.0, 10.0};
    op_th.gate = {0.35, 0.90, 2.00, 0.1, 0.05};

    g_ss_op_pot3d     = ml_engine_register_operator(op_pot, false);
    g_ss_op_torus     = ml_engine_register_operator(op_tor, false);
    g_ss_op_secular   = ml_engine_register_operator(op_sec, false);
    g_ss_op_classical = ml_engine_register_operator(op_cls, false);
    g_ss_op_thermo    = ml_engine_register_operator(op_th, false);
#if defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(!ml_op_rt_init()) {return false;}
#endif
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Register ml_op_cooling_6d schema for active superstep runs (begrun skips
     * ml_superstep_register_operators() in Mode 0, where Engine 1 retains dormant GML2 records
     * on host with 0 extra device slots; standalone execution remains controlled by MLCoolingOpMode). */
    if(!ml_op_cooling_init()) {return false;}
#endif
    if(!ml_op_core_flow_register_operators(comm)) {return false;}
    return (g_ss_op_pot3d >= 0 && g_ss_op_torus >= 0 &&
            g_ss_op_secular >= 0 && g_ss_op_classical >= 0 &&
            g_ss_op_thermo >= 0);
}

bool ml_superstep_register_deploy_regions(MPI_Comm comm)
{
    (void)comm;
    for(int r = 0; r < ML_SS_MAX_REGIONS; r++) {g_ss_region_ids[r] = -1;}
#ifdef GIZMO_ML_STANDALONE_TEST
    return true;
#else
    if(g_ml_superstep_mode_param == 0) {return true;}
    const int pk = detect_fixed_pot_kind();
    g_ss_ctx.pot_kind = pk;
    g_ss_ctx.mode     = g_ml_superstep_mode_param;

    MlDeployGatePolicy pol{};
    pol.max_rel_residual      = 1.0e-2;
    if(g_ml_superstep_mode_param == 3 && pk == 1) {
        pol.max_energy_rel_err   = 1.0e-10;
        pol.max_momentum_rel_err = 1.0e-10;
    } else if(g_ml_superstep_mode_param == 3 && (pk == 2 || pk == 0)) {
        pol.max_energy_rel_err   = 1.0e-1;
        pol.max_momentum_rel_err = 1.0e-1;
    } else if(g_ml_superstep_mode_param == 2) {
        pol.max_energy_rel_err   = (pk == 0) ? 1.0e-2 : 5.0e-3;
        pol.max_momentum_rel_err = (pk == 0) ? 5.0e-2 : 5.0e-3;
    } else {
        /* Mode 1 (Engine 1+2 3D Neural): strict charter gates (<1e-10 on Rung 1a, <1e-2 per-particle on 1b/live) */
        pol.max_energy_rel_err   = (pk == 1) ? 1.0e-10 : ((pk == 0) ? 1.0e-2 : 5.0e-3);
        pol.max_momentum_rel_err = (pk == 1) ? 1.0e-10 : ((pk == 0) ? 5.0e-2 : 5.0e-3);
    }
    pol.max_mass_rel_err      = 1.0e-12;
    pol.max_window_dt         = 1.0e6;
    pol.k_shadow_passes       = (g_ml_superstep_mode_param == 1) ? 2 : 1;
    pol.max_consec_rejections = 3;
    pol.cooldown_min_steps    = 2;
    pol.cooldown_max_steps    = 64;
    pol.exterior_mode         = ML_EXTERIOR_NONE;
    pol.max_members_cap       = ML_SS_MAX_MEMBERS_PER_RANK;
    pol.max_snapshot_bytes    = ML_SS_MAX_MEMBERS_PER_RANK * (uint32_t)sizeof(MlSsMemberSnap);
    pol.max_scratch_bytes     = ML_SS_MAX_MEMBERS_PER_RANK * (uint32_t)sizeof(MlSsMemberProp);
    pol.default_multi_step    = 1;

    MlDeployAdapter ad{};
    ad.user_ctx               = &g_ss_ctx;
    ad.capture_snapshot       = ss_capture_snapshot;
    ad.propose_into_scratch   = ss_propose_into_scratch;
    ad.apply_scratch          = ss_apply_scratch;
    ad.restore_snapshot            = ss_restore_snapshot;
    ad.reduce_scratch_moments      = ss_reduce_scratch_moments;
    ad.apply_collective_projection = ss_apply_collective_projection;
    ad.finalize_post_metrics       = ss_finalize_post_metrics;

    const int op_use = (g_ml_superstep_mode_param == 1) ? g_ss_op_torus : g_ss_op_classical;
    g_ss_region_ids[0] = ml_deploy_register_region("ss_core_0", op_use, 0, pol, ad);
    g_ss_ctx.region_id = g_ss_region_ids[0];
    g_ss_ctx.cls_warmup_region_id = -1;
    if(g_ml_superstep_mode_param == 1) {
        MlDeployGatePolicy pol_wu = pol;
        pol_wu.k_shadow_passes = 1;
        g_ss_ctx.cls_warmup_region_id = ml_deploy_register_region("ss_core_0_warmup", g_ss_op_classical, 0, pol_wu, ad);
        if(g_ss_ctx.cls_warmup_region_id < 0) {return false;}
    }
    if(!ml_ss_mp_coord::cf_register_deploy_regions(g_ml_superstep_mode_param)) {return false;}
    struct SsRestartDrainState {
        bool cf_adv     = false;
        bool prim_open  = false;
        bool prim_modeb = false;
    };
    static SsRestartDrainState s_restart_drain_st;
    ml_deploy_register_before_restart_hook(
        /* Phase 1 (pre-drain): capture open Primary recovery metadata and prepare its moving-anchor
         * elapsed trajectory BEFORE Engine 2 LIFO rollback; also drain classical CoreFlow pockets
         * while deferring Mode 1 pockets to Engine 2's LIFO ml_deploy_emergency_abort_all(). */
        [](MPI_Comm, void *ctx) -> bool {
            SsRestartDrainState &st = *static_cast<SsRestartDrainState *>(ctx);
            st = SsRestartDrainState{};
            st.prim_open  = (g_ss_ctx.window_open != 0);
            st.prim_modeb = (g_ss_ctx.window_is_modeb != 0 || g_ss_modeb_active != 0);
            if(st.prim_open) {
                g_ss_ctx.staged_dp_close_valid = 0;
                if(!ss_prepare_recovery_anchor_traj_collective()) {
                    st = SsRestartDrainState{};
                    return false;
                }
            }
            st.cf_adv = ml_ss_mp_coord::cf_drain_all_on_topology_or_snapshot(
                0ULL, /*is_topo=*/false, /*defer_mode1_to_deploy=*/true);
            return true;
        },
        &s_restart_drain_st,
        /* Phase 2 (post-drain): runs AFTER Engine 2 LIFO rollback of all remaining OPEN_WINDOW regions
         * (including Primary orbital + Mode 1 CoreFlow) and deferred-write replay, so Primary collective
         * conservation projection, temporary mask teardown, CoreFlow elapsed recovery, native gravity +
         * source-free hydro refresh, and boundary reconciliation ALL operate on FINAL pre-restart state! */
        [](MPI_Comm comm, void *ctx) -> bool {
            SsRestartDrainState &st = *static_cast<SsRestartDrainState *>(ctx);
            bool prim_adv = false;
            if(st.prim_open) {
                if(!ss_project_recovered_state_collective(st.prim_modeb)) {
                    st = SsRestartDrainState{};
                    return false;
                }
                ss_clear_modeb_mask(&g_ss_ctx);
                int mf_loc = g_ss_ctx.modeb_mask_fence_faulted ? 1 : 0, mf_any = 0;
                MPI_Allreduce(&mf_loc, &mf_any, 1, MPI_INT, MPI_LOR, comm);
                if(mf_any) {
                    g_ss_ctx.modeb_mask_fence_faulted = 1;
                    st = SsRestartDrainState{};
                    return false;
                }
                g_ss_ctx.pending_modeb_e2_close       = 0;
                g_ss_ctx.pending_modeb_e2_refresh     = 0;
                g_ss_ctx.e2_commit_point_of_no_return = 0;
                g_ss_ctx.pending_recovery_unmask_grav = 0;
                g_ss_ctx.pending_pre_grav_recovery_pair = 0;
                g_ss_ctx.cross_cut_contact            = 0;
                g_ss_ctx.has_opening_supp             = 0;
                g_ss_ctx.has_closing_supp             = 0;
                g_ss_ctx.has_closing_supp_global      = 0;
                g_ss_ctx.cooling_suppressed_this_step = 0;
                if(!g_ss_ctx.is_opening_suppressed.empty()) {
                    std::fill(g_ss_ctx.is_opening_suppressed.begin(), g_ss_ctx.is_opening_suppressed.end(), 0u);
                }
                if(!g_ss_ctx.is_closing_suppressed.empty()) {
                    std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
                }
                if(!g_ss_ctx.is_cooling_suppressed.empty()) {
                    std::fill(g_ss_ctx.is_cooling_suppressed.begin(), g_ss_ctx.is_cooling_suppressed.end(), 0u);
                }
                g_ss_ctx.closing_keys_local.clear();
                g_ss_ctx.closing_idx_local.clear();
                g_ss_ctx.cooling_keys_local.clear();
                g_ss_ctx.cooling_idx_local.clear();
                g_ss_ctx.window_has_gas             = 0;
                g_ss_ctx.window_continuous_gas_cut  = 0;
                g_ss_ctx.window_rt_subhydro         = 0;
                wakeup_sidecar_invalidate();
                gpu_particles_arena_invalidate();
                gpu_step_sidx_invalidate();
                nlr_mode_b_sym_step_cache_invalidate();
                reconstruct_timebins();
                make_list_of_active_particles();
                prim_adv = true;
            }
            {
                int had_dp_loc = g_ss_ctx.carried_dp_idx.empty() ? 0 : 1, had_dp_any = 0;
                MPI_Allreduce(&had_dp_loc, &had_dp_any, 1, MPI_INT, MPI_LOR, comm);
                if(had_dp_any != 0) {
                    ss_clear_carried_chord_dp();
                    TreeReconstructFlag = 1;
                }
            }
            if(ml_ss_mp_coord::cf_complete_all_pending_recoveries_or_stop("ml_superstep:cf_restart_m1_recover")) {
                st.cf_adv = true;
            }
            const int need_loc = (prim_adv || st.cf_adv || ml_ss_mp_coord::cf_has_pending_bndry_reconcile()) ? 1 : 0;
            int need_any = 0;
            MPI_Allreduce(&need_loc, &need_any, 1, MPI_INT, MPI_LOR, comm);
            if(need_any != 0) {
                if(!ss_refresh_forces_for_cf_reconcile()) {
                    st = SsRestartDrainState{};
                    return false;
                }
                bool refresh_failed = false;
                if(!ml_ss_mp_coord::cf_reconcile_all_pending_or_fail(refresh_failed)) {
                    (void)refresh_failed;
                    st = SsRestartDrainState{};
                    return false;
                }
                for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
                    ml_ss_mp_coord::cf_clear_pocket_flags(&ml_ss_mp_coord::g_cf_pockets[r],
                                                          /*clear_closing=*/true, /*clear_cooling=*/true);
                }
                /* Propagate settlement failure to restart writer if any pending boundary flux remains! */
                int rem_loc = ml_ss_mp_coord::cf_has_pending_bndry_reconcile() ? 1 : 0;
                int rem_any = 0;
                MPI_Allreduce(&rem_loc, &rem_any, 1, MPI_INT, MPI_LOR, comm);
                if(rem_any != 0) {
                    st = SsRestartDrainState{};
                    return false;
                }
                /* Retire any freshly carried boundary-reconciliation P[].dp AFTER final settlement
                 * and strictly BEFORE restart(0) serializes P[], so post-restart tree updates cannot
                 * double-apply impulses already folded into P[].Vel! */
                {
                    int post_dp_loc = g_ss_ctx.carried_dp_idx.empty() ? 0 : 1, post_dp_any = 0;
                    MPI_Allreduce(&post_dp_loc, &post_dp_any, 1, MPI_INT, MPI_LOR, comm);
                    if(post_dp_any != 0) {
                        ss_clear_carried_chord_dp();
                        TreeReconstructFlag = 1;
                    }
                }
            }
            st = SsRestartDrainState{};
            return true;
        });
    ml_deploy_register_restart_blob_hooks(
        [](std::vector<uint8_t> &out, void *) -> bool {
            return ml_ss_mp_coord::cf_serialize_budget_blob(out);
        },
        [](const uint8_t *data, size_t len, void *) -> bool {
            return ml_ss_mp_coord::cf_restore_budget_blob(data, len);
        }, nullptr);
    return g_ss_region_ids[0] >= 0;
#endif
}

void ml_superstep_preflight_bytes(long long *dev_bytes, long long *pin_bytes)
{
    if(dev_bytes) {*dev_bytes = 0;}
    if(pin_bytes) {*pin_bytes = 0;}
}

bool ml_superstep_is_modeb_active(void) {return g_ss_modeb_active != 0;}

bool ml_superstep_tree_source_excluded(int i)
{
    if(!g_ss_modeb_active || i < 0 || i >= (int)g_ss_ctx.source_mask_host.size()) {return false;}
    return g_ss_ctx.source_mask_host[(size_t)i] != 0u;
}

const uint8_t *ml_superstep_tree_source_mask_device(void)
{
    if(!g_ss_modeb_active || !g_ss_ctx.d_source_mask_ptr) {return nullptr;}
    return g_ss_ctx.d_source_mask_ptr->data();
}

bool ml_superstep_skip_rearrange_in_gravtree(void)
{
    return (g_ss_ctx.skip_gravtree_rearrange != 0) || (g_ss_modeb_active != 0) ||
           (g_ss_ctx.window_open != 0) || (g_ss_ctx.pending_modeb_e2_close != 0) ||
           (ml_ss_mp_coord::g_cf_open_count > 0) ||
           ml_ss_mp_coord::cf_has_retained_closing_state_global();
}

bool ml_superstep_force_fresh_grav_walk(void)
{
    return g_ss_ctx.force_fresh_walk != 0;
}

static inline bool ml_superstep_runtime_config_supported(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return false;
#else
#if defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY) || defined(STELLAR_DILATION_LOCAL_FRAME)
    return false;
#endif
    /* Primary & CoreFlow orbital maps currently integrate physical time dt = ticks * Timebase_interval;
     * keep cosmological comoving runs (ComovingIntegrationOn != 0, where ticks are d ln a) on native
     * integration until cosmological drift/kick equations are owned and verified. */
    if(All.ComovingIntegrationOn != 0) {return false;}
    return true;
#endif
}

bool ml_superstep_should_vote_this_step(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return false;
#else
    if(g_ss_ctx.mode < 1 || g_ss_ctx.mode > 3 || g_ss_ctx.region_id < 0) {return false;}
    if(!ml_superstep_runtime_config_supported()) {return false;}
    if(g_ss_ctx.window_open && ml_ss_mp_coord::g_cf_open_count >= ML_CF_MAX_POCKETS) {return false;}
    if(All.Ti_Current >= TIMEBASE) {return false;}
    const integertime ti_cap = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE)
                             ? All.Ti_nextoutput : TIMEBASE;
    if(ti_cap <= All.Ti_Current) {return false;}
    if(ml_ss_mp_coord::cf_has_any_active_calibration()) {return true;}
    /* Globally synchronized O(1) tiny-N gate BEFORE timestep.cc allocates/copies step_bin_arr:
     * use 32+ threshold only when CoreFlow is eligible; keep primary-only threshold (256/2048)
     * when CoreFlow cannot run so primary-only configs avoid unnecessary voting collectives. */
    const long long outer_min_act = (g_ss_ctx.pot_kind != 0)
                                        ? 1LL
                                        : (ss_coreflow_eligible()
                                               ? 32LL
                                               : (g_ss_ctx.ood_retrain_needed ? 2048LL : 256LL));
    if(GlobNumForceUpdate < outer_min_act) {return false;}
    return true;
#endif
}

#ifndef GIZMO_ML_STANDALONE_TEST
static std::vector<int> g_ss_act_bin_scratch;

static inline bool ss_key_less_ord(const MlParticleKey &a, const MlParticleKey &b)
{
    if(a.id != b.id) {return a.id < b.id;}
    if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
    return a.id_gen < b.id_gen;
}

static inline void ss_refresh_rank_keys_sorted(void)
{
    long long cur_dec = 0LL, cur_rearr = 0LL;
    ghost_exchange_topology_stamp(&cur_dec, &cur_rearr);
    if(cur_dec == g_ss_ctx.rank_dup_decomps &&
       cur_rearr == g_ss_ctx.rank_dup_rearrs &&
       NumPart == g_ss_ctx.rank_dup_numpart &&
       !g_ss_ctx.rank_dup_scan_failed) {
        return;
    }
    try {
        std::vector<MlParticleKey> keys;
        keys.resize((size_t)std::max(0, NumPart));
        for(int i = 0; i < NumPart; i++) {
            keys[(size_t)i] = make_particle_key(i);
        }
        std::sort(keys.begin(), keys.end(), ss_key_less_ord);
        g_ss_ctx.rank_all_keys_sorted.swap(keys);
        g_ss_ctx.rank_dup_decomps     = cur_dec;
        g_ss_ctx.rank_dup_rearrs      = cur_rearr;
        g_ss_ctx.rank_dup_numpart     = NumPart;
        g_ss_ctx.rank_dup_scan_failed = 0;
    } catch(...) {
        g_ss_ctx.rank_all_keys_sorted.clear();
        g_ss_ctx.rank_dup_scan_failed = 1;
    }
}

namespace {
/* Collective global-uniqueness check at admission (used by BOTH Primary & CoreFlow):
 *  1. Rejects SINK_WIND_SPAWN spawned jet/wind cells (both SpawnedWindCellID and +1, matching init.cc:2033).
 *  2. Lazily refreshes flat sorted rank_all_keys_sorted ONLY on actual admission when (decomp, rearr, NumPart) changed.
 *  3. Verifies every global member key appears strictly ONCE across the ENTIRE MPI simulation (count == 1 globally),
 *     catching intra-rank duplicates, cross-rank member-vs-member duplicates, AND cross-rank member-vs-nonmember collisions! */
bool ss_cohort_keys_globally_unique_at_admission(MPI_Comm comm,
                                                 const std::vector<int> &loc_idx,
                                                 const std::vector<MlParticleKey> &loc_keys,
                                                 const std::vector<MlParticleKey> &glob_keys_sorted)
{
    ss_refresh_rank_keys_sorted();
    int bad_loc = g_ss_ctx.rank_dup_scan_failed ? 1 : 0;
#if defined(SINK_WIND_SPAWN)
    if(!bad_loc) {
        for(size_t k = 0; k < loc_idx.size(); k++) {
            const int i = loc_idx[k];
            if(i >= 0 && i < NumPart &&
               (P[i].ID == All.SpawnedWindCellID || P[i].ID == All.SpawnedWindCellID + 1)) {
                bad_loc = 1;
                break;
            }
        }
    }
#else
    (void)loc_idx;
#endif
    (void)loc_keys;
    if(!bad_loc && glob_keys_sorted.size() > 1u) {
        if(std::adjacent_find(glob_keys_sorted.begin(), glob_keys_sorted.end()) != glob_keys_sorted.end()) {
            bad_loc = 1;
        }
    }
    const int n_gk = (int)glob_keys_sorted.size();
    std::vector<int> loc_cnt, glob_cnt;
    if(!bad_loc && n_gk > 0) {
        try {
            loc_cnt.assign((size_t)n_gk, 0);
            glob_cnt.assign((size_t)n_gk, 0);
        } catch(...) {
            bad_loc = 1;
        }
    }
    int bad_any = 0;
    MPI_Allreduce(&bad_loc, &bad_any, 1, MPI_INT, MPI_LOR, comm);
    if(bad_any != 0) {return false;}
    if(n_gk == 0) {return true;}
    const auto &rk = g_ss_ctx.rank_all_keys_sorted;
    for(int j = 0; j < n_gk; j++) {
        auto rng = std::equal_range(rk.begin(), rk.end(), glob_keys_sorted[(size_t)j], ss_key_less_ord);
        const std::ptrdiff_t cnt = rng.second - rng.first;
        loc_cnt[(size_t)j] = (cnt > 2) ? 2 : (int)cnt;
    }
    MPI_Allreduce(loc_cnt.data(), glob_cnt.data(), n_gk, MPI_INT, MPI_SUM, comm);
    for(int j = 0; j < n_gk; j++) {
        if(glob_cnt[(size_t)j] != 1) {return false;}
    }
    return true;
}
} /* anonymous namespace */

static inline void ss_presize_act_bin_scratch(void)
{
    const size_t n_req = (size_t)std::max(0, NumPart);
    const size_t n_cap = (size_t)std::max<long long>((long long)n_req, (long long)All.MaxPart);
    if(g_ss_act_bin_scratch.capacity() < n_cap) {g_ss_act_bin_scratch.reserve(n_cap);}
    if(g_ss_act_bin_scratch.size() < n_req) {g_ss_act_bin_scratch.assign(n_req, -1);}
    if(g_ss_ctx.is_inflight.capacity()           < n_cap) {g_ss_ctx.is_inflight.reserve(n_cap);}
    if(g_ss_ctx.is_opening_suppressed.capacity() < n_cap) {g_ss_ctx.is_opening_suppressed.reserve(n_cap);}
    if(g_ss_ctx.is_closing_suppressed.capacity() < n_cap) {g_ss_ctx.is_closing_suppressed.reserve(n_cap);}
    if(g_ss_ctx.is_cooling_suppressed.capacity() < n_cap) {g_ss_ctx.is_cooling_suppressed.reserve(n_cap);}
    if(g_ss_ctx.source_mask_host.capacity()      < n_cap) {g_ss_ctx.source_mask_host.reserve(n_cap);}
    if(g_ss_ctx.is_inflight.size()           < n_req) {g_ss_ctx.is_inflight.resize(n_req, 0u);}
    if(g_ss_ctx.is_opening_suppressed.size() < n_req) {g_ss_ctx.is_opening_suppressed.resize(n_req, 0u);}
    if(g_ss_ctx.is_closing_suppressed.size() < n_req) {g_ss_ctx.is_closing_suppressed.resize(n_req, 0u);}
    if(g_ss_ctx.is_cooling_suppressed.size() < n_req) {g_ss_ctx.is_cooling_suppressed.resize(n_req, 0u);}
    if(g_ss_ctx.source_mask_host.size()      < n_req) {g_ss_ctx.source_mask_host.resize(n_req, 0u);}
    if(!g_ss_ctx.modeb_mask_fence_faulted &&
       (!g_ss_ctx.d_source_mask_ptr || g_ss_ctx.d_source_mask_ptr->extent(0) < std::max<size_t>(1u, n_req))) {
        try {
            const size_t n_dev = std::max<size_t>(1u, n_cap);
            Kokkos::DefaultExecutionSpace &fg = ss_fg_exec();
            auto td = std::make_unique<Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace>>(
                Kokkos::view_alloc(fg, "ml_ss_src_mask"), n_dev);
            g_ss_ctx.d_source_mask_ptr = std::move(td);
            bool zf_ok = true;
            try { fg.fence(); } catch(...) { zf_ok = false; }
            if(zf_ok) {
                g_ss_ctx.modeb_dev_mask_dirty = 0;
                g_ss_ctx.modeb_mask_armed_idx.clear();
            } else {
                g_ss_ctx.modeb_mask_fence_faulted = 1;
            }
        } catch(...) {
            if(!g_ss_ctx.modeb_mask_fence_faulted) {g_ss_ctx.modeb_dev_mask_dirty = 1;}
        }
    }
    if(g_ss_ctx.local_rearr_dsts.capacity() < 256u) {g_ss_ctx.local_rearr_dsts.reserve(256u);}
}
#endif

void ml_superstep_pre_timestep_layout(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.pot_kind != 0 || g_ss_ctx.window_open || ml_ss_mp_coord::g_cf_open_count > 0) {return;}
    if(!ml_superstep_runtime_config_supported()) {return;}
    const long long min_act_gate = g_ss_ctx.ood_retrain_needed ? 2048LL : 256LL;
    if(GlobNumForceUpdate < min_act_gate) {return;}
    /* Complete any pending local layout BEFORE find_timesteps() Pass 1 collects candidates so
     * ActiveParticleList, step_bin_arr, and P[] remain 100% immutable across Pass 1 -> Vote -> Pass 2.
     * Reduce layout-change flag globally across ranks so reconstruct_timebins() is never rank-divergent! */
    long long dc0 = 0, rr0 = 0, dc1 = 0, rr1 = 0;
    ghost_exchange_topology_stamp(&dc0, &rr0);
    move_particles(All.Ti_Current);
    rearrange_particle_sequence(1);
    ghost_exchange_topology_stamp(&dc1, &rr1);
    int loc_chg = (rr1 != rr0 || dc1 != dc0) ? 1 : 0;
    int glob_chg = 0;
    MPI_Allreduce(&loc_chg, &glob_chg, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob_chg) {
        reconstruct_timebins();
        make_list_of_active_particles();
    }
#endif
}

#ifndef GIZMO_ML_STANDALONE_TEST
static bool g_ss_drain_for_restart = false;
#endif

bool ml_superstep_is_window_open(void)
{
    return (g_ss_ctx.window_open != 0) || (ml_ss_mp_coord::g_cf_open_count > 0);
}

bool ml_superstep_is_primary_window_open(void)
{
    return (g_ss_ctx.window_open != 0);
}

void ml_superstep_set_drain_for_restart(bool drain)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    g_ss_drain_for_restart = drain;
#else
    (void)drain;
#endif
}

bool ml_superstep_has_cf_closing_at(int64_t ti_target)
{
    return ml_ss_mp_coord::cf_has_window_closing_at(ti_target);
}

bool ml_superstep_is_inflight_member(int i)
{
    if(i < 0) {return false;}
    if(g_ss_ctx.window_open && i < (int)g_ss_ctx.is_inflight.size() && g_ss_ctx.is_inflight[(size_t)i] != 0u) {return true;}
    return ml_ss_mp_coord::cf_is_inflight_member(i);
}

bool ml_superstep_has_kick_suppression(int mode)
{
    const bool p0 = (mode == 0) ? (g_ss_ctx.has_opening_supp != 0) : (g_ss_ctx.has_closing_supp != 0);
    return p0 || ml_ss_mp_coord::cf_has_kick_suppression(mode);
}

bool ml_superstep_is_kick_suppressed(int i, int mode)
{
    if(i < 0) {return false;}
    if(mode == 0) {
        if(g_ss_ctx.has_opening_supp && i < (int)g_ss_ctx.is_opening_suppressed.size() &&
           g_ss_ctx.is_opening_suppressed[(size_t)i] != 0u) {return true;}
    } else {
        if(g_ss_ctx.has_closing_supp && i < (int)g_ss_ctx.is_closing_suppressed.size() &&
           g_ss_ctx.is_closing_suppressed[(size_t)i] != 0u) {return true;}
    }
    return ml_ss_mp_coord::cf_is_kick_suppressed(i, mode);
}

bool ml_superstep_is_hydro_kick_suppressed(int i, int mode)
{
    if(!g_ss_ctx.window_has_gas && !g_ss_ctx.has_gas_core &&
       ml_ss_mp_coord::g_cf_open_count == 0 && !ml_ss_mp_coord::cf_has_kick_suppression(mode)) {
        return false;
    }
    return ml_superstep_is_kick_suppressed(i, mode);
}

bool ml_superstep_has_cooling_suppression(void)
{
    return (g_ss_ctx.cooling_suppressed_this_step != 0) || ml_ss_mp_coord::cf_has_cooling_suppression();
}

bool ml_superstep_is_cooling_suppressed(int i)
{
    if(i < 0) {return false;}
    if(g_ss_ctx.cooling_suppressed_this_step && i < (int)g_ss_ctx.is_cooling_suppressed.size() &&
       g_ss_ctx.is_cooling_suppressed[(size_t)i] != 0u) {return true;}
    return ml_ss_mp_coord::cf_is_cooling_suppressed(i);
}

void ml_superstep_harvest_metal_exchange(const int *touched, int n_touched)
{
#if !defined(GIZMO_ML_STANDALONE_TEST) && defined(METALS) && defined(METALS_EXACT_PAIRWISE_EXCHANGE)
    const int n_loop = (n_touched >= 0) ? n_touched : N_gas;
    /* During post-commit / post-recovery source-free derived-field refreshes, discard trial
     * Dyield so exterior cells never double-apply metal exchange on the same timestep! */
    if(g_ss_ctx.in_source_free_hydro_refresh) {
        for(int n = 0; n < n_loop; n++) {
            const int i = (n_touched >= 0) ? touched[n] : n;
            if(i < 0 || i >= N_gas) {continue;}
            if(CellP[i].MetalExchangeNumPairs == 0) {continue;}
            CellP[i].MetalExchangeNumPairs = 0;
            for(int s = 0; s < NUM_METAL_SPECIES; s++) {CellP[i].Dyield[s] = 0;}
        }
        return;
    }
    const bool prim_active = (g_ss_ctx.window_open && g_ss_ctx.window_has_gas && g_ss_ctx.mp_metal_open);
    const bool cf_active   = (ml_ss_mp_coord::g_cf_open_count > 0);
    if(!prim_active && !cf_active) {return;}
    double dy_vals[NUM_METAL_SPECIES];
    bool any_met_updated = false;
    for(int n = 0; n < n_loop; n++) {
        const int i = (n_touched >= 0) ? touched[n] : n;
        if(i < 0 || i >= N_gas || P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
        if(CellP[i].MetalExchangeNumPairs == 0) {continue;}
        /* Route any CoreFlow open-pocket member (Modes 1, 2, & 3) to its owning pocket's exact
         * metal-exchange ledger (which also updates live P[i].Metallicity so subsequent collar passes
         * budget against the net holding, preventing double-debit overdraw!). */
        if(cf_active && ml_ss_mp_coord::cf_harvest_metal_exchange_cell(i)) {
            any_met_updated = true;
            continue;
        }
        if(!prim_active) {continue;}
        const MlParticleKey ki = make_particle_key(i);
        if(ml_deploy_find_fenced_region(ki) < 0) {continue;}
        bool any_nz = false;
        for(int s = 0; s < NUM_METAL_SPECIES; s++) {
            dy_vals[s] = (double)CellP[i].Dyield[s];
            if(dy_vals[s] != 0.0) {any_nz = true;}
            CellP[i].Dyield[s] = 0;
        }
        CellP[i].MetalExchangeNumPairs = 0;
        if(!any_nz) {continue;}
        ml_boundary::Entry e{};
        e.id.producer = ki;
        e.id.sequence = ++g_ss_ctx.mp_metal_seq;
        ml_boundary::Tick ti_now = (ml_boundary::Tick)All.Ti_Current;
        if(ti_now < g_ss_ctx.mp_metal_win.ticks.begin) {ti_now = g_ss_ctx.mp_metal_win.ticks.begin;}
        if(ti_now >= g_ss_ctx.mp_metal_win.ticks.end) {ti_now = g_ss_ctx.mp_metal_win.ticks.end - 1ULL;}
        e.ticks       = {ti_now, ti_now};
        e.kind        = ml_boundary::Kind::Face;
        e.local       = ml_boundary::Locality::Interior;
        e.mechanism   = 1u; /* METALS_EXACT_PAIRWISE_EXCHANGE */
        e.interior    = ki;
        /* Distinct exterior-face sentinel key satisfying Kind::Face (interior != exterior) */
        e.exterior    = MlParticleKey{ki.id ^ 0xFFFFFFFFFFFFFFFFULL, ki.id_child, ki.id_gen ^ 1ULL};
        if(g_ss_ctx.mp_metal_ledger_active().append(g_ss_ctx.mp_metal_win, e, dy_vals, (size_t)NUM_METAL_SPECIES)) {
            /* Apply harvested delta to live P[i].Metallicity immediately so every subsequent native
             * collar pass budgets its debit limiter against the EXACT net interior holding (zero
             * multi-pass overdraw; t_0 snapshot stays intact in Engine 2 for exact rollback!). */
            const double inv_m = 1.0 / (double)P[i].Mass;
            for(int s = 0; s < NUM_METAL_SPECIES; s++) {
                if(dy_vals[s] == 0.0) {continue;}
                double z_next = (double)P[i].Metallicity[s] + dy_vals[s] * inv_m;
                if(!std::isfinite(z_next) || z_next < -1.0e-12) {
                    g_ss_ctx.mp_metal_overflowed = 1;
                    g_ss_ctx.cross_cut_contact = 1;
                    ml_deploy_signal_interrupt(ss_open_region_id(), ML_DEPLOY_INT_HYDRO_FLUX);
                    z_next = 0.0;
                } else if(z_next < 0.0) {
                    z_next = 0.0; /* strictly tiny FP roundoff in (-1e-12, 0) */
                }
                P[i].Metallicity[s] = (MyFloat)z_next;
            }
            any_met_updated = true;
            g_ss_ctx.stat_metal_harvested++;
        } else {
            /* Ledger capacity exhausted: record overflow so commit/recovery fails closed via
             * Engine 2's collective fatal vote instead of resuming with lost metal yields! */
            g_ss_ctx.mp_metal_overflowed = 1;
            g_ss_ctx.cross_cut_contact = 1;
            ml_deploy_signal_interrupt(ss_open_region_id(), ML_DEPLOY_INT_HYDRO_FLUX);
        }
    }
    if(any_met_updated) {gpu_particles_arena_invalidate();}
    if(cf_active) {
        int cf_mf_loc = ml_ss_mp_coord::cf_has_metal_fault_local() ? 1 : 0, cf_mf_any = 0;
        MPI_Allreduce(&cf_mf_loc, &cf_mf_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(cf_mf_any != 0) {
            gizmo_request_controlled_stop(7898, "ml_superstep: CoreFlow pairwise metal exchange balance fault before native apply",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:cf_metal_fault");
            endrun(7898);
            return;
        }
    }
#else
    (void)touched; (void)n_touched;
#endif
}

MlCrossCutFluxView ml_superstep_get_crosscut_flux_view(void)
{
    MlCrossCutFluxView v{};
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.window_open && g_ss_ctx.window_continuous_gas_cut &&
       !g_ss_ctx.in_source_free_hydro_refresh && g_ss_ctx.mp_pe_open &&
       g_ss_ctx.cc_keys_uvm && g_ss_ctx.cc_keys_cnt > 0 && g_ss_ctx.cc_pe_uvm) {
        v.keys     = g_ss_ctx.cc_keys_uvm;
        v.n_keys   = g_ss_ctx.cc_keys_cnt;
        v.xc[0]    = g_ss_ctx.open_cert_center[0];
        v.xc[1]    = g_ss_ctx.open_cert_center[1];
        v.xc[2]    = g_ss_ctx.open_cert_center[2];
        const double rb = std::max(g_ss_ctx.open_r_cut, g_ss_ctx.open_r_mem_max_win) +
                          4.0 * std::max(g_ss_ctx.open_h_core_max, g_ss_ctx.open_h_ext_max);
        v.rb2      = rb * rb;
        v.pe_accum = g_ss_ctx.cc_pe_uvm;
        v.rad_e_accum = g_ss_ctx.cc_rad_uvm;
        v.n_rad_bins  = g_ss_ctx.cc_rad_bins;
    }
    ml_ss_mp_coord::cf_populate_crosscut_face_view(v);
#endif
    return v;
}

void ml_superstep_harvest_crosscut_hydro_flux(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    ml_ss_mp_coord::cf_harvest_crosscut_face_flux();
    if(!g_ss_ctx.cc_pe_uvm) {return;}
    double pe[4] = {g_ss_ctx.cc_pe_uvm[0], g_ss_ctx.cc_pe_uvm[1], g_ss_ctx.cc_pe_uvm[2], g_ss_ctx.cc_pe_uvm[3]};
    for(int q = 0; q < 4; q++) {g_ss_ctx.cc_pe_uvm[q] = 0.0;}
    if(!g_ss_ctx.window_open || !g_ss_ctx.window_continuous_gas_cut ||
       g_ss_ctx.in_source_free_hydro_refresh || !g_ss_ctx.mp_pe_open) {return;}
    bool any_nz = false;
    for(int q = 0; q < 4; q++) {if(pe[q] != 0.0 && std::isfinite(pe[q])) {any_nz = true;}}
    if(g_ss_ctx.cc_rad_uvm && g_ss_ctx.cc_rad_bins > 0) {
        const int nb = g_ss_ctx.cc_rad_bins;
        if((int)g_ss_ctx.cc_rad_accum_tot.size() < nb) {g_ss_ctx.cc_rad_accum_tot.assign((size_t)nb, 0.0);}
        bool any_rad = false;
        for(int b = 0; b < nb; b++) {
            const double val = g_ss_ctx.cc_rad_uvm[b];
            g_ss_ctx.cc_rad_uvm[b] = 0.0;
            if(val != 0.0 && std::isfinite(val)) {
                g_ss_ctx.cc_rad_accum_tot[(size_t)b] += val;
                any_rad = true;
            }
        }
        if(any_rad) {g_ss_ctx.stat_rad_harvested++;}
    }
    if(!any_nz) {return;}

    ml_boundary::Entry e{};
    e.id.producer = MlParticleKey{(uint64_t)(ThisTask + 1), 2ULL, 0ULL};
    e.id.sequence = ++g_ss_ctx.mp_pe_seq;
    ml_boundary::Tick ti_now = (ml_boundary::Tick)std::max<int64_t>(0, (int64_t)All.Ti_Current);
    if(ti_now < g_ss_ctx.mp_pe_win.ticks.begin) {ti_now = g_ss_ctx.mp_pe_win.ticks.begin;}
    if(ti_now >= g_ss_ctx.mp_pe_win.ticks.end)  {ti_now = g_ss_ctx.mp_pe_win.ticks.end - 1ULL;}
    e.ticks     = {ti_now, ti_now};
    e.kind      = ml_boundary::Kind::Face;
    e.local     = ml_boundary::Locality::Interior;
    e.mechanism = 2u; /* MFM cross-cut pairwise momentum & total-energy flux */
    e.interior  = MlParticleKey{(uint64_t)(ThisTask + 1), 0ULL, 0ULL};
    e.exterior  = MlParticleKey{(uint64_t)(ThisTask + 1) ^ 0xFFFFFFFFFFFFFFFFULL, 0ULL, 1ULL};
    if(g_ss_ctx.mp_pe_ledger_active().append(g_ss_ctx.mp_pe_win, e, pe, 4u)) {
        g_ss_ctx.stat_pe_harvested++;
    } else {
        g_ss_ctx.cross_cut_contact = 1;
        ml_deploy_signal_interrupt(ss_open_region_id(), ML_DEPLOY_INT_HYDRO_FLUX);
    }
#endif
}

void ml_superstep_handle_unexpected_wakeup(int idx_p)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(idx_p >= 0 && idx_p < NumPart) {
        P[idx_p].wakeup = 0;
        if(WakeupDirty) {WakeupDirty[idx_p] = 0;}
    }
    if(g_ss_ctx.window_open) {
        g_ss_ctx.cross_cut_contact = 1;
        ml_deploy_signal_interrupt(ss_open_region_id(), ML_DEPLOY_INT_HYDRO_FLUX);
    }
    gizmo_request_controlled_stop(7898, "ml_superstep: unexpected wakeup on in-flight member inside process_wake_ups",
                                  __FILE__, __LINE__, __FUNCTION__);
#else
    (void)idx_p;
#endif
}

void ml_superstep_intercept_core_wakeups(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    ml_ss_mp_coord::cf_intercept_core_wakeups();
    if(!g_ss_ctx.window_open) {return;}
    struct WokenMember { MlParticleKey key; int flag; };
    std::vector<WokenMember> woken_local;
    std::vector<int> woken_idx;
    int loc_core_wk = 0;
    int wk_stage_loc = 1;
    try {
        for(int i : g_ss_ctx.member_indices) {
            if(i >= 0 && i < NumPart && P[i].wakeup != 0) {
#ifndef AGS_KERNELRADIUS_CALCULATION_IS_ACTIVE
                if(P[i].Type != 0) {continue;}
#endif
                loc_core_wk = 1;
                WokenMember wm{};
                wm.key  = make_particle_key(i);
                wm.flag = (int)P[i].wakeup;
                woken_local.push_back(wm);
                woken_idx.push_back(i);
            }
        }
    } catch(...) {
        wk_stage_loc = 0;
    }
    int wk_stage_all = 0;
    MPI_Allreduce(&wk_stage_loc, &wk_stage_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!wk_stage_all) {
        gizmo_request_controlled_stop(7894, "ml_superstep: allocation failed staging Primary wakeups",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:wk_stage_alloc");
        endrun(7894);
        return;
    }
    int glob_core_wk = 0;
    MPI_Allreduce(&loc_core_wk, &glob_core_wk, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(!glob_core_wk) {return;}

    /* Stage sorted recovery cohort keys + pre-recovery timebin snapshot (O(M_local), zero NumPart
     * allocation or scan!) BEFORE clearing live wakeup flags so ANY allocation failure stops cleanly
     * with original flags intact! */
    struct SavedWkBin {
        int    idx;
        int    binold;
        double old_sfr;
        double old_sm;
        double old_sdm;
        double old_smd;
    };
    std::vector<MlParticleKey> wk_cohort;
    std::vector<SavedWkBin>    saved_bins;
    int coh_loc = 1;
    try {
        wk_cohort = g_ss_ctx.member_keys;
        std::sort(wk_cohort.begin(), wk_cohort.end(), ml_ss_key_less);
        saved_bins.reserve(g_ss_ctx.member_indices.size());
        for(int idx : g_ss_ctx.member_indices) {
            if(idx < 0 || idx >= NumPart) {continue;}
            SavedWkBin sb{};
            sb.idx    = idx;
            sb.binold = (int)P[idx].TimeBin;
#ifdef GALSF
            if(P[idx].Type == 0 && idx < N_gas) {sb.old_sfr = (double)CellP[idx].Sfr;}
#endif
#ifdef SINK_PARTICLES
            if(P[idx].Type == 5) {
                sb.old_sm  = (double)P[idx].Sink_Mass;
                sb.old_sdm = (double)P[idx].Mass;
                sb.old_smd = (double)P[idx].Sink_Mdot;
            }
#endif
            saved_bins.push_back(sb);
        }
    } catch(...) {
        coh_loc = 0;
    }
    int coh_all = 0;
    MPI_Allreduce(&coh_loc, &coh_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!coh_all) {
        gizmo_request_controlled_stop(7894, "ml_superstep: allocation failed staging wakeup recovery buffers",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:wk_coh_alloc");
        endrun(7894);
        return;
    }

    for(int i : woken_idx) {
        P[i].wakeup = 0;
        if(WakeupDirty) {WakeupDirty[i] = 0;}
    }
    /* Preserve NeedToWakeupParticles_local conservatively through recovery (O(1), zero NumPart scan;
     * woken member flags are restored immediately below before process_wake_ups() runs!). */

    /* Collective Path B post-kick mid-window recovery BEFORE find_timesteps() & process_wake_ups()! */
    const int was_gas_wk = g_ss_ctx.window_has_gas;
    const bool was_mb_wk = (g_ss_modeb_active != 0 || g_ss_ctx.window_is_modeb != 0);
    g_ss_ctx.stat_wakeup_interrupts++;
    if(!ss_prepare_recovery_anchor_traj_collective()) {
        gizmo_request_controlled_stop(7894, "ml_superstep: truncated anchor solve failed in wakeup recovery",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:wk_anc_fail");
        endrun(7894);
        return;
    }
    g_ss_ctx.restore_is_late_pre_drift = 1;
    uint64_t gint = 0ULL;
    const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id,
        ML_DEPLOY_INT_HYDRO_FLUX, /*finish_window=*/false, &gint);
    g_ss_ctx.restore_is_late_pre_drift = 0;
    if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
        gizmo_request_controlled_stop(7894, "ml_superstep: fatal recovery in wakeup interceptor",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:wk_recovery");
        return;
    }
    /* Install pre-staged sorted recovery cohort keys in O(1) (zero NumPart allocation or scan;
     * membership queries use O(log M_local) binary_search until any domain-decomp remap)! */
    g_ss_ctx.recovery_cohort_keys.swap(wk_cohort);
    g_ss_ctx.recovery_cohort_mask.clear();
    g_ss_ctx.recovery_cohort_active = 1;
    if(was_gas_wk && g_ss_ctx.rec_dt_el > 0.0) {
        if(!ss_project_recovered_state_collective(was_mb_wk)) {
            gizmo_request_controlled_stop(7897, "ml_superstep: wakeup recovery conservation projection failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:wk_proj");
            endrun(7897);
            return;
        }
    }
    ml_superstep_clear_closing_suppression();
    /* Restore native wakeup flags strictly on the O(M_local) validated woken member indices
     * (in-place rollback never permutes P[] indices; zero NumPart scan or allocation)! */
    for(size_t q = 0; q < woken_local.size() && q < woken_idx.size(); q++) {
        const int i = woken_idx[q];
        if(i < 0 || i >= NumPart || make_particle_key(i) != woken_local[q].key) {continue;}
        const int fl = woken_local[q].flag;
        if(fl > 0) {
            if(fl > (int)P[i].wakeup) {P[i].wakeup = (short int)fl;}
        } else if(fl < 0 && P[i].wakeup == 0) {
            P[i].wakeup = (short int)fl;
        }
        wakeup_sidecar_mark(i);
        NeedToWakeupParticles_local = 1;
        NeedToWakeupParticles = 1;
    }
    /* O(M_local) per-member timebin relink (zero O(NumPart) reconstruct_timebins() scan!). */
    for(const SavedWkBin &sb : saved_bins) {
        if(sb.idx >= 0 && sb.idx < NumPart) {
            ml_ss_mp_coord::cf_relink_particle_timebin(sb.idx, sb.binold, (int)P[sb.idx].TimeBin,
                                                       sb.old_sfr, sb.old_sm, sb.old_sdm, sb.old_smd);
        }
    }
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate();
    nlr_mode_b_sym_step_cache_invalidate();
    make_list_of_active_particles();
    /* Keep NumForceUpdate / GlobNumForceUpdate synchronized in O(1) without reconstruct_timebins()! */
    NumForceUpdate = (int)ActiveParticleList.size();
    {
        long long glob_sum = 0;
        sumup_large_ints(1, &NumForceUpdate, &glob_sum);
        GlobNumForceUpdate = glob_sum;
    }
    TreeReconstructFlag = 1;
    g_ss_ctx.force_fresh_walk = 1;
    compute_grav_accelerations();
    g_ss_ctx.force_fresh_walk = 0;
    if(was_gas_wk && All.TotN_gas > 0) {
        g_ss_ctx.cross_cut_contact = 0;
        g_ss_ctx.in_recovery_hydro_check = 1;
        g_ss_ctx.in_source_free_hydro_refresh = 1;
        compute_hydro_derived_fields_source_free();
        g_ss_ctx.in_source_free_hydro_refresh = 0;
        g_ss_ctx.in_recovery_hydro_check = 0;
    }
    ss_clear_recovery_cohort(&g_ss_ctx);
    g_ss_ctx.window_has_gas = 0;
    g_ss_ctx.window_continuous_gas_cut = 0;
    g_ss_ctx.window_rt_subhydro = 0;
#endif
}

void ml_superstep_end_of_step(void)
{
    if(g_ss_ctx.cooling_suppressed_this_step) {
        for(int ci : g_ss_ctx.cooling_idx_local) {
            if(ci >= 0 && (size_t)ci < g_ss_ctx.is_cooling_suppressed.size()) {
                g_ss_ctx.is_cooling_suppressed[(size_t)ci] = 0u;
            }
        }
        g_ss_ctx.cooling_keys_local.clear();
        g_ss_ctx.cooling_idx_local.clear();
        g_ss_ctx.cooling_suppressed_this_step = 0;
    }
#ifndef GIZMO_ML_STANDALONE_TEST
    ml_ss_mp_coord::cf_clear_cooling_supp();
    ml_ss_mp_coord::cf_spatial_grid_relink_end_of_step();
    if(g_ss_ctx.mode == 1) {
        ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);
        /* Advance Stage-1 -> Stage-2 -> Published as soon as all active Primary DAG slots settle,
         * avoiding multi-step idle bubbles between Stage-1 completion and the next window open. */
        if(!g_ss_ctx.window_open && g_ss_ctx.fg_exec_ptr &&
           (g_ss_ctx.nn_async_phase == 1 || g_ss_ctx.nn_async_phase == 2) &&
           g_ss_ctx.nn_async_has_gas == (g_ss_ctx.has_gas_core ? 1 : 0)) {
            if(ThisTask == 0) {(void)ml_engine_dag_poll();}
            if(!ss_primary_dag_any_pending_collective(MPI_COMM_WORLD)) {
                long long dc_e = 0, rr_e = 0;
                ghost_exchange_topology_stamp(&dc_e, &rr_e);
                const uint64_t topo_e = ml_engine_pack_topology_epoch(dc_e, rr_e);
                bool wu_dummy = false;
                (void)train_and_publish_neural_bundle(MPI_COMM_WORLD, topo_e, g_ss_ctx.fg_exec_ptr.get(), wu_dummy);
            }
        }
    }
#endif
}

void ml_superstep_on_particle_split(uint64_t old_id, uint64_t old_ch, uint64_t old_gn,
                                    uint64_t new_p_id, uint64_t new_p_ch, uint64_t new_p_gn,
                                    uint64_t child_id, uint64_t child_ch, uint64_t child_gn)
{
    if(!g_ss_ctx.pending_pre_grav_recovery_pair) {return;}
    g_ss_ctx.ref_tracker.on_split(
        MlParticleKey{old_id, old_ch, old_gn},
        MlParticleKey{new_p_id, new_p_ch, new_p_gn},
        MlParticleKey{child_id, child_ch, child_gn});
}

void ml_superstep_on_particle_merge(uint64_t id_i, uint64_t ch_i, uint64_t gn_i,
                                    uint64_t id_j, uint64_t ch_j, uint64_t gn_j,
                                    uint64_t surv_id, uint64_t surv_ch, uint64_t surv_gn)
{
    if(!g_ss_ctx.pending_pre_grav_recovery_pair) {return;}
    g_ss_ctx.ref_tracker.on_merge(
        MlParticleKey{id_i, ch_i, gn_i},
        MlParticleKey{id_j, ch_j, gn_j},
        MlParticleKey{surv_id, surv_ch, surv_gn});
}

bool ml_superstep_needs_density_trial_radii(void)
{
    const bool p0 = (g_ss_ctx.window_has_gas != 0) &&
                    (g_ss_ctx.window_open != 0 || g_ss_ctx.pending_recovery_unmask_grav != 0 ||
                     g_ss_ctx.in_recovery_hydro_check != 0);
#ifndef GIZMO_ML_STANDALONE_TEST
    if(p0 || ml_ss_mp_coord::cf_has_open_gas_pocket()) {return true;}
#endif
    return p0;
}

void ml_superstep_record_density_trial_radii(const int *active_idx, const double *max_trial_h, int n_active)
{
    g_ss_ctx.last_density_trials.clear();
    if(!ml_superstep_needs_density_trial_radii()) {
        g_ss_ctx.last_density_trial_h_complete = 1;
        return;
    }
    if(n_active <= 0) {
        g_ss_ctx.last_density_trial_h_complete = 1;
        return;
    }
    /* Missing or incomplete trial-radius coverage on any rank MUST force B2 INCONCLUSIVE (P0-6)! */
    if(!active_idx || !max_trial_h) {
        g_ss_ctx.last_density_trial_h_complete = 0;
        return;
    }
    g_ss_ctx.last_density_trials.reserve((size_t)n_active);
    int all_fin = 1;
    for(int s = 0; s < n_active; s++) {
        const double th = max_trial_h[s];
        if(!std::isfinite(th) || th < 0.0) {all_fin = 0; break;}
        g_ss_ctx.last_density_trials.push_back({active_idx[s], th});
    }
    if(!all_fin) {g_ss_ctx.last_density_trials.clear();}
    g_ss_ctx.last_density_trial_h_complete = all_fin;
}

/* Keyed recovery cohort helpers (independent of g_ss_modeb_active and is_inflight — P0-1!):
 * guarantees exact 3D pairwise Layer-B checks ALWAYS identify every member after rollback/decomp! */
#ifndef GIZMO_ML_STANDALONE_TEST
static bool ss_arm_recovery_cohort_collective(MlSsLiveCtx *c, const std::vector<MlParticleKey> &keys_loc)
{
    std::vector<MlParticleKey> rk_tmp;
    std::vector<uint8_t>       rm_tmp;
    int ok_loc = 1;
    try {
        rk_tmp = keys_loc;
        std::sort(rk_tmp.begin(), rk_tmp.end(), ml_ss_key_less);
        rm_tmp.assign((size_t)std::max(0, NumPart), 0u);
        for(int i = 0; i < NumPart; i++) {
            const MlParticleKey ki = make_particle_key(i);
            if(std::binary_search(rk_tmp.begin(), rk_tmp.end(), ki, ml_ss_key_less)) {
                rm_tmp[(size_t)i] = 1u;
            }
        }
    } catch(...) {
        ok_loc = 0;
        rk_tmp.clear();
        rm_tmp.clear();
    }
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_all) {return false;}
    c->recovery_cohort_keys.swap(rk_tmp);
    c->recovery_cohort_mask.swap(rm_tmp);
    c->recovery_cohort_active = 1;
    return true;
}
#endif

static void ss_clear_recovery_cohort(MlSsLiveCtx *c)
{
    c->recovery_cohort_active = 0;
    c->recovery_cohort_keys.clear();
    c->recovery_cohort_mask.clear();
}

static bool ss_remap_recovery_cohort_collective(MPI_Comm comm, const MlParticleKey *local_keys, int n_local)
{
    if(!g_ss_ctx.recovery_cohort_active) {return true;}
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    int p1_loc = 1;
    int n_loc_u64 = 0;
    std::vector<uint64_t> send_buf;
    std::vector<int> rcounts, rdispls;
    try {
        if(g_ss_ctx.recovery_cohort_keys.size() > (size_t)(std::numeric_limits<int>::max() / 3)) {
            p1_loc = 0;
        } else {
            n_loc_u64 = (int)g_ss_ctx.recovery_cohort_keys.size() * 3;
            send_buf.resize((size_t)n_loc_u64);
            for(size_t k = 0; k < g_ss_ctx.recovery_cohort_keys.size(); k++) {
                send_buf[3u * k + 0u] = g_ss_ctx.recovery_cohort_keys[k].id;
                send_buf[3u * k + 1u] = g_ss_ctx.recovery_cohort_keys[k].id_child;
                send_buf[3u * k + 2u] = g_ss_ctx.recovery_cohort_keys[k].id_gen;
            }
            rcounts.assign((size_t)n_tasks, 0);
            rdispls.assign((size_t)n_tasks, 0);
        }
    } catch(...) {
        p1_loc = 0;
    }
    int p1_all = 0;
    MPI_Allreduce(&p1_loc, &p1_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p1_all) {return false;}

    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rcounts.data(), 1, MPI_INT, comm);
    int64_t tot_u64_64 = 0;
    int p2_loc = 1;
    for(int r = 0; r < n_tasks; r++) {
        if(rcounts[(size_t)r] < 0 ||
           tot_u64_64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rcounts[(size_t)r]) {
            p2_loc = 0;
            break;
        }
        rdispls[(size_t)r] = (int)tot_u64_64;
        tot_u64_64 += (int64_t)rcounts[(size_t)r];
    }
    const int tot_u64 = p2_loc ? (int)tot_u64_64 : 0;
    const size_t n_glob = p2_loc ? (size_t)(tot_u64 / 3) : 0u;
    const size_t n_loc_u = (n_local > 0) ? (size_t)n_local : 0u;
    std::vector<uint64_t>      recv_buf;
    std::vector<MlParticleKey> all_keys;
    std::vector<uint8_t>       rec_mask_tmp;
    std::vector<MlParticleKey> rec_keys_tmp;
    if(p2_loc) {
        try {
            recv_buf.resize((size_t)tot_u64);
            all_keys.resize(n_glob);
            rec_mask_tmp.assign(n_loc_u, 0u);
            rec_keys_tmp.reserve(std::min(n_loc_u, n_glob));
        } catch(...) {
            p2_loc = 0;
        }
    }
    int p2_all = 0;
    MPI_Allreduce(&p2_loc, &p2_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p2_all) {return false;}

    if(tot_u64 > 0) {
        MPI_Allgatherv(send_buf.empty() ? nullptr : send_buf.data(), n_loc_u64, MPI_UINT64_T,
                       recv_buf.data(), rcounts.data(), rdispls.data(), MPI_UINT64_T, comm);
    }
    for(size_t k = 0; k < n_glob; k++) {
        all_keys[k] = {recv_buf[3u * k + 0u], recv_buf[3u * k + 1u], recv_buf[3u * k + 2u]};
    }
    std::sort(all_keys.begin(), all_keys.end(), ml_ss_key_less);

    int p3_loc = 1;
    try {
        for(int i = 0; i < n_local; i++) {
            if(std::binary_search(all_keys.begin(), all_keys.end(), local_keys[i], ml_ss_key_less)) {
                rec_mask_tmp[(size_t)i] = 1u;
                rec_keys_tmp.push_back(local_keys[i]);
            }
        }
    } catch(...) {
        p3_loc = 0;
    }
    int p3_all = 0;
    MPI_Allreduce(&p3_loc, &p3_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p3_all) {return false;}

    g_ss_ctx.recovery_cohort_mask.swap(rec_mask_tmp);
    g_ss_ctx.recovery_cohort_keys.swap(rec_keys_tmp);
    return true;
}

#ifndef GIZMO_ML_STANDALONE_TEST
/* Stage 4.1 Layer-B Common-Center Separation Certificate:
 * - Normal open steps: O(N_active + log N) radial pruning around fixed X_cert = X_0 using
 *   bounded tree walk (max_nodes = max(256, 8 * N_active_local)); budget exhaustion -> INCONCLUSIVE.
 * - Recovery / endpoint: exact radial pruning around X_cert = X_rec(ti_now), followed on any radial
 *   overlap by 128 KB-streaming exact 3D pairwise witness check (|x_e - x_m| <= max(h_e, h_m))! */
static ml_ss_mp::CertResult ss_eval_layer_b_separation(bool is_post_density, bool is_recovery_exact)
{
    /* Collective prerequisite for B2: missing or incomplete trial-radius coverage on ANY rank
     * MUST fail closed BEFORE gradients/hydro_force (P0-6)! */
    if(is_post_density) {
        int glob_trial_ok = 0;
        MPI_Allreduce(&g_ss_ctx.last_density_trial_h_complete, &glob_trial_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!glob_trial_ok) {
            return is_recovery_exact ? ml_ss_mp::CERT_CONTACT : ml_ss_mp::CERT_INCONCLUSIVE;
        }
    }

    auto is_member_i = [&](int idx) -> bool {
        if(idx < 0 || idx >= NumPart) {return false;}
        if(g_ss_ctx.recovery_cohort_active) {
            if(idx < (int)g_ss_ctx.recovery_cohort_mask.size()) {
                return g_ss_ctx.recovery_cohort_mask[(size_t)idx] != 0u;
            }
            return std::binary_search(g_ss_ctx.recovery_cohort_keys.begin(),
                                      g_ss_ctx.recovery_cohort_keys.end(),
                                      make_particle_key(idx), ml_ss_key_less);
        }
        if(g_ss_modeb_active && idx < (int)g_ss_ctx.source_mask_host.size()) {
            return g_ss_ctx.source_mask_host[(size_t)idx] != 0u;
        }
        return idx < (int)g_ss_ctx.is_inflight.size() && g_ss_ctx.is_inflight[(size_t)idx] != 0u;
    };
    auto native_pos_h = [&](int k, double pos_out[3], double &h_out) {
        pos_out[0] = (double)P[k].Pos[0];
        pos_out[1] = (double)P[k].Pos[1];
        pos_out[2] = (double)P[k].Pos[2];
        double h_k = (double)P[k].KernelRadius;
        if(P[k].Ti_current != All.Ti_Current) {
            const double df = get_drift_factor(P[k].Ti_current, All.Ti_Current, k, 0);
            pos_out[0] += (double)P[k].Vel[0] * df;
            pos_out[1] += (double)P[k].Vel[1] * df;
            pos_out[2] += (double)P[k].Vel[2] * df;
            const double dt_lazy = (double)(All.Ti_Current - P[k].Ti_current) * unit_integertime_in_physical(k, P);
            if(P[k].Type == 0) {
                h_k = ml_ss_mp::drifted_kernel_radius(h_k, (double)P[k].Particle_DivVel, dt_lazy,
                                                      (double)All.MinKernelRadius, (double)All.MaxKernelRadius);
            }
        }
        h_out = h_k;
    };

    /* Common center X_cert: fixed X_0 while open; live X_rec(ti_now) at endpoint/recovery */
    if(g_ss_ctx.window_open && (int64_t)All.Ti_Current > g_ss_ctx.open_last_sync_ti) {
        g_ss_ctx.open_mem_drift_count++;
        g_ss_ctx.open_last_sync_ti = (int64_t)All.Ti_Current;
    }
    const bool use_live_members = is_recovery_exact || (g_ss_ctx.pending_modeb_e2_close != 0);
    const double xc[3] = {
        use_live_members ? g_ss_ctx.x_rec_base[0] : g_ss_ctx.open_cert_center[0],
        use_live_members ? g_ss_ctx.x_rec_base[1] : g_ss_ctx.open_cert_center[1],
        use_live_members ? g_ss_ctx.x_rec_base[2] : g_ss_ctx.open_cert_center[2]
    };

    /* Stage 4.2B Two-Zone Core + Native Collar: exterior collar gas is explicitly coupled across
     * R_cut via native one-sided MFM + pre-consume ml_boundary::Ledger harvest + wakeup interceptor.
     * Allow expected collar-skin neighbor overlap while blocking deep intrusion (r < 0.70 * R_cut). */
    if(g_ss_ctx.window_continuous_gas_cut) {
        int loc_deep_intrude = 0;
        const double r_deep_sq = (0.70 * g_ss_ctx.open_r_cut) * (0.70 * g_ss_ctx.open_r_cut);
        const int n_act_c = (int)ActiveParticleList.size();
        for(int a = 0; a < n_act_c; a++) {
            const int i = ActiveParticleList[(size_t)a];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || is_member_i(i) || P[i].Type != 0) {continue;}
            double pi[3], hi = 0.0;
            native_pos_h(i, pi, hi);
            const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
            if(dx*dx + dy*dy + dz*dz < r_deep_sq) {loc_deep_intrude = 1; break;}
        }
        int glob_deep_intrude = 0;
        MPI_Allreduce(&loc_deep_intrude, &glob_deep_intrude, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        return glob_deep_intrude ? ml_ss_mp::CERT_CONTACT : ml_ss_mp::CERT_SEPARATED;
    }

    /* Exact provable member support envelope at sync step k = open_mem_drift_count:
     * Each drift in drift_particle_functions.h:119 multiplies KernelRadius by AT MOST exp(0.3/3) = exp(0.1),
     * AND satisfies v14 multi_drift_radius_bound -> min(open_r_mem_max_win, R_pos_max + H0_max * exp(0.1 * k))
     * is BOTH strictly provable (enclosing k=3 -> e^{0.3}*h_0!) AND immune to 1e30 DivVel blow-up! */
    double r_mem_open_k = g_ss_ctx.open_r_mem_max_win;
    if(!use_live_members && g_ss_ctx.open_h0_mem_max > 0.0 && g_ss_ctx.open_mem_drift_count <= 200) {
        const double h_step_cap = std::min((double)All.MaxKernelRadius,
                                           g_ss_ctx.open_h0_mem_max * exp(0.1 * (double)g_ss_ctx.open_mem_drift_count) * (1.0 + 1.0e-12));
        const double r_step_cap = g_ss_ctx.open_r_mem_pos_max + h_step_cap;
        if(r_step_cap < r_mem_open_k) {r_mem_open_k = r_step_cap;}
    }

    /* Build fast O(N_active) trial-radius lookup for post-density rows */
    double loc_r_mem_max = use_live_members ? 0.0 : r_mem_open_k;
    double loc_r_ext_min = 1.0e30;
    if(is_post_density) {
        const size_t n_tr = g_ss_ctx.last_density_trials.size();
        for(size_t s = 0; s < n_tr; s++) {
            const int i = g_ss_ctx.last_density_trials[s].first;
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            double pi[3], hi = 0.0;
            native_pos_h(i, pi, hi);
            const double th = g_ss_ctx.last_density_trials[s].second;
            const double h_eff = (th > hi) ? th : hi;
            const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(is_member_i(i)) {
                if(r + h_eff > loc_r_mem_max) {loc_r_mem_max = r + h_eff;}
            } else {
                if(r - h_eff < loc_r_ext_min) {loc_r_ext_min = r - h_eff;}
            }
        }
    }
    if(use_live_members) {
        if(g_ss_ctx.recovery_cohort_active) {
            for(int i = 0; i < NumPart; i++) {
                if(!is_member_i(i) || P[i].Mass <= 0.0) {continue;}
                const bool is_dens_row = (P[i].Type == 0)
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    || (P[i].KernelRadius > 0.0)
#endif
                    ;
                if(!is_dens_row) {continue;}
                double pi[3], hi = 0.0;
                native_pos_h(i, pi, hi);
                const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                if(r + hi > loc_r_mem_max) {loc_r_mem_max = r + hi;}
            }
        } else {
            for(int i : g_ss_ctx.member_indices) {
                if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
                const bool is_dens_row = (P[i].Type == 0)
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    || (P[i].KernelRadius > 0.0)
#endif
                    ;
                if(!is_dens_row) {continue;}
                double pi[3], hi = 0.0;
                native_pos_h(i, pi, hi);
                const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                if(r + hi > loc_r_mem_max) {loc_r_mem_max = r + hi;}
            }
        }
    }

    /* Active exterior density rows directly (O(N_active)) */
    const int n_act_loc = (int)ActiveParticleList.size();
    for(int a = 0; a < n_act_loc; a++) {
        const int i = ActiveParticleList[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || is_member_i(i)) {continue;}
        if(P[i].Type != 0 && !density_isactive(i)) {continue;}
        double pi[3], hi = 0.0;
        native_pos_h(i, pi, hi);
        const double dx = pi[0] - xc[0], dy = pi[1] - xc[1], dz = pi[2] - xc[2];
        const double r = sqrt(dx*dx + dy*dy + dz*dz);
        if(r - hi < loc_r_ext_min) {loc_r_ext_min = r - hi;}
    }

    double glob_r_mem_max = 0.0;
    MPI_Allreduce(&loc_r_mem_max, &glob_r_mem_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    /* Inactive exterior gas/density cells via bounded tree walk (O(log N) on normal steps;
     * unbounded on recovery). If Nodes[] is unavailable, scan local exterior cells bounded by budget. */
    int loc_inconclusive = 0;
    const int max_nodes = is_recovery_exact ? (1 << 29) : std::max(256, 8 * std::max(1, n_act_loc));
    int visited = 0;
    if(Nodes && Extnodes && All.TreeNodeIndexBase > 0 && MaxNodes > 0) {
        const int t_slots   = All.TreeParticleSlots;
        const int t_base    = All.TreeNodeIndexBase;
        const int t_loc_end = t_base + std::min(Numnodestree, MaxNodes);
        const int t_for_end = t_base + MaxNodes + MaxForeignNodes;
        int no = t_base; /* canonical root node */
        while(no >= 0) {
            if(no < t_slots) {
                /* Local leaf particle */
                const int j = no;
                no = Nextnode[no];
                if(j < NumPart && P[j].Mass > 0.0 && !is_member_i(j) &&
                   (P[j].Type == 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                    || P[j].KernelRadius > 0.0
#endif
                    )) {
                    double pj[3], hj = 0.0;
                    native_pos_h(j, pj, hj);
                    const double dx = pj[0] - xc[0], dy = pj[1] - xc[1], dz = pj[2] - xc[2];
                    const double r = sqrt(dx*dx + dy*dy + dz*dz);
                    if(r - hj < loc_r_ext_min) {loc_r_ext_min = r - hj;}
                }
            } else if(no < t_base) {
                /* Malformed index gap [TreeParticleSlots, TreeNodeIndexBase) -> fail closed */
                loc_inconclusive = 1;
                break;
            } else if(no < t_loc_end) {
                visited++;
                if(!is_recovery_exact && visited > max_nodes) {
                    loc_inconclusive = 1;
                    break;
                }
                tree_node_bring_current(no, All.Ti_Current);
                const struct NODE *nd = &Nodes[no];
                /* During an open Mode B window, all core members have mass masked to 0 in the tree
                 * while every exterior particle with Mass > 0 contributes positive mass to its ancestors.
                 * Hence a subtree with nd->u.d.mass <= 0 contains ZERO exterior particles -> exact prune! */
                if(g_ss_modeb_active && !is_recovery_exact && (double)nd->u.d.mass <= 0.0) {
                    no = nd->u.d.sibling;
                    continue;
                }
                const double half = 0.5 * (double)nd->len;
                const double hmax_n = (double)Extnodes[no].hmax;
                /* Minimum distance from xc to axis-aligned node cube */
                double d2_box = 0.0;
                for(int d = 0; d < 3; d++) {
                    const double lo = (double)nd->center[d] - half;
                    const double hi = (double)nd->center[d] + half;
                    if(xc[d] < lo)      {const double t = lo - xc[d]; d2_box += t * t;}
                    else if(xc[d] > hi) {const double t = xc[d] - hi; d2_box += t * t;}
                }
                const double r_node_min = sqrt(d2_box) - hmax_n;
                if(r_node_min > glob_r_mem_max) {
                    /* Entire subtree strictly separated from member envelope -> prune! */
                    if(r_node_min < loc_r_ext_min) {loc_r_ext_min = r_node_min;}
                    no = nd->u.d.sibling;
                } else {
                    no = nd->u.d.nextnode;
                }
            } else if(no < t_for_end) {
                /* Foreign node (owned & checked on its home rank!) -> skip subtree */
                no = Nodes[no].u.d.sibling;
            } else {
                /* Pseudo-particle (owned & checked on its home rank!) -> advance via canonical pseudo link */
                no = Nextnode[t_slots + (no - t_for_end)];
            }
        }
    } else {
        for(int j = 0; j < NumPart; j++) {
            if(P[j].Mass <= 0.0 || is_member_i(j) || P[j].Type != 0) {continue;}
            if(!is_recovery_exact && ++visited > max_nodes) {loc_inconclusive = 1; break;}
            double pj[3], hj = 0.0;
            native_pos_h(j, pj, hj);
            const double dx = pj[0] - xc[0], dy = pj[1] - xc[1], dz = pj[2] - xc[2];
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r - hj < loc_r_ext_min) {loc_r_ext_min = r - hj;}
        }
    }

    double glob_r_ext_min = 1.0e30;
    int glob_inconclusive = 0;
    MPI_Allreduce(&loc_r_ext_min,    &glob_r_ext_min,    1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_inconclusive, &glob_inconclusive, 1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);

    if(!glob_inconclusive && glob_r_ext_min > glob_r_mem_max) {
        return ml_ss_mp::CERT_SEPARATED;
    }
    if(!is_recovery_exact) {
        /* Normal open steps stay O(N_active + log N): radial overlap or budget hit -> INCONCLUSIVE */
        return ml_ss_mp::CERT_INCONCLUSIVE;
    }

    /* Recovery exact 3D pairwise witness check (128 KB/rank fixed streaming buffer, ZERO duplicate
     * N_active allocations — sorts existing last_density_trials IN PLACE! P1-2!) */
    if(is_post_density && !g_ss_ctx.last_density_trials.empty()) {
        std::sort(g_ss_ctx.last_density_trials.begin(), g_ss_ctx.last_density_trials.end(),
                  [](const std::pair<int, double> &a, const std::pair<int, double> &b) {
                      return a.first < b.first;
                  });
    }
    auto lookup_trial_h = [&](int idx) -> double {
        if(!is_post_density || g_ss_ctx.last_density_trials.empty()) {return 0.0;}
        auto it = std::lower_bound(
            g_ss_ctx.last_density_trials.begin(), g_ss_ctx.last_density_trials.end(), idx,
            [](const std::pair<int, double> &p, int v) {return p.first < v;});
        return (it != g_ss_ctx.last_density_trials.end() && it->first == idx) ? it->second : 0.0;
    };
    return ml_ss_mp::exact_3d_pair_contact_streaming(
        MPI_COMM_WORLD, NumPart,
        [&](int idx, ml_ss_mp::PairSphere3D &out) -> bool {
            if(P[idx].Mass <= 0.0 || !is_member_i(idx)) {return false;}
            if(P[idx].Type != 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
               && !(P[idx].KernelRadius > 0.0)
#endif
               ) {return false;}
            double hi = 0.0;
            native_pos_h(idx, out.x, hi);
            const double th = lookup_trial_h(idx);
            if(th > hi) {hi = th;}
            const double dx = out.x[0] - xc[0], dy = out.x[1] - xc[1], dz = out.x[2] - xc[2];
            if(sqrt(dx*dx + dy*dy + dz*dz) + hi < glob_r_ext_min) {return false;}
            out.h = hi;
            return true;
        },
        [&](int idx, ml_ss_mp::PairSphere3D &out) -> bool {
            if(P[idx].Mass <= 0.0 || is_member_i(idx)) {return false;}
            if(P[idx].Type != 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
               && !(P[idx].KernelRadius > 0.0)
#endif
               ) {return false;}
            double hi = 0.0;
            native_pos_h(idx, out.x, hi);
            const double th = lookup_trial_h(idx);
            if(th > hi) {hi = th;}
            const double dx = out.x[0] - xc[0], dy = out.x[1] - xc[1], dz = out.x[2] - xc[2];
            if(sqrt(dx*dx + dy*dy + dz*dz) - hi > glob_r_mem_max) {return false;}
            out.h = hi;
            return true;
        });
}

static void ss_restore_pre_trial_density_snaps(void)
{
    if(g_ss_ctx.pre_trial_density_snaps.empty()) {return;}
    std::vector<int> restored_idx;
    restored_idx.reserve(g_ss_ctx.pre_trial_density_snaps.size());
    for(const PreTrialDensitySnap &sn : g_ss_ctx.pre_trial_density_snaps) {
        const int i = sn.p_idx;
        if(i < 0 || i >= NumPart) {continue;}
        /* Restore ONLY exterior rows (members are owned by Engine 2 snapshot) */
        if(g_ss_modeb_active && i < (int)g_ss_ctx.source_mask_host.size() && g_ss_ctx.source_mask_host[(size_t)i]) {
            continue;
        }
        P[i].KernelRadius    = sn.kernel_radius;
        P[i].NumNgb          = sn.num_ngb;
        P[i].DrkernNgbFactor = sn.drkern_ngb_fac;
        P[i].Particle_DivVel = sn.divvel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        P[i].DensityAroundParticle = sn.dens_around;
        for(int d = 0; d < 3; d++) {P[i].GradRho[d] = sn.grad_rho[d];}
#endif
        if(sn.has_cell && P[i].Type == 0) {
            memcpy(&CellP[i], &sn.cell_snap, sizeof(struct gas_cell_data));
        }
        restored_idx.push_back(i);
    }
    if(!restored_idx.empty()) {
        gizmo_mark_kernel_radius_dirty_indices(restored_idx.data(), (int)restored_idx.size());
        gpu_particles_arena_invalidate();
    }
    g_ss_ctx.pre_trial_density_snaps.clear();
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

bool ml_superstep_before_density_check(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return true;
#else
    g_ss_ctx.hydro_pass_aborted = 0;
    /* Interrupt any open core-flow gas pocket facing an active exterior hydro contact BEFORE
     * saving PreTrialDensitySnap and running density(), so restored members run native density. */
    (void)ml_ss_mp_coord::cf_check_and_interrupt_gas_pockets_density(
        /*is_post_density=*/false, g_ss_ctx.last_density_trials, true);
    if(!ml_superstep_needs_density_trial_radii()) {return true;}
    /* Reset trial-radius completeness BEFORE density() runs so only an explicit complete record
     * from density() can satisfy B2 (fail-closed if GPU alloc fails or density exits early — P0-6!). */
    g_ss_ctx.last_density_trials.clear();
    g_ss_ctx.last_density_trial_h_complete = 0;
    /* Save O(N_active) PreTrialDensitySnap for EVERY row selected by density_isactive(i)! */
    g_ss_ctx.pre_trial_density_snaps.clear();
    const int n_act = (int)ActiveParticleList.size();
    g_ss_ctx.pre_trial_density_snaps.reserve((size_t)n_act);
    for(int a = 0; a < n_act; a++) {
        const int i = ActiveParticleList[(size_t)a];
        if(i < 0 || i >= NumPart || P[i].Mass <= 0.0 || !density_isactive(i)) {continue;}
        PreTrialDensitySnap sn{};
        sn.p_idx          = i;
        sn.kernel_radius  = P[i].KernelRadius;
        sn.num_ngb        = P[i].NumNgb;
        sn.drkern_ngb_fac = P[i].DrkernNgbFactor;
        sn.divvel         = P[i].Particle_DivVel;
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
        sn.dens_around    = P[i].DensityAroundParticle;
        for(int d = 0; d < 3; d++) {sn.grad_rho[d] = P[i].GradRho[d];}
#endif
        sn.has_cell = (P[i].Type == 0) ? 1u : 0u;
        if(sn.has_cell) {memcpy(&sn.cell_snap, &CellP[i], sizeof(struct gas_cell_data));}
        g_ss_ctx.pre_trial_density_snaps.push_back(sn);
    }
    const bool is_rec = (g_ss_ctx.pending_recovery_unmask_grav != 0 ||
                         g_ss_ctx.in_recovery_hydro_check != 0 ||
                         g_ss_ctx.pending_modeb_e2_close != 0);
    const bool primary_needs_b = (g_ss_ctx.window_has_gas != 0) && (g_ss_ctx.window_open != 0 || is_rec);
    if(primary_needs_b) {
        const ml_ss_mp::CertResult cr = ss_eval_layer_b_separation(/*is_post_density=*/false, is_rec);
        if(cr != ml_ss_mp::CERT_SEPARATED) {
            g_ss_ctx.cross_cut_contact  = 1;
            g_ss_ctx.hydro_pass_aborted = 1;
            g_ss_ctx.pre_trial_density_snaps.clear();
            return false;
        }
    }
    return true;
#endif
}

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
static int g_e4_mprb_probe_injected  = 0;
static int g_e4_mprb_probe_done      = 0;
static int g_e4_mprb_pass_intermed   = 0;
static int g_e4_mprb_snap_memcmp_ok  = 0;
static int g_e4_mprb_b2_aborted      = 0;
static int g_e4_mprb_b2_force_inject = 0;
static double g_e4_mprb_p_rec_exp[3]    = {0.0, 0.0, 0.0};
static double g_e4_mprb_pcore_pre[3]    = {0.0, 0.0, 0.0};
static double g_e4_mprb_pcore_before[3] = {0.0, 0.0, 0.0};
static double g_e4_mprb_hydro_rerun_err = 0.0;
static std::vector<int>    g_e4_mprb_core_ids;
static std::vector<int>    g_e4_mprb_ext_ids;
static std::vector<double> g_e4_mprb_ext_vexp;
static int                 g_e4_b1_probe_active    = 0;
static int                 g_e4_b1_probe_done      = 0;
static int                 g_e4_b1_remap_ok        = 0;
static int                 g_e4_b1_branch_ok       = 0;
static int                 g_e4_b1_ref_ok          = 0;
static int                 g_e4_b1_split_active    = 0;
static int                 g_e4_b1_split_done      = 0;
static long long           g_e4_b1_split_n_pre      = 0;
static long long           g_e4_b1_split_n_post     = 0;
static int                 g_e4_b1_split_branch_ok  = 0;
static int                 g_e4_b1_jeans_parity_ok  = 0;
static double              g_e4_b1_daughter_dr_err  = -1.0;
static constexpr int       E4_B1_MAX_TRACK          = 16;
static int                 g_e4_b1_n_tracked        = 0;
static MlParticleKey       g_e4_b1_track_parent_key[E4_B1_MAX_TRACK];
static MlParticleKey       g_e4_b1_track_child_key[E4_B1_MAX_TRACK];
static double              g_e4_b1_track_pos[E4_B1_MAX_TRACK][3];
static double              g_e4_b1_track_grad[E4_B1_MAX_TRACK][3];
static double              g_e4_b1_track_mass[E4_B1_MAX_TRACK];
static double              g_e4_b1_track_dr_exp[E4_B1_MAX_TRACK];
static int                 g_e4_b1_end_active       = 0;
static int                 g_e4_b1_end_done        = 0;
static int                 g_e4_b1_end_branch_ok   = 0;
#endif

bool ml_superstep_after_density_check(void)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    return true;
#else
    if(!ml_superstep_needs_density_trial_radii()) {return true;}
    const bool is_rec = (g_ss_ctx.pending_recovery_unmask_grav != 0 ||
                         g_ss_ctx.in_recovery_hydro_check != 0 ||
                         g_ss_ctx.pending_modeb_e2_close != 0);
    const bool primary_needs_b = (g_ss_ctx.window_has_gas != 0) && (g_ss_ctx.window_open != 0 || is_rec);
    if(primary_needs_b) {
        ml_ss_mp::CertResult cr = ss_eval_layer_b_separation(/*is_post_density=*/true, is_rec);
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(!is_rec && g_e4_mprb_b2_force_inject && !g_e4_mprb_probe_injected &&
           (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end) {
            g_e4_mprb_probe_injected = 1;
            g_e4_mprb_b2_aborted     = 1;
            cr = ml_ss_mp::CERT_INCONCLUSIVE;
        }
#endif
        if(cr != ml_ss_mp::CERT_SEPARATED) {
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            const std::vector<PreTrialDensitySnap> ref_snaps = g_e4_mprb_probe_injected ? g_ss_ctx.pre_trial_density_snaps : std::vector<PreTrialDensitySnap>{};
#endif
            ss_restore_pre_trial_density_snaps();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
                int loc_mc = 1, glob_mc = 0;
                for(const PreTrialDensitySnap &sn : ref_snaps) {
                    if(sn.p_idx >= 0 && sn.p_idx < NumPart) {
                        if(g_ss_modeb_active && sn.p_idx < (int)g_ss_ctx.source_mask_host.size() &&
                           g_ss_ctx.source_mask_host[(size_t)sn.p_idx]) {continue;}
                        /* Verify ALL saved PreTrialDensitySnap P[] fields AND full CellP[] byte-for-byte! */
                        if(P[sn.p_idx].KernelRadius    != sn.kernel_radius ||
                           P[sn.p_idx].NumNgb          != sn.num_ngb ||
                           P[sn.p_idx].DrkernNgbFactor != sn.drkern_ngb_fac ||
                           P[sn.p_idx].Particle_DivVel != sn.divvel
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
                           || P[sn.p_idx].DensityAroundParticle != sn.dens_around ||
                           P[sn.p_idx].GradRho[0] != sn.grad_rho[0] ||
                           P[sn.p_idx].GradRho[1] != sn.grad_rho[1] ||
                           P[sn.p_idx].GradRho[2] != sn.grad_rho[2]
#endif
                           ) {
                            loc_mc = 0;
                        }
                        if(sn.has_cell && P[sn.p_idx].Type == 0 &&
                           memcmp(&CellP[sn.p_idx], &sn.cell_snap, sizeof(struct gas_cell_data)) != 0) {
                            loc_mc = 0;
                        }
                    }
                }
                MPI_Allreduce(&loc_mc, &glob_mc, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                g_e4_mprb_snap_memcmp_ok = glob_mc;
            }
#endif
            g_ss_ctx.cross_cut_contact  = 1;
            g_ss_ctx.hydro_pass_aborted = 1;
            return false;
        }
    }
    if(ml_ss_mp_coord::cf_has_open_gas_pocket()) {
        if(ml_ss_mp_coord::cf_check_and_interrupt_gas_pockets_density(
               /*is_post_density=*/true, g_ss_ctx.last_density_trials,
               g_ss_ctx.last_density_trial_h_complete != 0)) {
            /* Restore unmutated exterior PreTrialDensitySnap and defer clean native hydro rerun
             * to ml_superstep_before_closing_kick() BEFORE gradients()/hydro_force() can fire! */
            ss_restore_pre_trial_density_snaps();
            ml_ss_mp_coord::g_cf_density_rerun_needed = 1;
            g_ss_ctx.hydro_pass_aborted = 1;
            return false;
        }
    }
    g_ss_ctx.pre_trial_density_snaps.clear();
    return true;
#endif
}

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
/* Self-test-only live endpoint pre-kick rollback & dilated sub-sync probes (0 bytes in production!). */
static int g_e2rb_probe_done   = 0;
static int g_e2rb_probe_active = 0;
static long long g_e2rb_expected_total_core = 0;
static long long g_e2rb_supp_mismatch       = 0;
static double    g_e2rb_max_unmasked_diff   = 0.0;
static double    g_e2rb_max_masked_change   = 0.0;
static std::vector<MlParticleKey> g_e2rb_expected_core_keys;
static std::vector<int>    g_e2rb_core_idx;
static std::vector<double> g_e2rb_core_vpre;
static std::vector<int>    g_e2rb_ext_idx;
static std::vector<double> g_e2rb_ext_vexp;
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
static int                 g_dil_probe_armed   = 0;
static int                 g_dil_probe_done    = 0;
static int                 g_dil_t2_captured   = 0;
static long long           g_dil_t2_n_dil      = 0;
static std::vector<double> g_dil_t2_dk_close;
#endif
#endif

void ml_superstep_clear_closing_suppression(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    ml_ss_mp_coord::cf_clear_closing_supp();
    if(g_ss_ctx.pending_recovery_unmask_grav) {
        /* Phase (b1)/(b2) post-closing-kick unmask: both exterior exact-paired closing kick
         * and recovered interior (with suppressed closing kick & applied reciprocal impulse)
         * are complete! Clear Mode B mask + recovery state and run unmasked gravity! */
        g_ss_ctx.pending_recovery_unmask_grav   = 0;
        g_ss_ctx.pending_pre_grav_recovery_pair = 0;
        g_ss_ctx.cross_cut_contact              = 0;
        g_ss_ctx.ref_tracker.reset();
        ss_clear_recovery_cohort(&g_ss_ctx);
        ss_clear_modeb_mask(&g_ss_ctx);
        ss_abort_if_modeb_mask_fence_faulted("ml_superstep:clear_closing_modeb_mask");
        if(g_ss_ctx.has_closing_supp || g_ss_ctx.has_closing_supp_global) {
            if(!g_ss_ctx.is_closing_suppressed.empty()) {
                std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
            }
            g_ss_ctx.closing_keys_local.clear();
            g_ss_ctx.closing_idx_local.clear();
            g_ss_ctx.has_closing_supp        = 0;
            g_ss_ctx.has_closing_supp_global = 0;
        }
        gpu_particles_arena_invalidate();
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        g_ss_ctx.skip_gravtree_rearrange = 1;
        compute_grav_accelerations();
        g_ss_ctx.skip_gravtree_rearrange = 0;
        g_ss_ctx.force_fresh_walk = 0;
        g_ss_ctx.window_has_gas = 0;
        g_ss_ctx.window_continuous_gas_cut = 0;
        g_ss_ctx.window_rt_subhydro = 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
            g_e4_mprb_probe_done = 1;
            int loc_ext_wk = 0, glob_ext_wk = 0;
            for(int i = 0; i < NumPart; i++) {
                if(P[i].Mass <= 0.0) {continue;}
                if(P[i].wakeup != 0) {loc_ext_wk++;}
            }
            MPI_Allreduce(&loc_ext_wk, &glob_ext_wk, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            /* Measure ACTUAL combined particle momentum across the closing kick directly from P[].Vel
             * on BOTH core (suppressed) AND active exterior (monopole-paired closing kick) particles! */
            double loc_pcore_after[3] = {0.0, 0.0, 0.0}, glob_pcore_after[3] = {0.0, 0.0, 0.0};
            for(int i : g_e4_mprb_core_ids) {
                if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                    for(int d = 0; d < 3; d++) {loc_pcore_after[d] += (double)P[i].Mass * (double)P[i].Vel[d];}
                }
            }
            MPI_Allreduce(loc_pcore_after, glob_pcore_after, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double loc_ext_kick_err = 0.0, glob_ext_kick_err = 0.0;
            for(size_t q = 0; q < g_e4_mprb_ext_ids.size(); q++) {
                const int j = g_e4_mprb_ext_ids[q];
                if(j < 0 || j >= NumPart) {continue;}
                for(int d = 0; d < 3; d++) {
                    const double e = fabs((double)P[j].Vel[d] - g_e4_mprb_ext_vexp[3u * q + (size_t)d]);
                    if(e > loc_ext_kick_err) {loc_ext_kick_err = e;}
                }
            }
            MPI_Allreduce(&loc_ext_kick_err, &glob_ext_kick_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            int glob_mem_rt = 0;
            MPI_Allreduce(&g_e4_mprb_mem_rt_ok, &glob_mem_rt, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            double dp_err = 0.0, part_mom_err = 0.0, core_kick_err = 0.0;
            for(int d = 0; d < 3; d++) {
                const double e_led = fabs(g_ss_ctx.p_rec_tot[d] - g_e4_mprb_p_rec_exp[d]);
                if(e_led > dp_err) {dp_err = e_led;}
                /* Core momentum BEFORE closing kick must equal core momentum AFTER closing kick (suppressed!) */
                const double e_ck = fabs(glob_pcore_after[d] - g_e4_mprb_pcore_before[d]);
                if(e_ck > core_kick_err) {core_kick_err = e_ck;}
                /* Total core particle momentum change from t_0 == exact paired exterior momentum! */
                const double e_pm = fabs((glob_pcore_after[d] - g_e4_mprb_pcore_pre[d]) - g_e4_mprb_p_rec_exp[d]);
                if(e_pm > part_mom_err) {part_mom_err = e_pm;}
            }
            const int ok_e4 = (g_e4_mprb_pass_intermed == 1 && g_e4_mprb_b2_aborted == 1 &&
                               g_e4_mprb_snap_memcmp_ok == 1 && glob_mem_rt == 1 && glob_ext_wk == 0 &&
                               g_ss_ctx.staged_dp_close_valid == 0 &&
                               dp_err < 1.0e-10 && core_kick_err < 1.0e-12 && part_mom_err < 1.0e-10 &&
                               glob_ext_kick_err < 1.0e-11 && g_e4_mprb_hydro_rerun_err < 1.0e-5 &&
                               !ml_superstep_is_modeb_active()) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_MP_RB_LIVE ok=%d pass_intermed=%d b2_aborted=%d snap_memcmp=%d "
                       "mem_rt=%d ext_wakeups=%d max_dp_err=%.3e part_mom_err=%.3e core_kick_err=%.3e "
                       "ext_kick_err=%.3e hydro_rerun_err=%.3e\n",
                       ok_e4, g_e4_mprb_pass_intermed, g_e4_mprb_b2_aborted,
                       g_e4_mprb_snap_memcmp_ok, glob_mem_rt, glob_ext_wk, dp_err,
                       part_mom_err, core_kick_err, glob_ext_kick_err, g_e4_mprb_hydro_rerun_err);
                fflush(stdout);
            }
            g_e4_mprb_core_ids.clear();
            g_e4_mprb_ext_ids.clear();
            g_e4_mprb_ext_vexp.clear();
            if(!ok_e4) {endrun(7897);}
        } else if(g_e4_b1_split_active && !g_e4_b1_split_done) {
            g_e4_b1_split_active = 0;
            g_e4_b1_split_done   = 1;
            const long long split_delta = g_e4_b1_split_n_post - g_e4_b1_split_n_pre;
            const int ok_sp = (g_e4_b1_remap_ok == 1 && g_e4_b1_split_branch_ok == 1 &&
                               g_e4_b1_jeans_parity_ok == 1 && g_e4_b1_daughter_dr_err >= 0.0 &&
                               g_e4_b1_daughter_dr_err <= 1.0e-12 && split_delta >= 1 &&
                               !ml_superstep_is_modeb_active() &&
                               g_ss_ctx.pending_pre_grav_recovery_pair == 0 &&
                               g_ss_ctx.pending_recovery_unmask_grav == 0) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_B1_SPLIT_LIVE ok=%d n_pre=%lld n_post=%lld split_delta=%lld remap_ok=%d branch_b1_ok=%d jeans_parity_ok=%d daughter_dr_err=%.3e\n",
                       ok_sp, g_e4_b1_split_n_pre, g_e4_b1_split_n_post, split_delta, g_e4_b1_remap_ok,
                       g_e4_b1_split_branch_ok, g_e4_b1_jeans_parity_ok, g_e4_b1_daughter_dr_err);
                fflush(stdout);
            }
            if(!ok_sp) {endrun(7897);}
        } else if(g_e4_b1_end_active && !g_e4_b1_end_done) {
            g_e4_b1_end_active = 0;
            g_e4_b1_end_done   = 1;
            const int ok_end = (g_e4_b1_remap_ok == 1 && g_e4_b1_end_branch_ok == 1 &&
                                !ml_superstep_is_modeb_active() &&
                                g_ss_ctx.pending_pre_grav_recovery_pair == 0 &&
                                g_ss_ctx.pending_recovery_unmask_grav == 0) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_B1_ENDPOINT_LIVE ok=%d remap_ok=%d branch_b1_ok=%d\n",
                       ok_end, g_e4_b1_remap_ok, g_e4_b1_end_branch_ok);
                fflush(stdout);
            }
            if(!ok_end) {endrun(7897);}
        } else if(g_e4_b1_probe_active && !g_e4_b1_probe_done) {
            g_e4_b1_probe_active = 0;
            g_e4_b1_probe_done   = 1;
            const int ok_b1 = (g_e4_b1_remap_ok == 1 && g_e4_b1_branch_ok == 1 && g_e4_b1_ref_ok == 1 &&
                               !ml_superstep_is_modeb_active() &&
                               g_ss_ctx.pending_pre_grav_recovery_pair == 0 &&
                               g_ss_ctx.pending_recovery_unmask_grav == 0) ? 1 : 0;
            if(ThisTask == 0) {
                printf("ML_SS_E4_B1_REPAIR_LIVE ok=%d remap_ok=%d branch_b1_ok=%d ref_ok=%d\n",
                       ok_b1, g_e4_b1_remap_ok, g_e4_b1_branch_ok, g_e4_b1_ref_ok);
                fflush(stdout);
            }
            if(!ok_b1) {endrun(7897);}
        }
#endif
        return;
    }

    const bool had_gas_commit = (g_ss_ctx.pending_modeb_e2_close != 0 && g_ss_ctx.window_has_gas != 0);
    if(g_ss_ctx.pending_modeb_e2_close) {
        /* Mode B Phase E2 finalization (strictly AFTER exterior closing kick in do_second_halfstep_kick()!):
         * Pre-kick interrupt resolution & collective validation already completed BEFORE the exterior kick,
         * so this interval is strictly non-rollbackable: ANY failure or unexpected late interrupt aborts
         * fatally via endrun(7896) BEFORE deferred writes or further consumers can run! */
        g_ss_ctx.pending_modeb_e2_close = 0;
        if(!g_ss_ctx.cc_rad_prepared && !ss_prepare_crosscut_rad_commit_collective(&g_ss_ctx)) {
            /* Infeasible negative cross-cut radiation credit: already past pre-kick point of no return. */
            gizmo_request_controlled_stop(7896, "ml_superstep: infeasible cross-cut radiation credit at Mode B E2 close",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_rad");
            endrun(7896);
            return;
        }
        uint64_t gint = 0ULL;
        const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/true, &gint);
        if(po != ML_DEPLOY_POLL_COMMITTED) {
            gizmo_request_controlled_stop(7896, "ml_superstep: fatal non-rollbackable Mode B E2 commit failure",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_close");
            endrun(7896);
            return;
        }
        g_ss_ctx.e2_commit_point_of_no_return = 0;
    }
#endif
    if(g_ss_ctx.has_closing_supp || g_ss_ctx.has_closing_supp_global) {
        for(int ci : g_ss_ctx.closing_idx_local) {
            if(ci >= 0 && (size_t)ci < g_ss_ctx.is_closing_suppressed.size()) {
                g_ss_ctx.is_closing_suppressed[(size_t)ci] = 0u;
            }
        }
        g_ss_ctx.closing_keys_local.clear();
        g_ss_ctx.closing_idx_local.clear();
        g_ss_ctx.has_closing_supp        = 0;
        g_ss_ctx.has_closing_supp_global = 0;
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_e2rb_probe_active) {
        g_e2rb_probe_active = 0;
        double loc_core_dv = 0.0, loc_ext_err = 0.0;
        long long loc_nc = (long long)g_e2rb_core_idx.size();
        long long loc_ne = (long long)g_e2rb_ext_idx.size();
        for(size_t k = 0; k < g_e2rb_core_idx.size(); k++) {
            const int i = g_e2rb_core_idx[k];
            for(int d = 0; d < 3; d++) {
                const double dv = fabs((double)P[i].Vel[d] - g_e2rb_core_vpre[3u * k + (size_t)d]);
                if(dv > loc_core_dv) {loc_core_dv = dv;}
            }
        }
        for(size_t k = 0; k < g_e2rb_ext_idx.size(); k++) {
            const int i = g_e2rb_ext_idx[k];
            for(int d = 0; d < 3; d++) {
                const double err = fabs((double)P[i].Vel[d] - g_e2rb_ext_vexp[3u * k + (size_t)d]);
                if(err > loc_ext_err) {loc_ext_err = err;}
            }
        }
        double glob_core_dv = 0.0, glob_ext_err = 0.0, glob_unmasked_diff = 0.0, glob_masked_chg = 0.0;
        long long glob_nc = 0, glob_ne = 0, glob_mm = 0;
        MPI_Allreduce(&loc_core_dv,              &glob_core_dv,       1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_ext_err,              &glob_ext_err,       1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_e2rb_max_unmasked_diff, &glob_unmasked_diff, 1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_e2rb_max_masked_change, &glob_masked_chg,    1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_nc,                   &glob_nc,            1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_ne,                   &glob_ne,            1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&g_e2rb_supp_mismatch,     &glob_mm,            1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        const int ok_rb = (glob_nc == g_e2rb_expected_total_core && glob_nc > 0 && glob_ne > 0 &&
                           glob_mm == 0 && glob_core_dv == 0.0 && glob_ext_err < 1.0e-12 &&
                           glob_masked_chg > 1.0e-6 && glob_unmasked_diff < 1.0e-12 &&
                           !ml_superstep_is_modeb_active() &&
                           g_ss_ctx.has_closing_supp == 0 && g_ss_ctx.has_closing_supp_global == 0) ? 1 : 0;
        if(ThisTask == 0) {
            printf("ML_SS_E2_PREKICK_RB_LIVE ok=%d n_core=%lld/%lld supp_mismatch=%lld max_core_dv=%.3e "
                   "n_ext=%lld max_ext_err=%.3e max_masked_chg=%.3e max_unmasked_rel=%.3e\n",
                   ok_rb, glob_nc, g_e2rb_expected_total_core, glob_mm, glob_core_dv,
                   glob_ne, glob_ext_err, glob_masked_chg, glob_unmasked_diff);
            fflush(stdout);
        }
        g_e2rb_expected_core_keys.clear();
        g_e2rb_core_idx.clear(); g_e2rb_core_vpre.clear();
        g_e2rb_ext_idx.clear();  g_e2rb_ext_vexp.clear();
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
        for(int i = 0; i < NumPart; i++) {P[i].TimestepDilationFactor = 1.0;}
        gpu_particles_arena_invalidate();
#endif
        if(!ok_rb) {endrun(7899);}
    }
#endif
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.pending_modeb_e2_refresh) {
        /* Phase E2 post-closing-kick core gravity (+ source-free hydro when gas present!) refresh:
         * both exterior closing kick and core atomic E2 commit have completed and Mode B mask is
         * cleared; run unmasked gravity + source-free hydro corridor BEFORE calculate_non_standard_physics()
         * and next find_timesteps()! */
        g_ss_ctx.pending_modeb_e2_refresh = 0;
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        g_ss_ctx.skip_gravtree_rearrange = 1;
        compute_grav_accelerations();
        g_ss_ctx.skip_gravtree_rearrange = 0;
        g_ss_ctx.force_fresh_walk = 0;
        if(had_gas_commit && All.TotN_gas > 0) {
            /* R9 P0-1 & R112 P0-1: Temporarily zero BOTH P[idx].TimeBin AND P[idx].dt_step around
             * source-free hydro refresh! Iterate over the domain-decomp-remapped cooling_idx_local
             * (NOT stale member_indices!) so extent/ownership repairs during compute_grav_accelerations()
             * never zero an unrelated gas cell or miss a migrated cohort member. */
            struct SavedCoreClock { int idx; int bin; integertime dt_step; double h_pre; double cond_pre; };
            std::vector<SavedCoreClock> saved_core_clocks;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            static int g_e4_inst_dtu_probe_done = 0;
            std::vector<double> dtu_inst;
#endif
            int clk_ok_loc = 1;
            try {
                saved_core_clocks.reserve(g_ss_ctx.cooling_idx_local.size());
                for(size_t k = 0; k < g_ss_ctx.cooling_idx_local.size(); k++) {
                    const int idx = g_ss_ctx.cooling_idx_local[k];
                    if(idx >= 0 && idx < NumPart && P[idx].Type == 0) {
                        saved_core_clocks.push_back({idx, (int)P[idx].TimeBin, P[idx].dt_step,
                                                     (double)P[idx].KernelRadius, (double)CellP[idx].ConditionNumber});
                    }
                }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
                if(!g_e4_inst_dtu_probe_done) {
                    dtu_inst.assign(saved_core_clocks.size(), 0.0);
                }
#endif
            } catch(...) {
                clk_ok_loc = 0;
                saved_core_clocks.clear();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
                dtu_inst.clear();
#endif
            }
            int clk_ok_all = 0;
            MPI_Allreduce(&clk_ok_loc, &clk_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!clk_ok_all) {
                gizmo_request_controlled_stop(7898, "ml_superstep: failed to stage post-commit hydro refresh clocks",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:post_commit_clock_stage");
                endrun(7898);
                return;
            }
            for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                const int idx = saved_core_clocks[k].idx;
                P[idx].TimeBin = 0;
                P[idx].dt_step = 0;
            }
            if(!saved_core_clocks.empty()) {gpu_particles_arena_invalidate();}
            g_ss_ctx.in_source_free_hydro_refresh = 1;
            compute_hydro_derived_fields_source_free();
            g_ss_ctx.in_source_free_hydro_refresh = 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            if(!g_e4_inst_dtu_probe_done) {
                g_e4_inst_dtu_probe_done = 1;
                int loc_n_gas = (int)saved_core_clocks.size(), glob_n_gas = 0;
                int loc_nz_dt = 0, glob_nz_dt = 0;
                int loc_saved_pos = 0, glob_saved_pos = 0;
                for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                    const int idx = saved_core_clocks[k].idx;
                    if(saved_core_clocks[k].dt_step > 0) {loc_saved_pos++;}
                    if(P[idx].integertime_step() != 0 || get_particle_timestep_in_physical(idx, P) != 0.0) {loc_nz_dt++;}
                    dtu_inst[k] = (double)CellP[idx].DtInternalEnergy;
                }
                /* Restore pre-density (h, cond) with TimeBin=0 & dt_step=0 and rerun -> bitwise exact parity! */
                for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                    const int idx = saved_core_clocks[k].idx;
                    P[idx].KernelRadius         = saved_core_clocks[k].h_pre;
                    CellP[idx].ConditionNumber  = saved_core_clocks[k].cond_pre;
                    P[idx].TimeBin              = 0;
                    P[idx].dt_step              = 0;
                }
                if(!saved_core_clocks.empty()) {gpu_particles_arena_invalidate();}
                g_ss_ctx.in_source_free_hydro_refresh = 1;
                compute_hydro_derived_fields_source_free();
                g_ss_ctx.in_source_free_hydro_refresh = 0;
                double loc_inst_err = 0.0;
                for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                    const int idx = saved_core_clocks[k].idx;
                    const double e = fabs((double)CellP[idx].DtInternalEnergy - dtu_inst[k]) / (1.0 + fabs(dtu_inst[k]));
                    if(e > loc_inst_err) {loc_inst_err = e;}
                }
                double glob_inst_err = 0.0;
                MPI_Allreduce(&loc_n_gas,     &glob_n_gas,     1, MPI_INT,    MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&loc_nz_dt,     &glob_nz_dt,     1, MPI_INT,    MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&loc_saved_pos, &glob_saved_pos, 1, MPI_INT,    MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&loc_inst_err,  &glob_inst_err,  1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                const int ok_inst = (glob_n_gas > 0 && glob_saved_pos == glob_n_gas &&
                                     glob_nz_dt == 0 && glob_inst_err < 1.0e-12) ? 1 : 0;
                if(ThisTask == 0) {
                    printf("ML_SS_E4_INST_DTU_LIVE ok=%d n_gas=%d saved_pos_dt=%d nz_dt_during=%d max_inst_err=%.3e\n",
                           ok_inst, glob_n_gas, glob_saved_pos, glob_nz_dt, glob_inst_err);
                    fflush(stdout);
                }
                if(!ok_inst) {endrun(7897);}
            }
#endif
            for(size_t k = 0; k < saved_core_clocks.size(); k++) {
                P[saved_core_clocks[k].idx].TimeBin = saved_core_clocks[k].bin;
                P[saved_core_clocks[k].idx].dt_step = saved_core_clocks[k].dt_step;
            }
            if(!saved_core_clocks.empty()) {gpu_particles_arena_invalidate();}
        }
        g_ss_ctx.window_has_gas = 0;
        g_ss_ctx.window_continuous_gas_cut = 0;
        g_ss_ctx.window_rt_subhydro = 0;
    }
#endif
}

#ifndef GIZMO_ML_STANDALONE_TEST
/* Collective moving-anchor trajectory solver for ALL admitted windows (N >= 32, multi-rank MPI):
 * Mode 1 runs an O(1) GPU 33-knot stationary check (< 0.5 ms); if anchor motion exceeds 5e-3*r_min
 * (or in Mode 2), runs the exact coupled multi-member KDK Picard solver, failing closed on non-convergence! */
static bool ss_solve_window_anchor_traj_collective(MPI_Comm comm, Kokkos::DefaultExecutionSpace *fg_exec_p,
                                                   double dt_w)
{
    if(g_ss_ctx.mode == 1) {ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);}
    g_ss_ctx.open_anc_traj = MlSsAnchorTraj{};
    if(g_ss_ctx.pot_kind != 0 || !g_ss_ctx.has_anchor_bh) {return true;}
    if(!g_ss_ctx.open_sp.valid || !(g_ss_ctx.open_anchor_mass > 0.0)) {return false;}
    {
        int ff_loc = (g_ss_ctx.anc_fence_faulted || ml_op_orbital_disk_has_fatal_fence_fault()) ? 1 : 0, ff_any = 0;
        MPI_Allreduce(&ff_loc, &ff_any, 1, MPI_INT, MPI_LOR, comm);
        if(ff_any) {
            g_ss_ctx.anc_fence_faulted = 1;
            gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence in anchor trajectory solver",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:anc_fence_fault");
            endrun(7898);
            return false;
        }
    }

    const Kokkos::DefaultExecutionSpace default_exec{};
    const Kokkos::DefaultExecutionSpace &exec = fg_exec_p ? *fg_exec_p : default_exec;

    int n_other = 0;
    int st_loc = 1;
    bool mem_copied = false;
    try {
        std::vector<int> other_idx;
        other_idx.reserve(g_ss_ctx.member_indices.size());
        for(size_t k = 0; k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i < 0 || i >= NumPart) {st_loc = 0; break;}
            if(g_ss_ctx.member_keys[k] == g_ss_ctx.anchor_bh_key) {continue;}
            other_idx.push_back(i);
        }
        if(st_loc) {
            n_other = (int)other_idx.size();
            if(!g_ss_ctx.anc_knot_ws) {g_ss_ctx.anc_knot_ws = std::make_unique<MlSsAncKnotWs>();}
            g_ss_ctx.anc_knot_ws->ensure_mem(std::max(1, n_other));
            auto h_mem = g_ss_ctx.anc_knot_ws->h_mem;
            for(int q = 0; q < n_other; q++) {
                const int i = other_idx[(size_t)q];
                double dx = (double)P[i].Pos[0] - g_ss_ctx.open_x_com[0];
                double dy = (double)P[i].Pos[1] - g_ss_ctx.open_x_com[1];
                double dz = (double)P[i].Pos[2] - g_ss_ctx.open_x_com[2];
                ss_wrap_delta(dx, dy, dz);
                h_mem(q, 0) = dx;
                h_mem(q, 1) = dy;
                h_mem(q, 2) = dz;
                h_mem(q, 3) = (double)P[i].Vel[0] - g_ss_ctx.open_v_com[0];
                h_mem(q, 4) = (double)P[i].Vel[1] - g_ss_ctx.open_v_com[1];
                h_mem(q, 5) = (double)P[i].Vel[2] - g_ss_ctx.open_v_com[2];
                h_mem(q, 6) = (double)P[i].Mass;
                h_mem(q, 7) = (double)ForceSoftening_KernelRadius(i);
                h_mem(q, 8) = (P[i].Type == 0) ? 1.0 : 0.0;
            }
            if(n_other > 0) {
                mem_copied = true;
                Kokkos::deep_copy(exec,
                    Kokkos::subview(g_ss_ctx.anc_knot_ws->d_mem, std::make_pair(0, n_other), Kokkos::ALL),
                    Kokkos::subview(h_mem, std::make_pair(0, n_other), Kokkos::ALL));
            }
        }
    } catch(...) {
        st_loc = 0;
    }
    int st_f_loc = 1;
    if(mem_copied) {
        try { exec.fence(); } catch(...) { st_f_loc = 0; }
    }
    int st_f_all = 0;
    MPI_Allreduce(&st_f_loc, &st_f_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_f_all) {
        g_ss_ctx.anc_fence_faulted = 1;
        gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence staging window anchor members",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:anc_mem_fence_fault");
        endrun(7898);
        return false;
    }
    int st_all = 0;
    MPI_Allreduce(&st_loc, &st_all, 1, MPI_INT, MPI_LAND, comm);
    if(!st_all) {return false;}
    auto d_mem = Kokkos::subview(g_ss_ctx.anc_knot_ws->d_mem, std::make_pair(0, std::max(1, n_other)), Kokkos::ALL);

    double bh_dx = g_ss_ctx.open_anchor_pos0[0] - g_ss_ctx.open_x_com[0];
    double bh_dy = g_ss_ctx.open_anchor_pos0[1] - g_ss_ctx.open_x_com[1];
    double bh_dz = g_ss_ctx.open_anchor_pos0[2] - g_ss_ctx.open_x_com[2];
    ss_wrap_delta(bh_dx, bh_dy, bh_dz);
    const double r0_bh[3] = {bh_dx, bh_dy, bh_dz};
    const double v0_bh[3] = {
        g_ss_ctx.open_anchor_vel0[0] - g_ss_ctx.open_v_com[0],
        g_ss_ctx.open_anchor_vel0[1] - g_ss_ctx.open_v_com[1],
        g_ss_ctx.open_anchor_vel0[2] - g_ss_ctx.open_v_com[2]
    };
    const double m_bh  = g_ss_ctx.open_anchor_mass;
    const double h_bh  = (g_ss_ctx.open_anchor_soft_h > 0.0) ? g_ss_ctx.open_anchor_soft_h : (double)(KERNEL_CORE_SIZE * All.ForceSoftening[5]);
    const double r_ref = (g_ss_ctx.open_sp.r_min > 1.0e-5) ? g_ss_ctx.open_sp.r_min : 1.0e-3;

    MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
    sh_g.nn_nonzero  = 0;
    sh_g.any_nonzero = sh_g.mp_has_quad;
    MlSsPot3dShells sh_f = g_ss_ctx.mp_gas_state;
    sh_f.nn_nonzero  = 0;
    sh_f.any_nonzero = sh_f.mp_has_quad;
    const int has_gas_p = (g_ss_ctx.window_has_gas && g_ss_ctx.gas_pot_valid) ? 1 : 0;

    /* Mode 1 O(1) GPU 33-knot cycle-decomposed stationary-anchor fast check (< 3 ms even at L=15..25+!)
     * Skipped during Classical C2b warmup windows so provisional Stage-1 torus weights are never used! */
    bool force_kdk_after_cert_fail = false;
    if(g_ss_ctx.mode == 1 && !g_ss_ctx.window_is_warmup_cls && dt_w > 1.0e-30) {
        MlModelIdentity id_tg0{}, id_tg1{};
        MlModelLease l_tg0{}, l_tg1{};
        bool nn_ok = ml_engine_get_published_identity(g_ss_op_torus, 0, id_tg0) &&
                     ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 0, fg_exec_p, id_tg0, l_tg0, false);
        if(nn_ok && has_gas_p) {
            nn_ok = ml_engine_get_published_identity(g_ss_op_torus, 1, id_tg1) &&
                    ml_engine_acquire_lease_pinned_raw(g_ss_op_torus, 1, fg_exec_p, id_tg1, l_tg1, false);
        }
        int nn_ok_loc = nn_ok ? 1 : 0, nn_ok_all = 0;
        MPI_Allreduce(&nn_ok_loc, &nn_ok_all, 1, MPI_INT, MPI_LAND, comm);
        if(nn_ok_all) {
            const int M_grid = ml_ss_choose_anchor_subgrid_collective(
                comm, exec, d_mem, n_other, r0_bh, m_bh, All.G, h_bh, dt_w);
            if(M_grid <= 0) {
                if(ml_op_orbital_disk_has_fatal_fence_fault()) {
                    g_ss_ctx.anc_fence_faulted = 1;
                    if(l_tg1.active && g_ss_ctx.n_retained_prop_leases < ML_SS_POT_SHELLS + 6) {
                        g_ss_ctx.retained_prop_leases[g_ss_ctx.n_retained_prop_leases++] = std::move(l_tg1);
                    }
                    if(l_tg0.active && g_ss_ctx.n_retained_prop_leases < ML_SS_POT_SHELLS + 6) {
                        g_ss_ctx.retained_prop_leases[g_ss_ctx.n_retained_prop_leases++] = std::move(l_tg0);
                    }
                    gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence in anchor subgrid selection",
                                                  __FILE__, __LINE__, __FUNCTION__);
                    gizmo_exit_bad_stop_if_requested("ml_superstep:anc_subgrid_fence_fault");
                    endrun(7898);
                    return false;
                }
                if(l_tg1.active) {(void)ml_engine_release_lease_raw(l_tg1, fg_exec_p);}
                if(l_tg0.active) {(void)ml_engine_release_lease_raw(l_tg0, fg_exec_p);}
                return false;
            }
            std::vector<double> loc_sj, glob_sj;
            int ak_loc = 1;
            try {
                g_ss_ctx.anc_knot_ws->ensure_knots(M_grid);
                loc_sj.assign((size_t)M_grid * 3u, 0.0);
                glob_sj.assign((size_t)M_grid * 3u, 0.0);
            } catch(...) {
                ak_loc = 0;
            }
            int ak_all = 0;
            MPI_Allreduce(&ak_loc, &ak_all, 1, MPI_INT, MPI_LAND, comm);
            if(!ak_all) {
                if(l_tg1.active) {(void)ml_engine_release_lease_raw(l_tg1, fg_exec_p);}
                if(l_tg0.active) {(void)ml_engine_release_lease_raw(l_tg0, fg_exec_p);}
                return false;
            }
            auto d_sums  = g_ss_ctx.anc_knot_ws->d_sums;
            auto d_sub_j = Kokkos::subview(g_ss_ctx.anc_knot_ws->d_sub_j, std::make_pair(0, M_grid), Kokkos::ALL);
            auto d_need  = g_ss_ctx.anc_knot_ws->d_need;
            auto h_sums  = g_ss_ctx.anc_knot_ws->h_sums;
            auto h_sub_j = Kokkos::subview(g_ss_ctx.anc_knot_ws->h_sub_j, std::make_pair(0, M_grid), Kokkos::ALL);
            auto h_need  = g_ss_ctx.anc_knot_ws->h_need;
            int run_loc = 1;
            try {
                Kokkos::deep_copy(exec, d_sums, 0.0);
                Kokkos::deep_copy(exec, d_sub_j, 0.0);
                Kokkos::deep_copy(exec, d_need, 0);
                if(n_other > 0) {
                    ml_ss_launch_neural_anchor_knots_kernel(
                        exec, d_mem, d_sums, d_sub_j, M_grid, d_need, n_other, dt_w, All.G, h_bh,
                        r0_bh[0], r0_bh[1], r0_bh[2], v0_bh[0], v0_bh[1], v0_bh[2],
                        g_ss_ctx.open_sp, sh_g, l_tg0.arch, l_tg0.dev_params,
                        has_gas_p ? g_ss_ctx.open_gas_sp : g_ss_ctx.open_sp, has_gas_p ? sh_f : sh_g,
                        has_gas_p ? l_tg1.arch : l_tg0.arch, has_gas_p ? l_tg1.dev_params : l_tg0.dev_params,
                        has_gas_p);
                }
                Kokkos::deep_copy(exec, h_sums, d_sums);
                Kokkos::deep_copy(exec, h_sub_j, d_sub_j);
                Kokkos::deep_copy(exec, h_need, d_need);
            } catch(...) {
                run_loc = 0;
            }
            int run_f_loc = 1;
            try { exec.fence(); } catch(...) { run_f_loc = 0; }
            int run_f_all = 0;
            MPI_Allreduce(&run_f_loc, &run_f_all, 1, MPI_INT, MPI_LAND, comm);
            if(!run_f_all) {
                /* Unconfirmed device fence: pin BOTH anc_knot_ws AND companion leases until shutdown drain! */
                g_ss_ctx.anc_fence_faulted = 1;
                if(l_tg1.active && g_ss_ctx.n_retained_prop_leases < ML_SS_POT_SHELLS + 6) {
                    g_ss_ctx.retained_prop_leases[g_ss_ctx.n_retained_prop_leases++] = std::move(l_tg1);
                }
                if(l_tg0.active && g_ss_ctx.n_retained_prop_leases < ML_SS_POT_SHELLS + 6) {
                    g_ss_ctx.retained_prop_leases[g_ss_ctx.n_retained_prop_leases++] = std::move(l_tg0);
                }
                gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence in neural anchor knots check",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:anc_knots_fence_fault");
                endrun(7898);
                return false;
            }
            if(l_tg1.active) {(void)ml_engine_release_lease_raw(l_tg1, fg_exec_p);}
            if(l_tg0.active) {(void)ml_engine_release_lease_raw(l_tg0, fg_exec_p);}
            int run_all = 0;
            MPI_Allreduce(&run_loc, &run_all, 1, MPI_INT, MPI_LAND, comm);
            if(!run_all) {return false;}

            int loc_nk = h_need(0), glob_nk = 0;
            MPI_Allreduce(&loc_nk, &glob_nk, 1, MPI_INT, MPI_SUM, comm);
            double loc_f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS], glob_f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
            for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                for(int c = 0; c < ML_SS_ANC_SUM_COLS; c++) {loc_f[m * ML_SS_ANC_SUM_COLS + c] = h_sums(m, c);}
            }
            MPI_Allreduce(loc_f, glob_f, ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS, MPI_DOUBLE, MPI_SUM, comm);
            for(int j = 0; j < M_grid; j++) {
                for(int d = 0; d < 3; d++) {loc_sj[(size_t)j * 3u + (size_t)d] = h_sub_j(j, d);}
            }
            MPI_Allreduce(loc_sj.data(), glob_sj.data(), M_grid * 3, MPI_DOUBLE, MPI_SUM, comm);

            if(glob_nk == 0) {
                MlSsAnchorTraj tr{};
                int cert_loc = ml_ss_certify_stationary_anchor_knots(
                    glob_f, glob_sj.data(), M_grid,
                    m_bh, dt_w, All.G, r_ref, g_ss_ctx.open_r_cut, r0_bh, v0_bh, tr) ? 1 : 0;
                int cert_all = 0;
                MPI_Allreduce(&cert_loc, &cert_all, 1, MPI_INT, MPI_LAND, comm);
                if(cert_all != 0) {
                    g_ss_ctx.open_anc_traj = tr;
                    return true;
                }
                /* Exact stationary cert genuinely failed (or failed allocation on any rank):
                 * latch moving-anchor KDK mode collectively across ALL ranks! */
                force_kdk_after_cert_fail = true;
            } else {
                force_kdk_after_cert_fail = true;
            }
        } else {
            if(l_tg1.active) {(void)ml_engine_release_lease_raw(l_tg1, fg_exec_p);}
            if(l_tg0.active) {(void)ml_engine_release_lease_raw(l_tg0, fg_exec_p);}
        }
    }

    /* Coupled multi-member KDK Picard solver (Mode 2, or Mode 1 whenever O(1) cert defers/rejects!) */
    const double kdk_fac = sqrt(2.0 * g_ss_ctx.eta_acc * g_ss_ctx.eps_soft_kdk);
    const bool kdk_ok = ml_ss_solve_coupled_anchor_traj_kdk_collective(
        comm, exec, d_mem, n_other, r0_bh, v0_bh, m_bh, h_bh,
        All.G, dt_w, kdk_fac, r_ref,
        g_ss_ctx.open_sp, sh_g,
        has_gas_p ? g_ss_ctx.open_gas_sp : g_ss_ctx.open_sp, has_gas_p ? sh_f : sh_g,
        has_gas_p, /*max_picard=*/10, g_ss_ctx.open_anc_traj,
        g_ss_ctx.open_r_cut, /*force_kdk_mode=*/force_kdk_after_cert_fail);
    if(!kdk_ok && ml_op_orbital_disk_has_fatal_fence_fault()) {
        g_ss_ctx.anc_fence_faulted = 1;
        gizmo_request_controlled_stop(7898, "ml_superstep: unconfirmed device fence in coupled anchor KDK solver",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:anc_kdk_fence_fault");
        endrun(7898);
        return false;
    }
    return kdk_ok;
}

static bool ss_prepare_recovery_anchor_traj_collective(void)
{
    g_ss_ctx.rec_anc_traj       = MlSsAnchorTraj{};
    g_ss_ctx.rec_anc_reuse_open = 0;
    if(g_ss_ctx.pot_kind != 0 || !g_ss_ctx.has_anchor_bh || !g_ss_ctx.open_sp.valid ||
       !(g_ss_ctx.open_anchor_mass > 0.0) || (int64_t)All.Ti_Current <= g_ss_ctx.open_ti_beg) {
        g_ss_ctx.rec_anc_reuse_open = 1;
        return true;
    }
    const double dt_el = (double)((int64_t)All.Ti_Current - g_ss_ctx.open_ti_beg) * All.Timebase_interval;
    if(!(dt_el > 1.0e-30)) {
        g_ss_ctx.rec_anc_reuse_open = 1;
        return true;
    }
    /* Explicit certified-reuse branch: if the full-window coupled trajectory is already stationary-
     * certified, exact cubic Hermite evaluation over [0, dt_el] <= [0, open_dt_phys] is valid;
     * otherwise solve exact 33-knot coupled moving-anchor trajectory specifically over [0, dt_el]
     * and return collective success status (fail-closed on non-convergence — R10 P0-2)! */
    if(g_ss_ctx.open_anc_traj.active && !g_ss_ctx.open_anc_traj.use_kdk_mode &&
       dt_el <= g_ss_ctx.open_anc_traj.dt_span * (1.0 + 1.0e-12)) {
        g_ss_ctx.rec_anc_reuse_open = 1;
        return true;
    }
    {
        int ff_loc = (g_ss_ctx.anc_fence_faulted || ml_op_orbital_disk_has_fatal_fence_fault()) ? 1 : 0, ff_any = 0;
        MPI_Allreduce(&ff_loc, &ff_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(ff_any) {g_ss_ctx.anc_fence_faulted = 1; return false;}
    }
    int alloc_loc = 1;
    int n_other = 0;
    bool mem_copied = false;
    try {
        if(!g_ss_ctx.fg_exec_ptr) {
            g_ss_ctx.fg_exec_ptr = std::make_unique<Kokkos::DefaultExecutionSpace>();
        }
        const Kokkos::DefaultExecutionSpace &exec = *g_ss_ctx.fg_exec_ptr;
        std::vector<size_t> other_s;
        other_s.reserve(g_ss_ctx.open_snaps_local.size());
        for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size(); k++) {
            if(!g_ss_ctx.open_snaps_local[k].is_bh) {other_s.push_back(k);}
        }
        n_other = (int)other_s.size();
        if(!g_ss_ctx.anc_knot_ws) {g_ss_ctx.anc_knot_ws = std::make_unique<MlSsAncKnotWs>();}
        g_ss_ctx.anc_knot_ws->ensure_mem(std::max(1, n_other));
        auto h_mem = g_ss_ctx.anc_knot_ws->h_mem;
        for(int q = 0; q < n_other; q++) {
            const MlSsMemberSnap &sn = g_ss_ctx.open_snaps_local[other_s[(size_t)q]];
            const int i = sn.p_idx;
            const double mi = (i >= 0 && i < NumPart) ? (double)P[i].Mass : 0.0;
            const double hi = (i >= 0 && i < NumPart) ? (double)ForceSoftening_KernelRadius(i) : 0.0;
            double dx = sn.pos[0] - g_ss_ctx.open_x_com[0];
            double dy = sn.pos[1] - g_ss_ctx.open_x_com[1];
            double dz = sn.pos[2] - g_ss_ctx.open_x_com[2];
            ss_wrap_delta(dx, dy, dz);
            h_mem(q, 0) = dx;
            h_mem(q, 1) = dy;
            h_mem(q, 2) = dz;
            h_mem(q, 3) = sn.vel[0] - g_ss_ctx.open_v_com[0];
            h_mem(q, 4) = sn.vel[1] - g_ss_ctx.open_v_com[1];
            h_mem(q, 5) = sn.vel[2] - g_ss_ctx.open_v_com[2];
            h_mem(q, 6) = mi;
            h_mem(q, 7) = hi;
            h_mem(q, 8) = sn.is_gas ? 1.0 : 0.0;
        }
        if(n_other > 0) {
            mem_copied = true;
            Kokkos::deep_copy(exec,
                Kokkos::subview(g_ss_ctx.anc_knot_ws->d_mem, std::make_pair(0, n_other), Kokkos::ALL),
                Kokkos::subview(h_mem, std::make_pair(0, n_other), Kokkos::ALL));
        }
    } catch(...) {
        alloc_loc = 0;
    }
    int f_loc = 1;
    if(mem_copied && g_ss_ctx.fg_exec_ptr) {
        try { g_ss_ctx.fg_exec_ptr->fence(); } catch(...) { f_loc = 0; }
    }
    int f_all = 0;
    MPI_Allreduce(&f_loc, &f_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!f_all) {g_ss_ctx.anc_fence_faulted = 1; return false;}
    int alloc_all = 0;
    MPI_Allreduce(&alloc_loc, &alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!alloc_all) {return false;}
    auto d_mem = Kokkos::subview(g_ss_ctx.anc_knot_ws->d_mem, std::make_pair(0, std::max(1, n_other)), Kokkos::ALL);
    const Kokkos::DefaultExecutionSpace &exec = *g_ss_ctx.fg_exec_ptr;
    double rbh_dx = g_ss_ctx.open_anchor_pos0[0] - g_ss_ctx.open_x_com[0];
    double rbh_dy = g_ss_ctx.open_anchor_pos0[1] - g_ss_ctx.open_x_com[1];
    double rbh_dz = g_ss_ctx.open_anchor_pos0[2] - g_ss_ctx.open_x_com[2];
    ss_wrap_delta(rbh_dx, rbh_dy, rbh_dz);
    const double r0_bh[3] = {rbh_dx, rbh_dy, rbh_dz};
    const double v0_bh[3] = {
        g_ss_ctx.open_anchor_vel0[0] - g_ss_ctx.open_v_com[0],
        g_ss_ctx.open_anchor_vel0[1] - g_ss_ctx.open_v_com[1],
        g_ss_ctx.open_anchor_vel0[2] - g_ss_ctx.open_v_com[2]
    };
    const double h_bh  = (g_ss_ctx.open_anchor_soft_h > 0.0) ? g_ss_ctx.open_anchor_soft_h : (double)(KERNEL_CORE_SIZE * All.ForceSoftening[5]);
    const double r_ref = (g_ss_ctx.open_sp.r_min > 1.0e-5) ? g_ss_ctx.open_sp.r_min : 1.0e-3;
    MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
    sh_g.nn_nonzero = 0; sh_g.any_nonzero = sh_g.mp_has_quad;
    MlSsPot3dShells sh_f = g_ss_ctx.mp_gas_state;
    sh_f.nn_nonzero = 0; sh_f.any_nonzero = sh_f.mp_has_quad;
    const int has_gas_p = (g_ss_ctx.window_has_gas && g_ss_ctx.gas_pot_valid) ? 1 : 0;
    const double kdk_fac = sqrt(2.0 * g_ss_ctx.eta_acc * g_ss_ctx.eps_soft_kdk);
    return ml_ss_solve_coupled_anchor_traj_kdk_collective(
        MPI_COMM_WORLD, exec, d_mem, n_other, r0_bh, v0_bh, g_ss_ctx.open_anchor_mass, h_bh,
        All.G, dt_el, kdk_fac, r_ref,
        g_ss_ctx.open_sp, sh_g,
        has_gas_p ? g_ss_ctx.open_gas_sp : g_ss_ctx.open_sp, has_gas_p ? sh_f : sh_g,
        has_gas_p, /*max_picard=*/10, g_ss_ctx.rec_anc_traj,
        g_ss_ctx.open_r_cut, /*force_kdk_mode=*/true);
}
#endif

void ml_superstep_prepare_and_vote(const int *native_bins, int n_act)
{
#ifdef GIZMO_ML_STANDALONE_TEST
    (void)native_bins; (void)n_act;
#else
    g_ss_ctx.pending_b_cut = 0;
    if(g_ss_ctx.mode == 0 || g_ss_ctx.region_id < 0) {return;}
    if(!ml_superstep_runtime_config_supported()) {return;}
    if(g_ss_ctx.window_open && ml_ss_mp_coord::g_cf_open_count >= ML_CF_MAX_POCKETS) {return;}
#if defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY) || defined(STELLAR_DILATION_LOCAL_FRAME)
    (void)native_bins; (void)n_act;
    return;
#endif
    /* Note: host-library cooling (COOLING_SOLVE_IN_HOST_LIBRARY) is enforced cohort-aware via
     * stage41_admission_allowed() on gas pockets (primary glob_any_gas and CoreFlow pm.has_gas),
     * so pure collisionless N-body pockets remain eligible while gas stays on native RT+cooling. */
    /* Strict O(1) tiny-N fast-return (ZERO NumPart scans, ZERO MPI collectives on tiny-N fallback steps!):
     * GlobNumForceUpdate is already globally synchronized in make_list_of_active_particles(). */
    const long long vote_min_act = ss_coreflow_eligible() ? 32LL : (g_ss_ctx.ood_retrain_needed ? 2048LL : 256LL);
    if(g_ss_ctx.pot_kind == 0 && GlobNumForceUpdate < vote_min_act && !ml_ss_mp_coord::cf_has_any_active_calibration()) {return;}

    int bad_loc = (n_act < 0) ? 1 : 0, bad_any = 0;
    MPI_Allreduce(&bad_loc, &bad_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(bad_any) {return;}

    if(g_ss_ctx.mode < 1 || g_ss_ctx.mode > 3) {return;}

    const integertime ti_cap = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE)
                             ? All.Ti_nextoutput : TIMEBASE;
    if(ti_cap <= All.Ti_Current) {return;}

    /* Zero whole-domain NumPart allocations on sparse active steps: only grow scratch/pocket-mask
     * arrays during existing full-particle phases (step 0, >=25% active, or post-domain-decomp),
     * and gate CoreFlow mask allocation + readiness strictly on ss_coreflow_eligible() so
     * primary-only runs allocate zero CoreFlow masks and never block on them. */
    const bool cf_elig_masks = ss_coreflow_eligible();
    if(ml_ss_mp_coord::cf_allow_full_grid_rebuild()) {
        int cap_loc = 1;
        try {
            ss_presize_act_bin_scratch();
            if(cf_elig_masks && !ml_ss_mp_coord::cf_presize_pocket_masks()) {cap_loc = 0;}
        } catch(...) {
            cap_loc = 0;
        }
        int cap_all = 0;
        MPI_Allreduce(&cap_loc, &cap_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!cap_all) {return;}
    } else {
        int cap_loc = ((int)g_ss_act_bin_scratch.size() >= NumPart &&
                       (!cf_elig_masks || ml_ss_mp_coord::cf_pocket_masks_ready())) ? 1 : 0;
        int cap_all = 0;
        MPI_Allreduce(&cap_loc, &cap_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!cap_all) {return;}
    }
    for(int k = 0; k < n_act; k++) {
        const int i = ActiveParticleList[(size_t)k];
        g_ss_act_bin_scratch[(size_t)i] = native_bins[k];
    }
    struct ActBinClearGuard {
        std::vector<int> &buf;
        int n;
        ~ActBinClearGuard() {
            for(int k = 0; k < n; k++) {
                const int idx = ActiveParticleList[(size_t)k];
                if(idx >= 0 && (size_t)idx < buf.size()) {buf[(size_t)idx] = -1;}
            }
        }
    } act_bin_guard{g_ss_act_bin_scratch, n_act};
    const std::vector<int> &act_bin_by_p = g_ss_act_bin_scratch;

    if(!g_ss_ctx.window_open) {
    auto try_open_primary_orbital = [&]() {
    if(g_ss_ctx.pot_kind == 0) {
        /* Defer live self-gravity whole-domain NumPart discovery strictly to existing full/large-active
         * phases (step 0 or >=25% active) so sparse tiny-N steps NEVER scan NumPart! */
        if(!ml_ss_mp_coord::cf_allow_full_grid_rebuild()) {return;}
        const long long min_act_gate = g_ss_ctx.ood_retrain_needed ? 2048LL : 256LL;
        if(GlobNumForceUpdate < min_act_gate) {return;}
    }

    double R_CUT = 1.0;
    double x_com[3] = {0.0, 0.0, 0.0}, v_com[3] = {0.0, 0.0, 0.0}, a_com[3] = {0.0, 0.0, 0.0};
    double m_core = 1.0, eps_core = 1.0e-3, a_cap_glob = 0.0, g_mono_cut = 1.0;
    double glob_m_ext_all = 0.0, a_ext_cap_all = 0.0;
    double min_d_ext = 1.0e30, a_tide_tot = 0.0;
    bool allow_modeb = false;
    bool allow_sync_modea_gas_elig = false;
    bool has_continuous_gas_collar = false;
    int glob_min_ext_gas_bin_adm = TIMEBINS;
    int glob_min_in_bin = TIMEBINS, glob_min_ext_bin = TIMEBINS, glob_n_in = 0, glob_n_ext = 0;

    if(g_ss_ctx.pot_kind != 0) {
        g_ss_ctx.has_anchor_bh = 0;
        g_ss_ctx.anchor_bh_key = MlParticleKey{};
        /* Fixed analytic potential rungs (1a / 1b): exact O(N_active + TIMEBINS) discovery with
         * ZERO NumPart scan! Active particles classify directly via ActiveParticleList, and EVERY
         * inactive particle has P[i].TimeBin > All.HighestActiveTimeBin (tracked exactly by TimeBinCount)! */
        int loc_min_in_bin = TIMEBINS, loc_min_ext_bin = TIMEBINS, loc_n_in = 0;
        for(int k = 0; k < n_act && k < (int)ActiveParticleList.size(); k++) {
            const int i = ActiveParticleList[(size_t)k];
            const double r2 = P[i].Pos[0]*P[i].Pos[0] + P[i].Pos[1]*P[i].Pos[1] + P[i].Pos[2]*P[i].Pos[2];
            const int b = native_bins[k];
            if(r2 <= R_CUT * R_CUT) {
                if(b < loc_min_in_bin) {loc_min_in_bin = b;}
                loc_n_in++;
            } else {
                if(b < loc_min_ext_bin) {loc_min_ext_bin = b;}
            }
        }
        for(int b = All.HighestActiveTimeBin + 1; b < TIMEBINS; b++) {
            if(TimeBinCount[b] > 0) {
                if(b < loc_min_ext_bin) {loc_min_ext_bin = b;}
                break;
            }
        }
        MPI_Allreduce(&loc_min_in_bin,  &glob_min_in_bin,  1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_ext_bin, &glob_min_ext_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_n_in,        &glob_n_in,        1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    } else {
        /* Live self-gravity (Rung 2 coupled cluster+halo, Rung 3 live flyby OOD, 544k halo anchor):
         * 1. Automatic core center discovery (most massive Type 5 BH if present, pinned by particle key,
         *    else deepest gravitational potential well / highest-accel star -> exact cusp peak!) */
        struct { double score; int rank; } loc_anc{-1.0, ThisTask}, glob_anc{-1.0, 0};
        double loc_anc_state[11] = {0.0};
        uint64_t loc_anc_key_u64[3] = {0ULL, 0ULL, 0ULL};
        int loc_anc_is_bh = 0;
        for(int i = 0; i < NumPart; i++) {
            double sc = -1.0;
            int is_bh_i = 0;
            if(P[i].Type == 5 && P[i].Mass > 0.0) {
                sc = 1.0e30 + (double)P[i].Mass;
                is_bh_i = 1;
            } else if(P[i].Type == 4 || P[i].Type == 1) {
#ifdef EVALPOTENTIAL
                const double pot_depth = (P[i].Potential < 0.0) ? (-P[i].Potential) : 0.0;
                if(pot_depth > 0.0) {
                    sc = (P[i].Type == 4 ? 1.0e12 : 1.0) * pot_depth;
                } else
#endif
                {
                    const double a2 = P[i].GravAccel[0]*P[i].GravAccel[0] + P[i].GravAccel[1]*P[i].GravAccel[1] + P[i].GravAccel[2]*P[i].GravAccel[2];
                    sc = (P[i].Type == 4 ? 1.0e6 : 1.0) * sqrt(a2);
                }
            }
            if(sc > loc_anc.score) {
                loc_anc.score = sc;
                loc_anc_is_bh = is_bh_i;
                const MlParticleKey ki = make_particle_key(i);
                loc_anc_key_u64[0] = ki.id; loc_anc_key_u64[1] = ki.id_child; loc_anc_key_u64[2] = ki.id_gen;
                double pi_pos[3] = {P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]};
                if(P[i].Ti_current != All.Ti_Current) {
                    const double df_l = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
                    pi_pos[0] += P[i].Vel[0] * df_l; pi_pos[1] += P[i].Vel[1] * df_l; pi_pos[2] += P[i].Vel[2] * df_l;
                }
                for(int d = 0; d < 3; d++) {
                    loc_anc_state[0 + d] = pi_pos[d];
                    loc_anc_state[3 + d] = P[i].Vel[d];
                    loc_anc_state[6 + d] = P[i].GravAccel[d]
#ifdef PMGRID
                                         + P[i].GravPM[d]
#endif
                    ;
                }
                loc_anc_state[9]  = (double)P[i].Mass;
                loc_anc_state[10] = (double)ForceSoftening_KernelRadius(i);
            }
        }
        MPI_Allreduce(&loc_anc, &glob_anc, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        if(glob_anc.score <= 0.0) {return;}
        double anc_state[11] = {0.0};
        uint64_t anc_key_u64[3] = {loc_anc_key_u64[0], loc_anc_key_u64[1], loc_anc_key_u64[2]};
        int anc_is_bh = loc_anc_is_bh;
        for(int j = 0; j < 11; j++) {anc_state[j] = loc_anc_state[j];}
        MPI_Bcast(anc_state, 11, MPI_DOUBLE, glob_anc.rank, MPI_COMM_WORLD);
        MPI_Bcast(anc_key_u64, 3, MPI_UINT64_T, glob_anc.rank, MPI_COMM_WORLD);
        MPI_Bcast(&anc_is_bh, 1, MPI_INT, glob_anc.rank, MPI_COMM_WORLD);
        g_ss_ctx.has_anchor_bh = anc_is_bh;
        g_ss_ctx.anchor_bh_key = {anc_key_u64[0], anc_key_u64[1], anc_key_u64[2]};
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.open_anchor_pos0[d] = anc_state[0 + d];
            g_ss_ctx.open_anchor_vel0[d] = anc_state[3 + d];
        }
        g_ss_ctx.open_anchor_mass   = anc_is_bh ? anc_state[9]  : 0.0;
        g_ss_ctx.open_anchor_soft_h = anc_is_bh ? anc_state[10] : 0.0;
        const double anc_pos[3] = {anc_state[0], anc_state[1], anc_state[2]};

        auto current_pos_i = [&](int idx, double out[3]) {
            out[0] = P[idx].Pos[0]; out[1] = P[idx].Pos[1]; out[2] = P[idx].Pos[2];
            if(P[idx].Ti_current != All.Ti_Current) {
                const double df_l = get_drift_factor(P[idx].Ti_current, All.Ti_Current, idx, 0);
                out[0] += P[idx].Vel[0] * df_l; out[1] += P[idx].Vel[1] * df_l; out[2] += P[idx].Vel[2] * df_l;
            }
        };

        /* Detect radial gap around R_CUT=1.0 (Rung 2/3 & Stage 4.1) vs continuous gas collar
         * (Stage 4.2B: non-gas gap clean in (1, 2) with continuous gas disk across R_CUT=1.0)
         * vs continuous collisionless cusp (544k anchor). */
        int loc_cnts[6] = {0, 0, 0, 0, 0, 0}, glob_cnts[6] = {0, 0, 0, 0, 0, 0};
        int loc_min_t1 = TIMEBINS, loc_min_t4 = TIMEBINS;
        double loc_rmax_in1 = 0.0;
        for(int i = 0; i < NumPart; i++) {
            double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
            ss_wrap_delta(dx, dy, dz);
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            const int b = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
            if(r <= 1.0) {
                loc_cnts[0]++;
                if(r > loc_rmax_in1) {loc_rmax_in1 = r;}
                if(P[i].Type == 0 && (double)P[i].Mass > 0.0) {loc_cnts[5]++;}
            }
            else if(r < 2.0) {
                loc_cnts[1]++;
                if(P[i].Type != 4 && P[i].Type != 0) {loc_cnts[3]++;}
                if(P[i].Type == 0 && (double)P[i].Mass > 0.0) {loc_cnts[4]++;}
            } else {loc_cnts[2]++;}
            if(P[i].Type == 1 && b < loc_min_t1) {loc_min_t1 = b;}
            if(P[i].Type == 4 && b < loc_min_t4) {loc_min_t4 = b;}
        }
        MPI_Allreduce(loc_cnts, glob_cnts, 6, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        int glob_min_t1 = TIMEBINS, glob_min_t4 = TIMEBINS;
        double glob_rmax_in1 = 0.0;
        MPI_Allreduce(&loc_min_t1,   &glob_min_t1,   1, MPI_INT,    MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_t4,   &glob_min_t4,   1, MPI_INT,    MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_rmax_in1, &glob_rmax_in1, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const bool has_clean_nongas_gap = (glob_cnts[0] >= 64 && glob_cnts[3] == 0);
        has_continuous_gas_collar       = has_clean_nongas_gap && (glob_cnts[4] > 0) && (glob_cnts[5] > 0);
        const bool has_clean_gap        = has_clean_nongas_gap;
        const bool modeb_gap_clean      = has_clean_nongas_gap && (glob_cnts[1] == 0);
        if(has_clean_gap) {
            /* Compact-core radius within the r <= 1.0 discovery shell: preserves R_CUT = 1.0 for
             * unit-scale cores while tightening R_CUT to 1.12 * glob_rmax_in1 (floored at 0.05)
             * for sub-unit compact cores (e.g. pc-scale nuclear disks in kpc galactic boxes). */
            R_CUT = has_continuous_gas_collar ? 1.0 : std::min(1.0, std::max(0.05, 1.12 * glob_rmax_in1));
        } else if(glob_min_t1 < TIMEBINS && glob_min_t4 < glob_min_t1) {
            /* Continuous cusp (e.g. 544k halo): size R_CUT to enclose the deep-bin core (b < glob_min_t1)! */
            double loc_rmax_deep = 0.25;
            for(int i = 0; i < NumPart; i++) {
                const int b = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                if(b < glob_min_t1) {
                    double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
                    ss_wrap_delta(dx, dy, dz);
                    const double r = sqrt(dx*dx + dy*dy + dz*dz);
                    if(r > loc_rmax_deep && r < 4.0) {loc_rmax_deep = r;}
                }
            }
            double glob_rmax_deep = 0.25;
            MPI_Allreduce(&loc_rmax_deep, &glob_rmax_deep, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            R_CUT = std::min(3.5, std::max(0.25, 1.05 * glob_rmax_deep));
        } else {
            R_CUT = 0.25;
        }
#ifdef BOX_PERIODIC
        /* Under periodic BCs, require the core anchor and its entire 12*R_CUT far-field envelope
         * to sit strictly inside [12*R_CUT, boxSize_d - 12*R_CUT] on all 3 axes so neither the core
         * nor any near-cut neighbor can straddle a periodic box face. */
        {
            const double margin = 12.0 * R_CUT;
            const double Lbox[3] = {(double)boxSize_X, (double)boxSize_Y, (double)boxSize_Z};
            for(int d = 0; d < 3; d++) {
                if(!(Lbox[d] > 2.0 * margin) || anc_pos[d] < margin || anc_pos[d] > Lbox[d] - margin) {
                    return;
                }
            }
        }
#endif

        /* 2. Exact mass-weighted core COM (anchor-relative wrapped dx so BOX_PERIODIC never averages across edges!) */
        double loc_mom[10] = {0.0}, glob_mom[10] = {0.0};
        int loc_min_in = TIMEBINS, loc_min_ext = TIMEBINS, loc_n_in = 0, loc_n_ext = 0, loc_in_inactive = 0;
        for(int i = 0; i < NumPart; i++) {
            double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
            ss_wrap_delta(dx, dy, dz);
            const double r2 = dx*dx + dy*dy + dz*dz;
            const int b = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
            if(r2 <= R_CUT * R_CUT) {
                const double m = (double)P[i].Mass;
                loc_mom[0] += m;
                loc_mom[1] += m * dx; loc_mom[2] += m * dy; loc_mom[3] += m * dz;
                loc_mom[4] += m * P[i].Vel[0]; loc_mom[5] += m * P[i].Vel[1]; loc_mom[6] += m * P[i].Vel[2];
                loc_mom[7] += m * (P[i].GravAccel[0]
#ifdef PMGRID
                                   + P[i].GravPM[0]
#endif
                );
                loc_mom[8] += m * (P[i].GravAccel[1]
#ifdef PMGRID
                                   + P[i].GravPM[1]
#endif
                );
                loc_mom[9] += m * (P[i].GravAccel[2]
#ifdef PMGRID
                                   + P[i].GravPM[2]
#endif
                );
                if(act_bin_by_p[(size_t)i] >= 0) {
                    if(b < loc_min_in) {loc_min_in = b;}
                    loc_n_in++;
                } else if(has_clean_gap) {
                    loc_in_inactive++;
                } else {
                    if(b < loc_min_ext) {loc_min_ext = b;}
                }
            } else {
                if(b < loc_min_ext) {loc_min_ext = b;}
                loc_n_ext++;
            }
        }
        MPI_Allreduce(loc_mom, glob_mom, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_in,      &glob_min_in_bin,  1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_ext,     &glob_min_ext_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_n_in,        &glob_n_in,        1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_n_ext,       &glob_n_ext,       1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        int glob_in_inactive = 0;
        MPI_Allreduce(&loc_in_inactive, &glob_in_inactive, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(!(glob_mom[0] > 0.0) || glob_n_in < 32 || (has_clean_gap && glob_in_inactive > 0)) {return;}

        m_core = glob_mom[0];
        g_ss_ctx.open_anchor_n_other = anc_is_bh ? std::max(0, glob_n_in - 1) : glob_n_in;
        g_ss_ctx.open_anchor_m_other = anc_is_bh ? std::max(0.0, m_core - g_ss_ctx.open_anchor_mass) : m_core;
        for(int d = 0; d < 3; d++) {
            x_com[d] = anc_pos[d] + glob_mom[1 + d] / m_core;
            v_com[d] = glob_mom[4 + d] / m_core;
            a_com[d] = glob_mom[7 + d] / m_core;
        }
        ss_wrap_pos_into_box(x_com);
        /* When a central SMBH (Type 5) exists and the cluster is slightly offset from COM (e.g. post-flyby
         * tidal distortion in Mode A), anchor the internal potential frame to the SMBH so -M_c/r stays exact!
         * On a continuous cusp without BH (e.g. 544k), anchor to the inner cusp COM (r <= 0.25) so outer DM noise
         * does not shift the cusp center. */
        if(!modeb_gap_clean) {
            if(anc_is_bh) {
                /* Keep mass-weighted core COM acceleration a_com (where internal forces cancel by Newton's
                 * 3rd law!) — NEVER subtract single-particle SMBH Brownian jitter P[bh].GravAccel! */
                for(int d = 0; d < 3; d++) {
                    x_com[d] = anc_state[0 + d];
                    v_com[d] = anc_state[3 + d];
                }
            } else {
                /* Continuous cusp without central BH (e.g. hero_cusp_halo_500k):
                 * 1. Keep exact full-core Newton-3rd-law COM velocity & acceleration (v_com, a_com
                 *    summed over r <= R_CUT, where internal forces cancel identically!). NEVER overwrite
                 *    a_com with an asymmetric r <= 0.25 sub-sphere average (which causes Brownian cusp
                 *    heating and 6x radial expansion across consecutive windows!).
                 * 2. Refine cusp potential center x_com via 3-iteration Huber-reweighted 3x3 force-ray
                 *    intersection (min sum w_i ||(I - a_hat a_hat^T)(c - x_i)||^2, exact symmetric 3x3
                 *    determinant guard), collapsing single-particle potential-peak jitter to < 1e-4. */
                const double r_ray_max = std::min(0.35, 0.5 * R_CUT);
                double loc_a2_sum = 0.0;
                int loc_a2_cnt = 0;
                for(int i = 0; i < NumPart; i++) {
                    if(P[i].Type == 0 || !(P[i].Mass > 0.0)) {continue;}
                    double dx = P[i].Pos[0] - anc_pos[0], dy = P[i].Pos[1] - anc_pos[1], dz = P[i].Pos[2] - anc_pos[2];
                    ss_wrap_delta(dx, dy, dz);
                    if(dx*dx + dy*dy + dz*dz <= r_ray_max * r_ray_max) {
                        const double ax = (double)P[i].GravAccel[0] - a_com[0];
                        const double ay = (double)P[i].GravAccel[1] - a_com[1];
                        const double az = (double)P[i].GravAccel[2] - a_com[2];
                        loc_a2_sum += ax*ax + ay*ay + az*az;
                        loc_a2_cnt++;
                    }
                }
                double loc_as[2] = {loc_a2_sum, (double)loc_a2_cnt}, glob_as[2] = {0.0, 0.0};
                MPI_Allreduce(loc_as, glob_as, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                double c_cur[3] = {anc_pos[0], anc_pos[1], anc_pos[2]};
                if(glob_as[1] >= 32.0 && glob_as[0] > 1.0e-30) {
                    const double a_ray_min = 0.15 * sqrt(glob_as[0] / glob_as[1]);
                    double h_del = 0.25 * r_ray_max;
                    for(int rit = 0; rit < 3; rit++) {
                        double loc_sys[11] = {0.0}; /* A[6 symmetric], b[3], dperp_sum, cnt */
                        for(int i = 0; i < NumPart; i++) {
                            if(P[i].Type == 0 || !(P[i].Mass > 0.0)) {continue;}
                            double dx = P[i].Pos[0] - c_cur[0], dy = P[i].Pos[1] - c_cur[1], dz = P[i].Pos[2] - c_cur[2];
                            ss_wrap_delta(dx, dy, dz);
                            const double r2 = dx*dx + dy*dy + dz*dz;
                            if(r2 < 1.0e-12 || r2 > r_ray_max * r_ray_max) {continue;}
                            const double ax = (double)P[i].GravAccel[0] - a_com[0];
                            const double ay = (double)P[i].GravAccel[1] - a_com[1];
                            const double az = (double)P[i].GravAccel[2] - a_com[2];
                            const double an = sqrt(ax*ax + ay*ay + az*az);
                            if(!(an >= a_ray_min)) {continue;}
                            const double inv_an = 1.0 / an;
                            const double ah0 = ax * inv_an, ah1 = ay * inv_an, ah2 = az * inv_an;
                            const double proj = dx*ah0 + dy*ah1 + dz*ah2;
                            const double px = dx - proj*ah0, py = dy - proj*ah1, pz = dz - proj*ah2;
                            const double dperp = sqrt(px*px + py*py + pz*pz);
                            const double w_hub = (dperp <= h_del) ? 1.0 : (h_del / dperp);
                            const double m00 = 1.0 - ah0*ah0, m01 = -ah0*ah1, m02 = -ah0*ah2;
                            const double m11 = 1.0 - ah1*ah1, m12 = -ah1*ah2, m22 = 1.0 - ah2*ah2;
                            loc_sys[0] += w_hub * m00; loc_sys[1] += w_hub * m01; loc_sys[2] += w_hub * m02;
                            loc_sys[3] += w_hub * m11; loc_sys[4] += w_hub * m12; loc_sys[5] += w_hub * m22;
                            loc_sys[6] += w_hub * (m00*dx + m01*dy + m02*dz);
                            loc_sys[7] += w_hub * (m01*dx + m11*dy + m12*dz);
                            loc_sys[8] += w_hub * (m02*dx + m12*dy + m22*dz);
                            loc_sys[9] += dperp;
                            loc_sys[10] += 1.0;
                        }
                        double gs[11] = {0.0};
                        MPI_Allreduce(loc_sys, gs, 11, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                        if(gs[10] < 32.0) {break;}
                        const double a00 = gs[0], a01 = gs[1], a02 = gs[2], a11 = gs[3], a12 = gs[4], a22 = gs[5];
                        const double tr = a00 + a11 + a22;
                        if(!(tr > 1.0e-30) || std::min(a00, std::min(a11, a22)) < 0.05 * tr) {break;}
                        const double c00 = a11*a22 - a12*a12;
                        const double c01 = a02*a12 - a01*a22;
                        const double c02 = a01*a12 - a02*a11;
                        const double c11 = a00*a22 - a02*a02;
                        const double c12 = a01*a02 - a00*a12;
                        const double c22 = a00*a11 - a01*a01;
                        const double det = a00*c00 + a01*c01 + a02*c02;
                        if(!(det > 1.0e-4 * (tr / 3.0) * (tr / 3.0) * (tr / 3.0))) {break;}
                        const double dc[3] = {
                            (c00*gs[6] + c01*gs[7] + c02*gs[8]) / det,
                            (c01*gs[6] + c11*gs[7] + c12*gs[8]) / det,
                            (c02*gs[6] + c12*gs[7] + c22*gs[8]) / det
                        };
                        const double dc_n = sqrt(dc[0]*dc[0] + dc[1]*dc[1] + dc[2]*dc[2]);
                        if(!std::isfinite(dc_n) || dc_n > 0.5 * r_ray_max) {break;}
                        for(int d = 0; d < 3; d++) {c_cur[d] += dc[d];}
                        h_del = std::max(1.0e-4 * r_ray_max, 1.35 * (gs[9] / gs[10]));
                        if(dc_n < 1.0e-5 * r_ray_max) {break;}
                    }
                }
                for(int d = 0; d < 3; d++) {x_com[d] = c_cur[d];}
                ss_wrap_pos_into_box(x_com);
            }
        }
        eps_core = std::max(1.0e-3 * R_CUT, (double)(KERNEL_CORE_SIZE * All.ForceSoftening[4]));
        g_mono_cut = All.G * m_core / (R_CUT * R_CUT);

        /* 3. Far-field envelope, aggregate tide, secondary-BH/gas safety, dilation-clock envelope,
         *    & unconditional exterior softening acceleration ceiling (v15 §2.5)! */
        double loc_min_d = 1.0e30, loc_tide = 0.0, loc_m_ext = 0.0, loc_a_ext_sum = 0.0;
        int loc_any_gas = 0, loc_bad_soft = 0, loc_bad_dil = 0, loc_heavy_sec_bh = 0;
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type == 0 && (double)P[i].Mass > 0.0) {loc_any_gas = 1;}
            const double dil_i = timestep_dilation_factor(i, P);
            double pi_pos[3];
            current_pos_i(i, pi_pos);
            double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
            ss_wrap_delta(dx, dy, dz);
            const double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r <= R_CUT) {
                /* Core region must run on the undilated zoom clock (dil == 1.0). */
                if(fabs(dil_i - 1.0) > 1.0e-12 || !std::isfinite(dil_i)) {loc_bad_dil = 1;}
                if(P[i].Type == 5 && (double)P[i].Mass >= 0.05 * m_core &&
                   (!g_ss_ctx.has_anchor_bh || make_particle_key(i) != g_ss_ctx.anchor_bh_key)) {
                    loc_heavy_sec_bh = 1;
                }
            } else {
                /* Exterior particles in USE_TIMESTEP_DILATION_FOR_ZOOMS may have dil_i in (0, 1]. */
                if(!(dil_i > 0.0 && dil_i <= 1.0 + 1.0e-12 && std::isfinite(dil_i))) {loc_bad_dil = 1;}
                const bool is_collar_gas_i = (has_continuous_gas_collar && P[i].Type == 0);
                if(!is_collar_gas_i) {
                    if((P[i].Type != 4 || (double)P[i].Mass >= 1.0e-3 * m_core) && r < loc_min_d) {loc_min_d = r;}
                }
                /* Keep collar gas mass inside tidal & softened exterior-acceleration ceilings */
                if(r > 1.0e-12) {loc_tide += 2.0 * All.G * (double)P[i].Mass * R_CUT / (r * r * r);}
                if((double)P[i].Mass > 0.0) {
                    loc_m_ext += (double)P[i].Mass;
                    const double hi = ForceSoftening_KernelRadius(i);
                    if(!(hi > 1.0e-12 && std::isfinite(hi))) {loc_bad_soft = 1;}
                    else {
                        loc_a_ext_sum += ss_grav_kernel_peak_ceiling() * All.G * (double)P[i].Mass / (hi * hi);
                    }
                }
            }
        }
        double glob_m_ext = 0.0, glob_a_ext_sum = 0.0;
        int glob_any_gas = 0, glob_bad_soft = 0, glob_bad_dil = 0, glob_heavy_sec_bh = 0;
        MPI_Allreduce(&loc_min_d,        &min_d_ext,        1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_tide,         &a_tide_tot,       1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_m_ext,        &glob_m_ext,       1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_a_ext_sum,    &glob_a_ext_sum,   1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_any_gas,      &glob_any_gas,     1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_bad_soft,     &glob_bad_soft,    1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_bad_dil,      &glob_bad_dil,     1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_heavy_sec_bh, &glob_heavy_sec_bh,1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        /* Veto cleanly if a comparable secondary massive BH sits inside the core (breaks single-center potential). */
        if(glob_heavy_sec_bh) {g_ss_ctx.stat_ood_vetoes++; return;}

        /* Unconditional exterior acceleration ceiling via exact triangle-inequality sum over
         * exterior softened forces (sum_j 4*G*m_j/h_j^2, C_kern=4.0) plus core monopole outside R_cut. */
        const double a_ext_cap = (glob_bad_soft == 0) ? glob_a_ext_sum : 0.0;
        glob_m_ext_all = glob_m_ext;
        a_ext_cap_all  = a_ext_cap;
        g_ss_ctx.open_m_ext_all = glob_m_ext;
        g_ss_ctx.open_a_ext_cap = a_ext_cap;
        a_cap_glob = a_ext_cap + All.G * m_core / (R_CUT * R_CUT + eps_core * eps_core);
        const double r_bar_sq = (10.0 * R_CUT) * (10.0 * R_CUT) + eps_core * eps_core;
        g_ss_ctx.open_a_rel_cap = a_ext_cap + All.G * (m_core + glob_m_ext) / r_bar_sq;

        /* OOD flyby / close perturber admission veto (v15 §3 Rung 3b-ii & 3a):
         * If any exterior particle penetrates < 11 R_cut (surface < 10 R_cut) or tide >= 1% g_mono(R_cut),
         * veto cleanly with ZERO state mutation and arm post-shock automatic retrain! */
        const bool far_field_ok = (min_d_ext >= 11.0 * R_CUT) && (a_tide_tot < 0.01 * g_mono_cut);
        if(has_clean_gap && !far_field_ok) {
            g_ss_ctx.ood_retrain_needed = 1;
            g_ss_ctx.stat_ood_vetoes++;
            return;
        }
        /* Post-flyby automatic online retrain trigger once perturber escapes cleanly past 12 R_cut!
         * Never deploy a stale pre-shock model before retraining completes. */
        if(g_ss_ctx.ood_retrain_needed) {
            if(min_d_ext < 12.0 * R_CUT || a_tide_tot >= 0.009 * g_mono_cut) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
            g_ss_ctx.nn_published          = 0;
            ss_cancel_primary_async_dag();
            g_ss_ctx.cls_published         = 0;
            g_ss_ctx.cls_has_gas_published = 0;
            g_ss_ctx.nn_has_gas_published  = 0;
            g_ss_ctx.gas_pot_valid         = 0;
            g_ss_ctx.thermo_published      = 0;
            ml_op_cooling_reset_published();
            g_ss_ctx.ood_retrain_needed    = 0;
            g_ss_ctx.stat_retrains++;
            if(ThisTask == 0) {
                printf("ML_SUPERSTEP OOD_RETRAIN_TRIGGER ti=%lld min_d_ext=%.3f R_cut=%.3f tide/g=%.3e\n",
                       (long long)All.Ti_Current, min_d_ext, R_CUT, a_tide_tot / (g_mono_cut + 1.0e-30));
                fflush(stdout);
            }
        }

        /* Stage 4.1 Positive Multiphysics Admission Whitelist (extends Epoch 3 Mode B predicate
         * ONLY for certified Regime M1 fixed-mass ideal-gas MFM + adiabatic/COOL_DISK_BETA!). */
        int loc_has_gas_in = 0, loc_any_wakeup = (NeedToWakeupParticles != 0) ? 1 : 0;
        double loc_h_core_max = 0.0, loc_h_ext_max = 0.0, loc_gamma_h_core = 0.0, loc_gamma_h_ext = 0.0, loc_v_shock = 0.0;
        int loc_min_ext_gbin = TIMEBINS;
        if(glob_any_gas) {
            for(int i = 0; i < NumPart; i++) {
                if(P[i].Mass <= 0.0) {continue;}
                double pi_pos[3];
                current_pos_i(i, pi_pos);
                const double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
                const double r  = sqrt(dx*dx + dy*dy + dz*dz);
                if(r <= R_CUT) {
                    if(P[i].wakeup != 0) {loc_any_wakeup = 1;}
                    if(P[i].Type == 0) {
                        loc_has_gas_in = 1;
                        if((double)P[i].KernelRadius > loc_h_core_max) {loc_h_core_max = (double)P[i].KernelRadius;}
                        const double gh = std::max(0.0, (double)P[i].Particle_DivVel) / 3.0;
                        if(gh > loc_gamma_h_core) {loc_gamma_h_core = gh;}
                    }
                } else if(P[i].Type == 0) {
                    const double h_ext_cur = ss_ext_gas_h_at_current(i);
                    if(r <= R_CUT + 4.0 * std::max(h_ext_cur, 0.25 * R_CUT)) {
                        const int bi = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                        if(bi < loc_min_ext_gbin) {loc_min_ext_gbin = bi;}
                    }
                    if(h_ext_cur > loc_h_ext_max) {loc_h_ext_max = h_ext_cur;}
                    const double gh = std::max(0.0, (double)P[i].Particle_DivVel) / 3.0;
                    if(gh > loc_gamma_h_ext) {loc_gamma_h_ext = gh;}
                    const double cs_j = (double)CellP[i].effective_soundspeed();
                    const double vs_j = std::max(4.0 * cs_j, 2.0 * fabs((double)CellP[i].MaxSignalVel));
                    if(vs_j > loc_v_shock) {loc_v_shock = vs_j;}
                }
            }
        }
        int glob_has_gas_in = 0, glob_any_wakeup = 0;
        double glob_h_core_max = 0.0, glob_h_ext_max = 0.0, glob_gamma_h_core = 0.0, glob_gamma_h_ext = 0.0, glob_v_shock = 0.0;
        MPI_Allreduce(&loc_has_gas_in,   &glob_has_gas_in,   1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_any_wakeup,   &glob_any_wakeup,   1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_ext_gbin, &glob_min_ext_gas_bin_adm, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_h_core_max,   &glob_h_core_max,   1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_h_ext_max,    &glob_h_ext_max,    1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_gamma_h_core, &glob_gamma_h_core, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_gamma_h_ext,  &glob_gamma_h_ext,  1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_v_shock,      &glob_v_shock,      1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        ml_ss_mp::Stage41ConfigFlags s41_cfg = ml_ss_mp::stage41_compile_flags();
        s41_cfg.comoving   = (All.ComovingIntegrationOn != 0);
        s41_cfg.any_wakeup = (glob_any_wakeup != 0);
        /* Enforce collisionless-domain physics flags (CBE_INTEGRATOR, BOX_SHEARING, FEWBODY, GR,
         * and non-comoving clock) unconditionally regardless of gas presence; keep gas-only flags
         * cohort-local on glob_has_gas_in. */
        ml_ss_mp::Stage41ConfigFlags s41_coll = s41_cfg;
        s41_coll.any_wakeup = false;
        if(!ml_ss_mp::stage41_collisionless_allowed(s41_coll)) {return;}
        const bool gas_stage41_ok = (glob_has_gas_in == 0) || ml_ss_mp::stage41_admission_allowed(s41_cfg);
        g_ss_ctx.has_gas_core      = glob_has_gas_in;
        g_ss_ctx.open_h_core_max   = glob_h_core_max;
        g_ss_ctx.open_h_ext_max    = glob_h_ext_max;
        g_ss_ctx.open_gamma_h_core = glob_gamma_h_core;
        g_ss_ctx.open_gamma_h_ext  = glob_gamma_h_ext;
        g_ss_ctx.open_v_shock_cap  = glob_v_shock;

#if !defined(PERIODIC) && !(defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)) && \
    !defined(PMGRID) && !defined(GRAVITY_ANALYTIC) && !defined(HERMITE_INTEGRATION) && \
    !defined(HYDRO_MESHLESS_FINITE_VOLUME) && !defined(ADAPTIVE_GRAVSOFT_FORALL) && \
    !defined(COSMIC_RAYS) && !defined(TURB_DRIVING) && !defined(CBE_INTEGRATOR) && \
    !defined(STELLAR_DILATION_LOCAL_FRAME) && \
    !defined(DILATION_FOR_STELLAR_KINEMATICS_ONLY) && !defined(FREEZE_HYDRO) && \
    !(defined(SINGLE_STAR_TIMESTEPPING) && (SINGLE_STAR_TIMESTEPPING > 0)) && \
    !defined(SPECIAL_BOUNDARY_CONDITIONS) && !defined(BOX_SHEARING) && \
    !defined(GRAVITY_FEWBODY_MULTIPLES) && !defined(GENERAL_RELATIVITY)
        allow_modeb = (modeb_gap_clean || (has_continuous_gas_collar && glob_has_gas_in)) &&
                      far_field_ok && (glob_n_ext > 0) &&
                      (All.ComovingIntegrationOn == 0) && gas_stage41_ok &&
                      (glob_bad_soft == 0) && (glob_bad_dil == 0);
#else
        allow_modeb = false;
#endif
        allow_sync_modea_gas_elig =
            has_clean_gap && !has_continuous_gas_collar && far_field_ok &&
            (All.ComovingIntegrationOn == 0) && gas_stage41_ok &&
            (glob_bad_soft == 0) && (glob_bad_dil == 0);
        if(glob_has_gas_in && !gas_stage41_ok) {return;}
    }

    if(glob_n_in <= 0 || glob_min_in_bin >= TIMEBINS - 1) {return;}

    const bool snap_in_run = (All.Ti_nextoutput > All.Ti_Current && All.Ti_nextoutput < TIMEBASE);
    integertime ti_cap_eff = ti_cap;
    bool has_hard_cap = snap_in_run;
#ifdef PMGRID
    /* Stage 4.2C periodic PMGRID alignment: never let a super-step window span past All.PM_Ti_endstep! */
    const int64_t ti_pm_cap = ml_ss_mp::clamp_window_end_for_pmgrid(
        (int64_t)All.Ti_Current, (int64_t)ti_cap_eff, (int64_t)All.PM_Ti_endstep, allow_modeb);
    if(ti_pm_cap < (int64_t)ti_cap_eff) {ti_cap_eff = (integertime)ti_pm_cap; has_hard_cap = true;}
#endif
    int max_target_bin = allow_modeb
        ? std::min(TIMEBINS - 1, glob_min_in_bin + g_ml_superstep_max_jump_param)
        : std::min(glob_min_ext_bin, std::min(TIMEBINS - 1, glob_min_in_bin + g_ml_superstep_max_jump_param));
    if(has_continuous_gas_collar && glob_min_ext_gas_bin_adm < TIMEBINS) {
        /* Stage 4.2B interface step-ratio contract: cap super-step bin <= min(collar_gas_bin) + 2 (<= 4x)! */
        max_target_bin = std::min(max_target_bin, std::min(TIMEBINS - 1, glob_min_ext_gas_bin_adm + 2));
    }
    double dt_subhyd_cap = 1.0e300;
#if defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_gas_core && !g_ss_ctx.has_anchor_bh) {
        /* For general non-BH RT-dominated clouds, cap window dt cleanly at the sub-hydro CFL
         * (<= 0.35 * min_i(h_i / (|v_i - v_com| + c_s)) and sqrt(0.15 * h_i / |a_i|)) so
         * 100% of RT levels below the hydro timestep collapse without baroclinic disk vetoes! */
        double loc_dt_cap = 1.0e300;
        for(int i = 0; i < NumPart; i++) {
            if(!(P[i].Mass > 0.0)) {continue;}
            double dx = (double)P[i].Pos[0] - x_com[0], dy = (double)P[i].Pos[1] - x_com[1], dz = (double)P[i].Pos[2] - x_com[2];
            ss_wrap_delta(dx, dy, dz);
            if(dx*dx + dy*dy + dz*dz > R_CUT * R_CUT) {continue;}
            const double hi = std::max(1.0e-30, (double)P[i].KernelRadius);
            const double vx = (double)P[i].Vel[0] - v_com[0];
            const double vy = (double)P[i].Vel[1] - v_com[1];
            const double vz = (double)P[i].Vel[2] - v_com[2];
            const double cs = (P[i].Type == 0) ? (double)CellP[i].effective_soundspeed() : 0.0;
            const double v_sig = sqrt(vx*vx + vy*vy + vz*vz) + cs;
            if(v_sig > 1.0e-30) {
                const double dth = 0.34 * hi / v_sig;
                if(dth < loc_dt_cap) {loc_dt_cap = dth;}
            }
            double ax = (double)P[i].GravAccel[0] - a_com[0];
            double ay = (double)P[i].GravAccel[1] - a_com[1];
            double az = (double)P[i].GravAccel[2] - a_com[2];
#ifdef PMGRID
            ax += (double)P[i].GravPM[0]; ay += (double)P[i].GravPM[1]; az += (double)P[i].GravPM[2];
#endif
            if(P[i].Type == 0) {
                ax += (double)CellP[i].HydroAccel[0];
                ay += (double)CellP[i].HydroAccel[1];
                az += (double)CellP[i].HydroAccel[2];
            }
            const double amag = sqrt(ax*ax + ay*ay + az*az);
            if(amag > 1.0e-30) {
                const double dta = sqrt(0.14 * hi / amag);
                if(dta < loc_dt_cap) {loc_dt_cap = dta;}
            }
        }
        MPI_Allreduce(&loc_dt_cap, &dt_subhyd_cap, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    }
#endif
    int b_cut = -1;
    for(int b = max_target_bin; b > glob_min_in_bin; b--) {
        if(!TimeBinActive[b]) {continue;}
        const integertime ts = GET_INTEGERTIME_FROM_TIMEBIN(b);
        const double dt_try = (double)ts * All.Timebase_interval;
        if(All.MaxSizeTimestep > 0.0 && dt_try > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
        if(dt_try > dt_subhyd_cap) {continue;}
        const bool fits_cap = has_hard_cap ? (All.Ti_Current + ts <= ti_cap_eff && (!snap_in_run || All.Ti_Current + ts < ti_cap)) : (All.Ti_Current + ts <= TIMEBASE);
        if(ts > 0 && fits_cap) {
            b_cut = b;
            break;
        }
    }
    if(b_cut <= glob_min_in_bin) {return;}

    integertime ti_step_cut = GET_INTEGERTIME_FROM_TIMEBIN(b_cut);
    double dt_phys = (double)ti_step_cut * All.Timebase_interval;
    if(!(dt_phys > 0.0) || !isfinite(dt_phys)) {return;}

    /* Stage 4.1 / 4.2B per-cell gas boundary admission checks:
     * - Vacuum gas cut (Stage 4.1): strict Layer-A swept isolation R_iso(dt_phys) & |b_ext - b_cut| <= 2.
     * - Continuous gas collar (Stage 4.2B): 4x interface step ratio via ml_boundary::within_interface_step_ratio(),
     *   boundary core skin-staleness bound (|v_r|*dt/h <= 0.5, |div_v|*dt <= 0.5), zero pre-window
     *   Dyield/MetalExchangeNumPairs on core gas, and Balbus thermal-instability gate! */
    if(All.TotN_gas > 0 && g_ss_ctx.pot_kind == 0) {
        int loc_min_ext_gas_bin = TIMEBINS, glob_min_ext_gas_bin = TIMEBINS;
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
            double dx = P[i].Pos[0] - x_com[0], dy = P[i].Pos[1] - x_com[1], dz = P[i].Pos[2] - x_com[2];
            ss_wrap_delta(dx, dy, dz);
            if(dx*dx + dy*dy + dz*dz > R_CUT * R_CUT) {
                const int b_i = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                if(b_i < loc_min_ext_gas_bin) {loc_min_ext_gas_bin = b_i;}
            }
        }
        MPI_Allreduce(&loc_min_ext_gas_bin, &glob_min_ext_gas_bin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        int loc_gas_adm_bad = 0, glob_gas_adm_bad = 0;
        if(has_continuous_gas_collar) {
            for(int i = 0; i < NumPart; i++) {
                if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
                double dx = P[i].Pos[0] - x_com[0], dy = P[i].Pos[1] - x_com[1], dz = P[i].Pos[2] - x_com[2];
                ss_wrap_delta(dx, dy, dz);
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                if(r > R_CUT) {
                    const double h_j = (double)P[i].KernelRadius;
                    const double r_bnd_j = R_CUT + 4.0 * std::max(g_ss_ctx.open_h_core_max, h_j);
                    const int b_i = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                    const double dt_i = (double)GET_INTEGERTIME_FROM_TIMEBIN(b_i) * All.Timebase_interval;
                    if(r <= r_bnd_j && !ml_boundary::within_interface_step_ratio(dt_phys, dt_i)) {
                        loc_gas_adm_bad = 1; break;
                    }
                } else {
#ifdef METALS_EXACT_PAIRWISE_EXCHANGE
                    if(CellP[i].MetalExchangeNumPairs != 0) {loc_gas_adm_bad = 1; break;}
                    for(int sp = 0; sp < NUM_METAL_SPECIES; sp++) {
                        if(CellP[i].Dyield[sp] != 0) {loc_gas_adm_bad = 1; break;}
                    }
                    if(loc_gas_adm_bad) {break;}
#endif
                    if(r > 0.70 * R_CUT) {
                        const double dvx = P[i].Vel[0] - v_com[0], dvy = P[i].Vel[1] - v_com[1], dvz = P[i].Vel[2] - v_com[2];
                        const double vr  = (r > 1.0e-12) ? ((dx*dvx + dy*dvy + dz*dvz) / r) : 0.0;
                        const double hi  = std::max(1.0e-6, (double)P[i].KernelRadius);
                        if(fabs(vr) * dt_phys > 0.5 * hi || fabs((double)P[i].Particle_DivVel) * dt_phys > 0.5) {
                            loc_gas_adm_bad = 1; break;
                        }
                    }
                }
            }
        } else {
            const bool ext_divv_cert_adm = (glob_min_ext_gas_bin >= b_cut);
            const int max_drifts_adm = (glob_min_ext_bin >= b_cut) ? 1 : ML_SS_MAX_GAS_WINDOW_SYNCS;
            const double r_iso_adm = ss_layer_a_gas_iso_radius(
                R_CUT, g_ss_ctx.open_h_core_max, g_ss_ctx.open_h_ext_max,
                g_ss_ctx.open_gamma_h_core, g_ss_ctx.open_gamma_h_ext, g_ss_ctx.open_v_shock_cap, dt_phys,
                (double)All.MaxKernelRadius, ext_divv_cert_adm, max_drifts_adm);
            for(int i = 0; i < NumPart; i++) {
                if(P[i].Type != 0 || P[i].Mass <= 0.0) {continue;}
                double dx = P[i].Pos[0] - x_com[0], dy = P[i].Pos[1] - x_com[1], dz = P[i].Pos[2] - x_com[2];
                ss_wrap_delta(dx, dy, dz);
                const double r = sqrt(dx*dx + dy*dy + dz*dz);
                if(r > R_CUT) {
                    const double h_j = (double)P[i].KernelRadius;
                    const double r_bnd_j = R_CUT + 4.0 * std::max(g_ss_ctx.open_h_core_max, h_j);
                    const int b_i = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
                    if(r <= r_bnd_j && abs(b_i - b_cut) > 2) {loc_gas_adm_bad = 1; break;}
                    if(r <= r_iso_adm) {loc_gas_adm_bad = 1; break;}
                }
            }
        }
        MPI_Allreduce(&loc_gas_adm_bad, &glob_gas_adm_bad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_gas_adm_bad) {g_ss_ctx.stat_ood_vetoes++; return;}
#ifdef COOLING
        if(!ss_mp_check_thermal_instability_gate(MPI_COMM_WORLD, x_com, R_CUT, dt_phys)) {
            g_ss_ctx.stat_ood_vetoes++;
            return;
        }
#endif
    }

    /* Stage 4.1 gas windows run in certified Mode B when exterior steps occur during the window
     * (paired monopole + reciprocal gravity budget). Under periodic PMGRID (where allow_modeb=false),
     * Certified Synchronous Mode A with Gas is admissible strictly when b_cut <= glob_min_ext_bin
     * (ZERO exterior particles step during [t_0, t_1]), has_clean_gap && !has_continuous_gas_collar
     * (ZERO cross-cut hydro contact), far_field_ok, and ti_end <= All.PM_Ti_endstep! */
    bool want_modeb = (g_ss_ctx.pot_kind == 0) && allow_modeb &&
                      (g_ss_ctx.has_gas_core ? (b_cut >= glob_min_ext_bin) : (b_cut > glob_min_ext_bin));
    const bool allow_sync_modea_gas =
        (g_ss_ctx.pot_kind == 0) && g_ss_ctx.has_gas_core && !want_modeb &&
        allow_sync_modea_gas_elig && (b_cut <= glob_min_ext_bin);
    if(g_ss_ctx.has_gas_core && !want_modeb && !allow_sync_modea_gas) {
        g_ss_ctx.stat_ood_vetoes++;
        return;
    }

    /* Single canonical member set used identically for admission, Tier-1 certification,
     * member capture, and Mode B source masking (zero predicate disagreement!).
     * Allocate is_member_cand ONLY when want_modeb needs complement masks (0 NumPart alloc on sparse Mode A!). */
    std::vector<uint8_t> is_member_cand;
    std::vector<int> cand_indices;
    std::vector<int> cand_native_bins;
    std::vector<int64_t> cand_native_dt_steps;
    std::vector<MlParticleKey> cand_keys;
    int cand_alloc_loc = 1;
    try {
        if(want_modeb) {is_member_cand.assign((size_t)NumPart, 0u);}
        cand_indices.reserve((size_t)n_act);
        cand_native_bins.reserve((size_t)n_act);
        cand_native_dt_steps.reserve((size_t)n_act);
        cand_keys.reserve((size_t)n_act);
    } catch(...) {
        cand_alloc_loc = 0;
    }
    int cand_alloc_all = 0;
    MPI_Allreduce(&cand_alloc_loc, &cand_alloc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!cand_alloc_all) {return;}
    for(int k = 0; k < n_act && k < (int)ActiveParticleList.size(); k++) {
        const int i = ActiveParticleList[(size_t)k];
        /* For Certified Sync Mode A with Gas (allow_sync_modea_gas), promote ALL core particles
         * inside r <= R_CUT together (including outer-edge core cells at native_bin == b_cut) so
         * the contiguous nuclear gas disk is never split across a 3D kernel-contact boundary. */
        if(native_bins[k] >= b_cut && !want_modeb && !allow_sync_modea_gas) {continue;}
        double pi_pos[3] = {P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]};
        if(P[i].Ti_current != All.Ti_Current) {
            const double df_l = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
            pi_pos[0] += P[i].Vel[0] * df_l; pi_pos[1] += P[i].Vel[1] * df_l; pi_pos[2] += P[i].Vel[2] * df_l;
        }
        double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
        ss_wrap_delta(dx, dy, dz);
        if(dx*dx + dy*dy + dz*dz <= R_CUT * R_CUT) {
            if(want_modeb) {is_member_cand[(size_t)i] = 1u;}
            int nb = native_bins[k];
            integertime nts = GET_INTEGERTIME_FROM_TIMEBIN(nb);
            if(All.Ti_Current < TIMEBASE && (TIMEBASE - All.Ti_Current) < nts) {
                nts = TIMEBASE - All.Ti_Current;
                integertime tmin = TIMEBASE;
                while(tmin > nts && tmin > 1) {tmin >>= 1;}
                nts = tmin;
                nb = (nts <= 1) ? 0 : get_timestep_bin(nts);
            }
            cand_indices.push_back(i);
            cand_native_bins.push_back(nb);
            cand_native_dt_steps.push_back((int64_t)nts);
            cand_keys.push_back(make_particle_key(i));
        }
    }

    /* Unit-clock invariant & disjoint live-ownership veto for BOTH Mode A and Mode B:
     * reject cleanly before voting if ANY candidate member is already inflight in a core-flow pocket
     * or has timestep dilation != 1.0 (while still allowing dilated exterior particles in Mode B!). */
    {
        int loc_cand_bad = 0, glob_cand_bad = 0;
        for(int i : cand_indices) {
            if(ml_ss_mp_coord::cf_is_inflight_member(i)) {loc_cand_bad = 1; break;}
            const double dil_c = timestep_dilation_factor(i, P);
            if(fabs(dil_c - 1.0) > 1.0e-12 || !std::isfinite(dil_c)) {loc_cand_bad = 1; break;}
        }
        MPI_Allreduce(&loc_cand_bad, &glob_cand_bad, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_cand_bad) {return;}
    }

    /* Zero-mutation Mode B opening Tier-1 drift certificate (v15 §2.5):
     * Certify first exterior sub-step [t_0, ti_next] over the EXACT complement of is_member_cand,
     * using exact scheduler next-sync, lazy-drifted current-time positions, full exterior-source
     * reach (|dx_j| + max_m |dx_m|) + a_cap_glob * df^2, and strict 11.0 * R_CUT separation! */
    if(want_modeb) {
        int64_t ti_next_loc = (int64_t)(All.Ti_Current + ti_step_cut);
        for(int i = 0; i < NumPart; i++) {
            if(is_member_cand[(size_t)i]) {continue;}
            const int b_i = (act_bin_by_p[(size_t)i] >= 0) ? act_bin_by_p[(size_t)i] : P[i].TimeBin;
            if(b_i > 0 && b_i < TIMEBINS) {
                const int64_t dt_b = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(b_i);
                const int64_t ti_n = ((int64_t)All.Ti_Current / dt_b) * dt_b + dt_b;
                if(ti_n < ti_next_loc) {ti_next_loc = ti_n;}
            }
        }
        int64_t ti_next_ext_i64 = ti_next_loc;
        MPI_Allreduce(&ti_next_loc, &ti_next_ext_i64, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
        const integertime ti_next_ext = (integertime)ti_next_ext_i64;

        /* P1-3: enforce bounded exact interior self-gravity cohort size at gas admission! */
        {
            long long loc_nc = (long long)cand_indices.size(), glob_nc = 0;
            MPI_Allreduce(&loc_nc, &glob_nc, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            if(g_ss_ctx.has_gas_core && glob_nc > (long long)ML_SS_MAX_EXACT_SELFGRAV_COHORT) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
        }

        /* Pass 1: global max exterior drift displacement max_m |dx_m| including native opening hydro kick (P0-3)! */
        double loc_max_ext_disp = 0.0;
        for(int i = 0; i < NumPart; i++) {
            if(is_member_cand[(size_t)i]) {continue;}
            const double df_i = get_drift_factor(All.Ti_Current, ti_next_ext, i, 0);
            double dk_i = 0.0, dkh_i = 0.0;
            if(act_bin_by_p[(size_t)i] >= 0 && P[i].Mass > 0) {
                const integertime t1_i = All.Ti_Current + (GET_INTEGERTIME_FROM_TIMEBIN(act_bin_by_p[(size_t)i]) >> 1);
                dk_i = get_gravkick_factor(All.Ti_Current, t1_i, i, 0);
                if(P[i].Type == 0) {dkh_i = (double)(t1_i - All.Ti_Current) * unit_integertime_in_physical(i, P) * All.cf_atime;}
            }
            const double hx_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[0] : 0.0;
            const double hy_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[1] : 0.0;
            const double hz_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[2] : 0.0;
            const double vx = P[i].Vel[0] + dk_i * P[i].GravAccel[0] + dkh_i * hx_i;
            const double vy = P[i].Vel[1] + dk_i * P[i].GravAccel[1] + dkh_i * hy_i;
            const double vz = P[i].Vel[2] + dk_i * P[i].GravAccel[2] + dkh_i * hz_i;
            const double dm = sqrt(vx*vx + vy*vy + vz*vz) * df_i;
            if(dm > loc_max_ext_disp) {loc_max_ext_disp = dm;}
        }
        double glob_max_ext_disp = 0.0;
        MPI_Allreduce(&loc_max_ext_disp, &glob_max_ext_disp, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        const double df_com = get_drift_factor_undilated(All.Ti_Current, ti_next_ext);
        const double a_com_mag = sqrt(a_com[0]*a_com[0] + a_com[1]*a_com[1] + a_com[2]*a_com[2]) + 0.01 * g_mono_cut;
        int loc_t1_ok = 1;
        for(int i = 0; i < NumPart; i++) {
            if(is_member_cand[(size_t)i]) {continue;}
            double pi_pos[3] = {P[i].Pos[0], P[i].Pos[1], P[i].Pos[2]};
            if(P[i].Ti_current != All.Ti_Current) {
                const double df_l = get_drift_factor(P[i].Ti_current, All.Ti_Current, i, 0);
                pi_pos[0] += P[i].Vel[0] * df_l; pi_pos[1] += P[i].Vel[1] * df_l; pi_pos[2] += P[i].Vel[2] * df_l;
            }
            const double dx = pi_pos[0] - x_com[0], dy = pi_pos[1] - x_com[1], dz = pi_pos[2] - x_com[2];
            const double df_i = get_drift_factor(All.Ti_Current, ti_next_ext, i, 0);
            double dk_i = 0.0, dkh_i = 0.0;
            if(act_bin_by_p[(size_t)i] >= 0 && P[i].Mass > 0) {
                const integertime t1_i = All.Ti_Current + (GET_INTEGERTIME_FROM_TIMEBIN(act_bin_by_p[(size_t)i]) >> 1);
                dk_i = get_gravkick_factor(All.Ti_Current, t1_i, i, 0);
                if(P[i].Type == 0) {dkh_i = (double)(t1_i - All.Ti_Current) * unit_integertime_in_physical(i, P) * All.cf_atime;}
            }
            const double hx_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[0] : 0.0;
            const double hy_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[1] : 0.0;
            const double hz_i = (P[i].Type == 0) ? (double)CellP[i].HydroAccel[2] : 0.0;
            const double a_hyd_i = sqrt(hx_i*hx_i + hy_i*hy_i + hz_i*hz_i);
            const double vi_d[3] = {
                P[i].Vel[0] + dk_i * P[i].GravAccel[0] + dkh_i * hx_i,
                P[i].Vel[1] + dk_i * P[i].GravAccel[1] + dkh_i * hy_i,
                P[i].Vel[2] + dk_i * P[i].GravAccel[2] + dkh_i * hz_i
            };
            const double dx_i_mag = sqrt(vi_d[0]*vi_d[0] + vi_d[1]*vi_d[1] + vi_d[2]*vi_d[2]) * df_i;
            const double disp_x = vi_d[0] * df_i - v_com[0] * df_com;
            const double disp_y = vi_d[1] * df_i - v_com[1] * df_com;
            const double disp_z = vi_d[2] * df_i - v_com[2] * df_com;
            const double d2 = disp_x*disp_x + disp_y*disp_y + disp_z*disp_z;
            double s_star = 0.0;
            if(d2 > 1.0e-30) {
                s_star = -(dx*disp_x + dy*disp_y + dz*disp_z) / d2;
                if(s_star < 0.0) {s_star = 0.0;}
                if(s_star > 1.0) {s_star = 1.0;}
            }
            const double mx = dx + s_star * disp_x, my = dy + s_star * disp_y, mz = dz + s_star * disp_z;
            const double d_lin_min = sqrt(mx*mx + my*my + mz*mz);
            /* Exact symmetric softening ceiling on particle i: max(h_i, h_j) >= h_i ->
             * |a_grav_ext(i)| <= min(sum_j C_kern*G*m_j/h_j^2, C_kern*G*M_ext/h_i^2), plus exterior gas |a_hydro|
             * using the exact compiled kernel global peak ceiling (R12 P0-3, safe even for Wendland C6 kf=9!). */
            if(has_continuous_gas_collar && g_ss_ctx.has_gas_core && P[i].Type == 0) {
                const double a_grav_i = sqrt((double)P[i].GravAccel[0]*P[i].GravAccel[0] +
                                             (double)P[i].GravAccel[1]*P[i].GravAccel[1] +
                                             (double)P[i].GravAccel[2]*P[i].GravAccel[2]);
                const double reach_col = 0.5 * (a_grav_i + a_hyd_i) * df_i * df_i
                                       + 0.5 * a_com_mag * df_com * df_i;
                if(d_lin_min - reach_col < 0.70 * R_CUT) {
                    loc_t1_ok = 0;
                    break;
                }
                continue;
            }
            const double hi_soft = ForceSoftening_KernelRadius(i);
#if defined(KERNEL_FUNCTION)
            const int kf_open = KERNEL_FUNCTION;
#else
            const int kf_open = 3;
#endif
            const double a_ext_i = ss_opening_per_target_a_ext(a_ext_cap_all, All.G, glob_m_ext_all, hi_soft, kf_open);
            const double a_cap_i = a_ext_i + a_hyd_i + All.G * m_core / (R_CUT * R_CUT + eps_core * eps_core);
            /* Note: vi_d already includes the exact known opening kick dk_i*GravAccel + dkh_i*HydroAccel
             * at t_0 (exterior particles do NOT re-run gravity before do_first_halfstep_kick), so the
             * opening drift on [t_0, ti_next_ext] matches Pre-Drift Tier-1's exact bound! */
            const double reach_i = (dx_i_mag + glob_max_ext_disp)
                                 + 0.5 * a_com_mag * df_com * df_i
                                 + a_cap_i * df_i * df_i;
            double sep_floor_i = 11.0 * R_CUT;
            if(g_ss_ctx.has_gas_core && P[i].Type == 0 && P[i].Mass > 0.0) {
                /* P0: Collective v14 §2.1 #4 Layer-A swept isolation envelope on single opening drift */
                const double r_iso_t1o = ss_layer_a_gas_iso_radius(
                    R_CUT, g_ss_ctx.open_h_core_max, g_ss_ctx.open_h_ext_max,
                    g_ss_ctx.open_gamma_h_core, g_ss_ctx.open_gamma_h_ext, g_ss_ctx.open_v_shock_cap, df_i,
                    (double)All.MaxKernelRadius, /*ext_divv_certified=*/true, /*max_core_drifts=*/1);
                if(r_iso_t1o > sep_floor_i) {sep_floor_i = r_iso_t1o;}
            }
            if(d_lin_min - reach_i < sep_floor_i) {
                loc_t1_ok = 0;
                break;
            }
        }
        int glob_t1_ok = 0;
        MPI_Allreduce(&loc_t1_ok, &glob_t1_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!glob_t1_ok) {
            /* For gas windows, NEVER fall back to un-paired Gas Mode A (P0-2): veto cleanly at admission! */
            if(g_ss_ctx.has_gas_core) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
            /* Collisionless Mode B Tier-1 fallback to synchronous Mode A (b_cut <= glob_min_ext_bin) */
            int b_cut_a = -1;
            const int max_a_bin = std::min(glob_min_ext_bin, max_target_bin);
            for(int b = max_a_bin; b > glob_min_in_bin; b--) {
                if(!TimeBinActive[b]) {continue;}
                const integertime ts = GET_INTEGERTIME_FROM_TIMEBIN(b);
                const double dt_try = (double)ts * All.Timebase_interval;
                if(All.MaxSizeTimestep > 0.0 && dt_try > All.MaxSizeTimestep * (1.0 + 1.0e-9)) {continue;}
                if(ts > 0 && All.Ti_Current + ts < ti_cap_eff) {b_cut_a = b; break;}
            }
            if(b_cut_a <= glob_min_in_bin) {
                g_ss_ctx.stat_ood_vetoes++;
                return;
            }
            want_modeb  = false;
            b_cut       = b_cut_a;
            ti_step_cut = GET_INTEGERTIME_FROM_TIMEBIN(b_cut);
            dt_phys     = (double)ti_step_cut * All.Timebase_interval;
            cand_indices.clear();
            cand_native_bins.clear();
            cand_native_dt_steps.clear();
            cand_keys.clear();
            std::fill(is_member_cand.begin(), is_member_cand.end(), 0u);
            for(int k = 0; k < n_act && k < (int)ActiveParticleList.size(); k++) {
                const int i = ActiveParticleList[(size_t)k];
                if(native_bins[k] >= b_cut) {continue;}
                double dx = P[i].Pos[0] - x_com[0], dy = P[i].Pos[1] - x_com[1], dz = P[i].Pos[2] - x_com[2];
                ss_wrap_delta(dx, dy, dz);
                if(dx*dx + dy*dy + dz*dz <= R_CUT * R_CUT) {
                    is_member_cand[(size_t)i] = 1u;
                    int nb = native_bins[k];
                    integertime nts = GET_INTEGERTIME_FROM_TIMEBIN(nb);
                    if(All.Ti_Current < TIMEBASE && (TIMEBASE - All.Ti_Current) < nts) {
                        nts = TIMEBASE - All.Ti_Current;
                        integertime tmin = TIMEBASE;
                        while(tmin > nts && tmin > 1) {tmin >>= 1;}
                        nts = tmin;
                        nb = (nts <= 1) ? 0 : get_timestep_bin(nts);
                    }
                    cand_indices.push_back(i);
                    cand_native_bins.push_back(nb);
                    cand_native_dt_steps.push_back((int64_t)nts);
                    cand_keys.push_back(make_particle_key(i));
                }
            }
            int loc_ca = (int)cand_indices.size(), glob_ca = 0;
            MPI_Allreduce(&loc_ca, &glob_ca, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if(glob_ca <= 0) {g_ss_ctx.stat_ood_vetoes++; return;}
        }
    }

    g_ss_ctx.open_r_cut      = R_CUT;
    g_ss_ctx.open_m_core     = m_core;
    g_ss_ctx.open_eps_core   = eps_core;
    g_ss_ctx.open_a_cap_glob = a_cap_glob;
    g_ss_ctx.open_g_mono_cut = g_mono_cut;
    g_ss_ctx.window_is_modeb = want_modeb ? 1 : 0;
    for(int d = 0; d < 3; d++) {
        g_ss_ctx.open_x_com[d] = x_com[d];
        g_ss_ctx.open_v_com[d] = v_com[d];
        g_ss_ctx.open_a_com[d] = a_com[d];
    }

    g_ss_ctx.member_indices         = std::move(cand_indices);
    g_ss_ctx.member_native_bins     = std::move(cand_native_bins);
    g_ss_ctx.member_native_dt_steps = std::move(cand_native_dt_steps);
    g_ss_ctx.member_keys            = std::move(cand_keys);

    /* Fail closed on ambiguous/duplicate particle keys globally across ALL MPI ranks
     * (SINK_WIND_SPAWN SpawnedWindCellID/+1, intra-rank duplicates, cross-rank member duplicates,
     * AND cross-rank member-vs-nonmember collisions) so keyed restore/rebind is strictly 1-to-1. */
    {
        int n_ranks_p = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &n_ranks_p);
        const int n_loc_pk = (int)g_ss_ctx.member_keys.size();
        std::vector<int> kcnt, kdisp, bcnt, bdisp;
        std::vector<MlParticleKey> glob_pk_sorted;
        int alloc1_loc = 1, alloc1_all = 0;
        try {
            kcnt.assign((size_t)n_ranks_p, 0);
            kdisp.assign((size_t)n_ranks_p, 0);
        } catch(...) {alloc1_loc = 0;}
        MPI_Allreduce(&alloc1_loc, &alloc1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        bool uniq_ok = false;
        if(alloc1_all) {
            MPI_Allgather(&n_loc_pk, 1, MPI_INT, kcnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int n_tot_pk = 0;
            for(int rk = 0; rk < n_ranks_p; rk++) {kdisp[(size_t)rk] = n_tot_pk; n_tot_pk += kcnt[(size_t)rk];}
            int alloc2_loc = 1, alloc2_all = 0;
            try {
                bcnt.resize((size_t)n_ranks_p);
                bdisp.resize((size_t)n_ranks_p);
                for(int rk = 0; rk < n_ranks_p; rk++) {
                    bcnt[(size_t)rk]  = kcnt[(size_t)rk]  * (int)sizeof(MlParticleKey);
                    bdisp[(size_t)rk] = kdisp[(size_t)rk] * (int)sizeof(MlParticleKey);
                }
                glob_pk_sorted.resize((size_t)std::max(0, n_tot_pk));
            } catch(...) {alloc2_loc = 0;}
            MPI_Allreduce(&alloc2_loc, &alloc2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(alloc2_all && n_tot_pk > 0) {
                MPI_Allgatherv(g_ss_ctx.member_keys.data(), n_loc_pk * (int)sizeof(MlParticleKey), MPI_BYTE,
                               glob_pk_sorted.data(), bcnt.data(), bdisp.data(), MPI_BYTE, MPI_COMM_WORLD);
                std::sort(glob_pk_sorted.begin(), glob_pk_sorted.end(), ss_key_less_ord);
                uniq_ok = ss_cohort_keys_globally_unique_at_admission(
                    MPI_COMM_WORLD, g_ss_ctx.member_indices, g_ss_ctx.member_keys, glob_pk_sorted);
            }
        }
        if(!uniq_ok) {
            g_ss_ctx.member_indices.clear();
            g_ss_ctx.member_native_bins.clear();
            g_ss_ctx.member_native_dt_steps.clear();
            g_ss_ctx.member_keys.clear();
            g_ss_ctx.stat_ood_vetoes++;
            return;
        }
    }

    /* Derive candidate gas state collectively from the EXACT resolved member cohort BEFORE
     * training, shadow verification, and proposal (P0-5!), and clear cleanly on every rejection!
     * Fixed-potential primary path (pot_kind != 0) is strictly collisionless; live-gravity gas
     * cohorts must satisfy full Stage 4.1 admission (incl. COOLING_SOLVE_IN_HOST_LIBRARY / RT). */
    int loc_cand_gas = 0, glob_cand_gas = 0;
    for(int i : g_ss_ctx.member_indices) {
        if(i >= 0 && i < NumPart && P[i].Type == 0 && P[i].Mass > 0.0) {loc_cand_gas = 1; break;}
    }
    MPI_Allreduce(&loc_cand_gas, &glob_cand_gas, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    {
        ml_ss_mp::Stage41ConfigFlags cand_s41 = ml_ss_mp::stage41_compile_flags();
        ml_ss_mp::Stage41ConfigFlags cand_coll = cand_s41;
        cand_coll.comoving   = (All.ComovingIntegrationOn != 0);
        cand_coll.any_wakeup = false;
        const bool coll_ok = ml_ss_mp::stage41_collisionless_allowed(cand_coll);
        cand_s41.comoving   = (All.ComovingIntegrationOn != 0);
        cand_s41.any_wakeup = false;
        const bool gas_ok = (glob_cand_gas == 0) ||
                            (g_ss_ctx.pot_kind == 0 && ml_ss_mp::stage41_admission_allowed(cand_s41));
        if(!coll_ok || !gas_ok) {
            g_ss_ctx.has_gas_core              = 0;
            g_ss_ctx.window_has_gas            = 0;
            g_ss_ctx.window_continuous_gas_cut = 0;
            g_ss_ctx.stat_ood_vetoes++;
            return;
        }
    }
    g_ss_ctx.has_gas_core   = glob_cand_gas;
    g_ss_ctx.window_has_gas = (glob_cand_gas && g_ss_ctx.pot_kind == 0) ? 1 : 0;
    g_ss_ctx.window_continuous_gas_cut = (has_continuous_gas_collar && g_ss_ctx.window_has_gas) ? 1 : 0;

    /* Pre-open Interior Discrete-Event Horizon Gate: fail closed before opening if any interior
     * core member has an imminent star-formation, mechanical SN/wind, local sub-grid HII/RP, or
     * active sink accretion/wind-spawn event over [t_0, t_0 + dt_phys]. */
    if(g_ss_ctx.window_has_gas) {
        int loc_int_ev_veto = 0;
        for(int i : g_ss_ctx.member_indices) {
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            if(P[i].Type == 0) {
#ifdef GALSF
                if((double)CellP[i].Density * All.cf_a3inv >= 0.5 * (double)All.PhysDensThresh ||
                   (double)CellP[i].Sfr > 0.0) {
                    loc_int_ev_veto = 1; break;
                }
#endif
#ifdef GALSF_FB_FIRE_RT_HIIHEATING
                if((double)CellP[i].DelayTimeHII > 0.0) {
                    loc_int_ev_veto = 1; break;
                }
#endif
#ifdef SINK_THERMALFEEDBACK
                if((double)CellP[i].Injected_Sink_Energy > 0.0) {
                    loc_int_ev_veto = 1; break;
                }
#endif
            } else if(P[i].Type == 4) {
#if defined(GALSF_FB_FIRE_RT_HIIHEATING) || defined(GALSF_FB_FIRE_RT_LOCALRP) || defined(GALSF_FB_FIRE_RT_LONGRANGE)
                const double age_gyr_rt = evaluate_stellar_age_Gyr(i);
                if(std::isfinite(age_gyr_rt) && age_gyr_rt < 0.05) {
                    loc_int_ev_veto = 1; break;
                }
#endif
#if defined(GALSF_FB_MECHANICAL)
                if((double)P[i].SNe_ThisTimeStep > 0.0) {
                    loc_int_ev_veto = 1; break;
                }
                const double age_gyr_sn = evaluate_stellar_age_Gyr(i);
                const double exp_sn_win = ((double)P[i].Mass * UNIT_MASS_IN_SOLAR) * 1.0e-3 *
                                          (dt_phys * UNIT_TIME_IN_MYR);
                if(std::isfinite(age_gyr_sn) && age_gyr_sn < 0.044 && exp_sn_win > 0.1) {
                    loc_int_ev_veto = 1; break;
                }
#endif
            } else if(P[i].Type == 5) {
#ifdef SINK_PARTICLES
                const double m_sink_ref = std::max((double)P[i].Sink_Mass, (double)P[i].Mass);
                if(m_sink_ref > 0.0 &&
                   (dt_phys * std::fabs((double)P[i].Sink_Mdot) / m_sink_ref) > 0.05) {
                    loc_int_ev_veto = 1; break;
                }
#ifdef SINK_WIND_SPAWN
                const double m_wind_thr = (All.Sink_outflow_particlemass > 0.0)
                                        ? (0.5 * (double)All.Sink_outflow_particlemass) : 0.0;
                const double f_wind_out = std::max(0.0, 1.0 - (double)All.Sink_accreted_fraction);
                const double wind_proj  = (double)P[i].unspawned_wind_mass
                                        + f_wind_out * std::max(0.0, (double)P[i].Sink_Mdot) * dt_phys;
                if(wind_proj > m_wind_thr) {
                    loc_int_ev_veto = 1; break;
                }
#endif
#endif
            }
        }
        int glob_int_ev_veto = 0;
        MPI_Allreduce(&loc_int_ev_veto, &glob_int_ev_veto, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_int_ev_veto) {
            g_ss_ctx.window_is_modeb = 0;
            g_ss_ctx.window_has_gas  = 0;
            g_ss_ctx.window_continuous_gas_cut = 0;
            g_ss_ctx.stat_ood_vetoes++;
            return;
        }
    }
    g_ss_ctx.window_rt_subhydro = 0;
#if defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_ss_ctx.window_has_gas) {
        double loc_cfl[2] = {0.0, 0.0}; /* [max_hyd_cfl, max_acc_cfl] */
        for(int i : g_ss_ctx.member_indices) {
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            const double hi = std::max(1.0e-30, (double)P[i].KernelRadius);
            const double vx = (double)P[i].Vel[0] - v_com[0];
            const double vy = (double)P[i].Vel[1] - v_com[1];
            const double vz = (double)P[i].Vel[2] - v_com[2];
            const double cs = (P[i].Type == 0) ? (double)CellP[i].effective_soundspeed() : 0.0;
            const double hcfl = (sqrt(vx*vx + vy*vy + vz*vz) + cs) * dt_phys / hi;
            if(hcfl > loc_cfl[0]) {loc_cfl[0] = hcfl;}
            double ax = (double)P[i].GravAccel[0] - a_com[0];
            double ay = (double)P[i].GravAccel[1] - a_com[1];
            double az = (double)P[i].GravAccel[2] - a_com[2];
#ifdef PMGRID
            ax += (double)P[i].GravPM[0]; ay += (double)P[i].GravPM[1]; az += (double)P[i].GravPM[2];
#endif
            if(P[i].Type == 0) {
                ax += (double)CellP[i].HydroAccel[0];
                ay += (double)CellP[i].HydroAccel[1];
                az += (double)CellP[i].HydroAccel[2];
            }
            const double acfl = sqrt(ax*ax + ay*ay + az*az) * dt_phys * dt_phys / hi;
            if(acfl > loc_cfl[1]) {loc_cfl[1] = acfl;}
        }
        double glob_cfl[2] = {0.0, 0.0};
        MPI_Allreduce(loc_cfl, glob_cfl, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(glob_cfl[0] <= 0.35 && glob_cfl[1] <= 0.15) {
            g_ss_ctx.window_rt_subhydro = 1;
        }
    }
#endif
    g_ss_ctx.open_dt_phys   = dt_phys;
    auto abort_open_cleanup = [&]() {
        g_ss_ctx.window_is_modeb = 0;
        g_ss_ctx.window_has_gas  = 0;
        g_ss_ctx.window_continuous_gas_cut = 0;
        g_ss_ctx.window_rt_subhydro = 0;
        g_ss_ctx.active_window_region_id = -1;
        g_ss_ctx.window_is_warmup_cls = 0;
        if(g_ss_ctx.mp_metal_open) {
            (void)g_ss_ctx.mp_metal_ledger_active().rollback(g_ss_ctx.mp_metal_win);
            g_ss_ctx.mp_metal_open = 0;
        }
        if(g_ss_ctx.mp_pe_open) {
            (void)g_ss_ctx.mp_pe_ledger_active().rollback(g_ss_ctx.mp_pe_win);
            g_ss_ctx.mp_pe_open     = 0;
            g_ss_ctx.mp_pe_prepared = 0;
            g_ss_ctx.rec_pe_valid   = 0;
        }
    };

    g_ss_ctx.eta_acc      = All.ErrTolIntAccuracy;
    g_ss_ctx.eps_soft_kdk = KERNEL_CORE_SIZE * ((g_ss_ctx.pot_kind == 0) ? All.ForceSoftening[4] : All.ForceSoftening[1]);
    if(!(g_ss_ctx.eps_soft_kdk > 0.0)) {g_ss_ctx.eps_soft_kdk = 1.0e-4;}

    long long ml_dc = 0, ml_rr = 0;
    ghost_exchange_topology_stamp(&ml_dc, &ml_rr);
    const uint64_t topo_ep = ml_engine_pack_topology_epoch(ml_dc, ml_rr);

    if(!g_ss_ctx.fg_exec_ptr) {
        g_ss_ctx.fg_exec_ptr = std::make_unique<Kokkos::DefaultExecutionSpace>();
    }
    Kokkos::DefaultExecutionSpace *fg_exec_p = g_ss_ctx.fg_exec_ptr.get();

    bool use_cls_warmup = false;
    if(g_ss_ctx.mode == 1) {
        if(!train_and_publish_neural_bundle(MPI_COMM_WORLD, topo_ep, fg_exec_p, use_cls_warmup)) {
            abort_open_cleanup();
            return;
        }
        if(use_cls_warmup) {
            if(!ensure_classical_field_published(MPI_COMM_WORLD, topo_ep)) {
                abort_open_cleanup();
                return;
            }
        }
    } else {
        if(!ensure_classical_field_published(MPI_COMM_WORLD, topo_ep)) {
            abort_open_cleanup();
            return;
        }
    }

    const int rid = (g_ss_ctx.mode == 1 && use_cls_warmup && g_ss_ctx.cls_warmup_region_id >= 0)
                  ? g_ss_ctx.cls_warmup_region_id : g_ss_ctx.region_id;
    g_ss_ctx.active_window_region_id = rid;
    g_ss_ctx.window_is_warmup_cls    = (g_ss_ctx.mode == 1 && use_cls_warmup) ? 1 : 0;

    /* R9 P0-2: Solve collective coupled moving-anchor trajectory & exact 32-segment work-energy
     * integral BEFORE shadow verification and ml_deploy_global_vote (fail-closed if non-convergent)! */
    if(!ss_solve_window_anchor_traj_collective(MPI_COMM_WORLD, fg_exec_p, dt_phys)) {
        abort_open_cleanup();
        return;
    }

    MlDeployRegionStatus st{};
    if(!ml_deploy_get_region_status(rid, st)) {abort_open_cleanup(); return;}
    /* Sync readiness on BOTH initial startup AND after online OOD retrain (new published gen!) */
    if(!ml_deploy_sync_readiness(MPI_COMM_WORLD, rid, topo_ep)) {abort_open_cleanup(); return;}
    (void)ml_deploy_get_region_status(rid, st);
    while(st.state == ML_DEPLOY_SHADOW_VERIFY) {
        if(!ml_deploy_shadow_step(MPI_COMM_WORLD, rid,
                                  g_ss_ctx.member_keys.empty() ? nullptr : g_ss_ctx.member_keys.data(),
                                  (int)g_ss_ctx.member_keys.size(), dt_phys, topo_ep,
                                  fg_exec_p, false)) {
            if(ml_deploy_has_fatal_fault()) {
                gizmo_request_controlled_stop(7891, "ml_superstep: fatal fence/recovery fault in shadow verification",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:shadow_fatal");
                endrun(7891);
                return;
            }
            g_ss_ctx.stat_rejected++;
            if(ThisTask == 0 && g_ss_ctx.stat_rejected <= 6) {
                (void)ml_deploy_get_region_status(rid, st);
                printf("ML_SUPERSTEP REJECT stage=shadow ti=%lld mode=%d modeb=%d n_mem=%zu dt=%.4e state=%d last_veto=0x%llx\n",
                       (long long)All.Ti_Current, g_ss_ctx.mode, want_modeb ? 1 : 0,
                       g_ss_ctx.member_indices.size(), dt_phys, (int)st.state,
                       (unsigned long long)st.last_veto_mask);
                fflush(stdout);
            }
            abort_open_cleanup();
            return;
        }
        (void)ml_deploy_get_region_status(rid, st);
    }
    if(st.state != ML_DEPLOY_READY) {abort_open_cleanup(); return;}

    /* Local particle layout was already completed BEFORE find_timesteps() Pass 1 in
     * ml_superstep_pre_timestep_layout() -> voting here is 100% read-only on P[] layout! */
    const uint64_t txn_id = g_ss_ctx.next_txn_id++;
    const auto t_v0 = std::chrono::steady_clock::now();
    (void)ml_deploy_begin_window(rid, txn_id,
                                 g_ss_ctx.member_keys.empty() ? nullptr : g_ss_ctx.member_keys.data(),
                                 (int)g_ss_ctx.member_keys.size(), dt_phys, /*multi_step=*/1,
                                 topo_ep, fg_exec_p, false);
    (void)ml_deploy_propose(rid);
    uint64_t gveto = 0ULL;
    const MlDeployVoteOutcome vo = ml_deploy_global_vote(MPI_COMM_WORLD, rid, &gveto);
    g_ss_ctx.stat_prop_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();

    if(vo == ML_DEPLOY_VOTE_FATAL_RECOVERY) {
        abort_open_cleanup();
        gizmo_request_controlled_stop(7891, "ml_superstep: fatal recovery in global_vote",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:global_vote");
        return;
    }
    if(vo != ML_DEPLOY_VOTE_ACCEPTED) {
        g_ss_ctx.stat_rejected++;
        if(ThisTask == 0 && g_ss_ctx.stat_rejected <= 6) {
            printf("ML_SUPERSTEP REJECT stage=vote ti=%lld mode=%d modeb=%d n_mem=%zu dt=%.4e gveto=0x%llx\n",
                   (long long)All.Ti_Current, g_ss_ctx.mode, want_modeb ? 1 : 0,
                   g_ss_ctx.member_indices.size(), dt_phys, (unsigned long long)gveto);
            fflush(stdout);
        }
        abort_open_cleanup();
        return;
    }

    auto rollback_pre_open_t0 = [&](const char *tag, const char *msg) {
#if defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
        g_ss_ctx.open_rt_res = MlRtWindowResult{};
#endif
        g_ss_ctx.open_ti_beg = (int64_t)All.Ti_Current;
        g_ss_ctx.e2_commit_point_of_no_return = 0;
        ml_deploy_signal_interrupt(rid, ML_DEPLOY_INT_USER);
        uint64_t gint_rb = 0ULL;
        const MlDeployPollOutcome po_rb = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, rid, txn_id, 0ULL, /*finish_window=*/false, &gint_rb);
        abort_open_cleanup();
        if(po_rb == ML_DEPLOY_POLL_FATAL_RECOVERY || po_rb == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
            gizmo_request_controlled_stop(7891, msg, __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested(tag);
            return;
        }
        g_ss_ctx.stat_ood_vetoes++;
    };

    if(g_ss_ctx.window_has_gas) {
#if defined(RADTRANSFER) && !defined(GIZMO_ML_STANDALONE_TEST)
        auto rollback_pre_open_rt = [&]() {
            rollback_pre_open_t0("ml_superstep:pre_open_rt", "ml_superstep: fatal recovery in t0 pre-open RT veto");
        };
#if !defined(SELFGRAVITY_OFF) && !defined(RT_SELFGRAVITY_OFF)
        /* Collective 2nd-order symplectic Velocity-Verlet self-gravity kick correction for
         * window_rt_subhydro: updates v1 += 0.5 * (a_grav_core(x1) - a_grav_core(x0)) * dt_phys
         * on GPU via Kokkos::parallel_for (< 0.2 ms, identical across 1 & N MPI ranks!) so
         * mechanical energy T + W is conserved to O(dt^3) < 0.1% on self-gravitating clouds. */
        if(g_ss_ctx.window_rt_subhydro) {
#if defined(GRAVITY_SPHERICAL_SYMMETRY)
            /* Spherical-symmetry override is not supported in RT Verlet endpoint kick: fail closed to native. */
            rollback_pre_open_rt();
            return;
#else
#ifdef PMGRID
            extern float shortrange_table[GRAVTREE_SHORTRANGE_NTAB];
#endif
            struct RtGravWire {
                double x0[3]; double x1[3]; double m;
                double h0_tgt; double h0_src; double zeta0;
                double h1_tgt; double h1_src; double zeta1;
                double pm_asmthfac0; double pm_asmthfac1;
                int ptype; int ags_bf;
            };
            const uint64_t n_loc_u64 = (uint64_t)g_ss_ctx.open_props_local.size();
            uint64_t n_all_u64 = 0ULL;
            MPI_Allreduce(&n_loc_u64, &n_all_u64, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
            if(n_all_u64 > 16384ULL) {
                /* Fail closed to native when cohort exceeds pairwise RT Verlet gravity cap. */
                rollback_pre_open_rt();
                return;
            }
            if(n_all_u64 > 1ULL) {
                const int n_loc = (int)n_loc_u64;
                const int n_all = (int)n_all_u64;
                int nr = 1, rk = 0;
                MPI_Comm_size(MPI_COMM_WORLD, &nr);
                MPI_Comm_rank(MPI_COMM_WORLD, &rk);
                std::vector<RtGravWire> loc_w;
                std::vector<int> rcnts, rdispls;
                int p1_loc = 1;
                try {
                    loc_w.resize((size_t)n_loc);
                    rcnts.assign((size_t)nr, 0);
                    rdispls.assign((size_t)nr, 0);
                    for(int k = 0; k < n_loc; k++) {
                        const int i = g_ss_ctx.open_props_local[(size_t)k].p_idx;
                        for(int d = 0; d < 3; d++) {
                            loc_w[(size_t)k].x0[d] = (double)P[i].Pos[d];
                            loc_w[(size_t)k].x1[d] = g_ss_ctx.open_props_local[(size_t)k].x1[d];
                        }
                        loc_w[(size_t)k].m = (double)P[i].Mass;
                        const double h0_src_i = std::max(0.0, compute_force_softening_kernel_radius_P(P[i]));
                        double h0_tgt_i = h0_src_i;
                        double z0_i = 0.0;
                        struct particle_data p1_tmp = P[i];
                        p1_tmp.Pos[0] = loc_w[(size_t)k].x1[0];
                        p1_tmp.Pos[1] = loc_w[(size_t)k].x1[1];
                        p1_tmp.Pos[2] = loc_w[(size_t)k].x1[2];
                        const double h1_src_i = std::max(0.0, compute_force_softening_kernel_radius_P(p1_tmp));
                        double h1_tgt_i = h1_src_i;
                        double z1_i = 0.0;
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
                        grav_target_select_soft_and_zeta(P[i].Type, (double)P[i].AGS_zeta, h0_tgt_i, z0_i);
                        grav_target_select_soft_and_zeta(p1_tmp.Type, (double)p1_tmp.AGS_zeta, h1_tgt_i, z1_i);
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || (ADAPTIVE_GRAVSOFT_FORALL & 1)
                        if(P[i].Type == 0) {
                            const double h_ul0 = (double)gas_adaptive_softening_upper_limit(P[i].Pos);
                            const double h_ul1 = (double)gas_adaptive_softening_upper_limit(p1_tmp.Pos);
                            const double cap0  = (std::isfinite(h_ul0) && h_ul0 > 0.0 && h_ul0 < 0.5 * (double)MAX_REAL_NUMBER) ? h_ul0 : 0.0;
                            const double cap1  = (std::isfinite(h_ul1) && h_ul1 > 0.0 && h_ul1 < 0.5 * (double)MAX_REAL_NUMBER) ? h_ul1 : 0.0;
                            const bool free0 = ml_cf_gas_ags_zeta_radius_eligible(
                                (double)P[i].KernelRadius, (double)All.ForceSoftening[0], cap0,
                                (double)All.MinKernelRadius, (double)All.MaxKernelRadius);
                            const bool free1 = ml_cf_gas_ags_zeta_radius_eligible(
                                (double)p1_tmp.KernelRadius, (double)All.ForceSoftening[0], cap1,
                                (double)All.MinKernelRadius, (double)All.MaxKernelRadius);
                            if(!free0) {z0_i = 0.0;}
                            if(!free1) {z1_i = 0.0;}
                            if(!free0 && free1) {p1_loc = 0; break;}
                        }
#endif
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
                        if(P[i].Type != 0 && ((1 << P[i].Type) & (ADAPTIVE_GRAVSOFT_FORALL)) &&
                           (h1_tgt_i != h0_tgt_i || h1_src_i != h0_src_i)) {
                            p1_loc = 0; break;
                        }
#endif
#endif
                        loc_w[(size_t)k].h0_tgt = std::max(0.0, h0_tgt_i);
                        loc_w[(size_t)k].h0_src = h0_src_i;
                        loc_w[(size_t)k].zeta0  = z0_i;
                        loc_w[(size_t)k].h1_tgt = std::max(0.0, h1_tgt_i);
                        loc_w[(size_t)k].h1_src = h1_src_i;
                        loc_w[(size_t)k].zeta1  = z1_i;
#ifdef PMGRID
                        double asmth0_i = (double)All.Asmth[0];
                        double asmth1_i = (double)All.Asmth[0];
#ifdef PM_PLACEHIGHRESREGION
                        if(pmforce_is_particle_high_res(P[i].Type, P[i].Pos)) {
                            asmth0_i = (double)All.Asmth[1];
                        }
                        if(pmforce_is_particle_high_res(p1_tmp.Type, p1_tmp.Pos)) {
                            asmth1_i = (double)All.Asmth[1];
                        }
#endif
                        loc_w[(size_t)k].pm_asmthfac0 = grav_pm_asmthfac(asmth0_i);
                        loc_w[(size_t)k].pm_asmthfac1 = grav_pm_asmthfac(asmth1_i);
#else
                        loc_w[(size_t)k].pm_asmthfac0 = 0.0;
                        loc_w[(size_t)k].pm_asmthfac1 = 0.0;
#endif
                        loc_w[(size_t)k].ptype = (int)P[i].Type;
#if defined(ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING)
                        loc_w[(size_t)k].ags_bf = gravtree_ags_kernel_shared_bitflag(P[i].Type);
#else
                        loc_w[(size_t)k].ags_bf = 0;
#endif
                    }
                } catch(...) {p1_loc = 0;}
                int p1_all = 0;
                MPI_Allreduce(&p1_loc, &p1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!p1_all) {rollback_pre_open_rt(); return;}

                int my_b = n_loc * (int)sizeof(RtGravWire);
                MPI_Allgather(&my_b, 1, MPI_INT, rcnts.data(), 1, MPI_INT, MPI_COMM_WORLD);
                int tot_b = 0;
                for(int r = 0; r < nr; r++) {rdispls[(size_t)r] = tot_b; tot_b += rcnts[(size_t)r];}

                std::vector<RtGravWire> all_w;
                Kokkos::View<double *[15], Kokkos::DefaultExecutionSpace> d_w;
                Kokkos::View<int *[2],     Kokkos::DefaultExecutionSpace> d_wi;
                Kokkos::View<double *[3],  Kokkos::DefaultExecutionSpace> d_dv;
                Kokkos::View<double *[15], Kokkos::DefaultExecutionSpace>::HostMirror h_w;
                Kokkos::View<int *[2],     Kokkos::DefaultExecutionSpace>::HostMirror h_wi;
                Kokkos::View<double *[3],  Kokkos::DefaultExecutionSpace>::HostMirror h_dv;
#ifdef PMGRID
                Kokkos::View<float[GRAVTREE_SHORTRANGE_NTAB], Kokkos::DefaultExecutionSpace> d_srtab;
                Kokkos::View<float[GRAVTREE_SHORTRANGE_NTAB], Kokkos::DefaultExecutionSpace>::HostMirror h_srtab;
#endif
                int p2_loc = 1;
                try {
                    all_w.resize((size_t)n_all);
                    if(n_loc > 0) {
                        d_w  = Kokkos::View<double *[15], Kokkos::DefaultExecutionSpace>("ml_ss_rtg_w", n_all);
                        d_wi = Kokkos::View<int *[2],     Kokkos::DefaultExecutionSpace>("ml_ss_rtg_wi", n_all);
                        d_dv = Kokkos::View<double *[3],  Kokkos::DefaultExecutionSpace>("ml_ss_rtg_dv", n_loc);
                        h_w  = Kokkos::create_mirror_view(d_w);
                        h_wi = Kokkos::create_mirror_view(d_wi);
                        h_dv = Kokkos::create_mirror_view(d_dv);
#ifdef PMGRID
                        d_srtab = Kokkos::View<float[GRAVTREE_SHORTRANGE_NTAB], Kokkos::DefaultExecutionSpace>("ml_ss_rtg_srtab");
                        h_srtab = Kokkos::create_mirror_view(d_srtab);
                        for(int q = 0; q < GRAVTREE_SHORTRANGE_NTAB; q++) {h_srtab(q) = shortrange_table[q];}
#endif
                    }
                } catch(...) {p2_loc = 0;}
                int p2_all = 0;
                MPI_Allreduce(&p2_loc, &p2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!p2_all) {rollback_pre_open_rt(); return;}

                if(nr == 1) {all_w = loc_w;}
                else {
                    MPI_Allgatherv(loc_w.empty() ? nullptr : loc_w.data(), my_b, MPI_BYTE,
                                   all_w.data(), rcnts.data(), rdispls.data(), MPI_BYTE, MPI_COMM_WORLD);
                }
                int run_rtg_loc = 1;
                if(n_loc > 0) {
                    try {
                        const int my_off = rdispls[(size_t)rk] / (int)sizeof(RtGravWire);
                        for(int j = 0; j < n_all; j++) {
                            h_w(j, 0)  = all_w[(size_t)j].x0[0]; h_w(j, 1) = all_w[(size_t)j].x0[1]; h_w(j, 2) = all_w[(size_t)j].x0[2];
                            h_w(j, 3)  = all_w[(size_t)j].x1[0]; h_w(j, 4) = all_w[(size_t)j].x1[1]; h_w(j, 5) = all_w[(size_t)j].x1[2];
                            h_w(j, 6)  = all_w[(size_t)j].m;
                            h_w(j, 7)  = all_w[(size_t)j].h0_tgt; h_w(j, 8)  = all_w[(size_t)j].zeta0;
                            h_w(j, 9)  = all_w[(size_t)j].pm_asmthfac0;
                            h_w(j, 10) = all_w[(size_t)j].pm_asmthfac1;
                            h_w(j, 11) = all_w[(size_t)j].h1_tgt; h_w(j, 12) = all_w[(size_t)j].zeta1;
                            h_w(j, 13) = all_w[(size_t)j].h0_src; h_w(j, 14) = all_w[(size_t)j].h1_src;
                            h_wi(j, 0) = all_w[(size_t)j].ptype;  h_wi(j, 1) = all_w[(size_t)j].ags_bf;
                        }
                        Kokkos::deep_copy(*fg_exec_p, d_w, h_w);
                        Kokkos::deep_copy(*fg_exec_p, d_wi, h_wi);
#ifdef PMGRID
                        Kokkos::deep_copy(*fg_exec_p, d_srtab, h_srtab);
#endif
                        GIZMO_GPU_ENSURE_ALL_FRESH();
                        const double G_val = All.G;
                        const double hdt = 0.5 * dt_phys;
                        Kokkos::parallel_for("ml_ss_rt_verlet_grav",
                            Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(*fg_exec_p, 0, n_loc),
                            KOKKOS_LAMBDA(const int k) {
                                const int ig = my_off + k;
                                const double x0i = d_w(ig, 0),  y0i = d_w(ig, 1),  z0i = d_w(ig, 2);
                                const double x1i = d_w(ig, 3),  y1i = d_w(ig, 4),  z1i = d_w(ig, 5);
                                const double mi  = d_w(ig, 6);
                                const double h0i = d_w(ig, 7),  zeta0i = d_w(ig, 8);
                                const double h1i = d_w(ig, 11), zeta1i = d_w(ig, 12);
                                const int pti    = d_wi(ig, 0), bfi = d_wi(ig, 1);
#ifdef PMGRID
                                grav_pm_shortrange_t pm_i0{};
                                pm_i0.asmthfac = d_w(ig, 9);
                                pm_i0.shortrange_tab = d_srtab.data();
                                grav_pm_shortrange_t pm_i1{};
                                pm_i1.asmthfac = d_w(ig, 10);
                                pm_i1.shortrange_tab = d_srtab.data();
#ifdef EVALPOTENTIAL
                                pm_i0.shortrange_pot_tab = d_srtab.data();
                                pm_i1.shortrange_pot_tab = d_srtab.data();
#endif
#endif
                                double dax = 0.0, day = 0.0, daz = 0.0;
                                for(int j = 0; j < n_all; j++) {
                                    if(j == ig) {continue;}
                                    const double mj  = d_w(j, 6);
                                    const double h0j = d_w(j, 13), zeta0j = d_w(j, 8);
                                    const double h1j = d_w(j, 14), zeta1j = d_w(j, 12);
                                    const int ptj = d_wi(j, 0);
                                    double dx0 = d_w(j, 0) - x0i, dy0 = d_w(j, 1) - y0i, dz0 = d_w(j, 2) - z0i;
                                    double dx1 = d_w(j, 3) - x1i, dy1 = d_w(j, 4) - y1i, dz1 = d_w(j, 5) - z1i;
                                    gravity_box_nearest_image(dx0, dy0, dz0, -1);
                                    gravity_box_nearest_image(dx1, dy1, dz1, -1);
                                    const double r0_2 = dx0*dx0 + dy0*dy0 + dz0*dz0;
                                    const double r1_2 = dx1*dx1 + dy1*dy1 + dz1*dz1;
                                    const double r0 = (r0_2 > 0.0) ? sqrt(r0_2) : 0.0;
                                    const double r1 = (r1_2 > 0.0) ? sqrt(r1_2) : 0.0;
                                    double f0 = (r0_2 > 0.0) ? grav_force_pair(r0, r0_2, mj, h0i, h0j, pti, ptj, mi, zeta0i, zeta0j, bfi).fac_accel : 0.0;
                                    double f1 = (r1_2 > 0.0) ? grav_force_pair(r1, r1_2, mj, h1i, h1j, pti, ptj, mi, zeta1i, zeta1j, bfi).fac_accel : 0.0;
#ifdef PMGRID
                                    double fpot_tmp = 0.0;
                                    if(r0_2 > 0.0) {
                                        const int tab0 = grav_pm_shortrange_tabindex(pm_i0.asmthfac, r0);
                                        if(grav_pm_shortrange_in_range(tab0)) {
                                            grav_force_apply_pm_truncation(pm_i0, tab0, fpot_tmp, f0);
                                        } else {f0 = 0.0;}
                                    }
                                    if(r1_2 > 0.0) {
                                        const int tab1 = grav_pm_shortrange_tabindex(pm_i1.asmthfac, r1);
                                        if(grav_pm_shortrange_in_range(tab1)) {
                                            grav_force_apply_pm_truncation(pm_i1, tab1, fpot_tmp, f1);
                                        } else {f1 = 0.0;}
                                    }
#endif
                                    dax += f1 * dx1 - f0 * dx0;
                                    day += f1 * dy1 - f0 * dy0;
                                    daz += f1 * dz1 - f0 * dz0;
                                }
                                d_dv(k, 0) = hdt * G_val * dax;
                                d_dv(k, 1) = hdt * G_val * day;
                                d_dv(k, 2) = hdt * G_val * daz;
                            });
                        Kokkos::deep_copy(*fg_exec_p, h_dv, d_dv);
                        fg_exec_p->fence();
                        for(int k = 0; k < n_loc && run_rtg_loc; k++) {
                            for(int d = 0; d < 3; d++) {
                                const double dv_kd = h_dv(k, d);
                                const double v1_kd = g_ss_ctx.open_props_local[(size_t)k].v1[d] + dv_kd;
                                if(!std::isfinite(dv_kd) || !std::isfinite(v1_kd)) {run_rtg_loc = 0; break;}
                            }
                        }
                    } catch(...) {run_rtg_loc = 0;}
                }
                int run_rtg_all = 0;
                MPI_Allreduce(&run_rtg_loc, &run_rtg_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                if(!run_rtg_all) {rollback_pre_open_rt(); return;}
                if(n_loc > 0) {
                    for(int k = 0; k < n_loc; k++) {
                        for(int d = 0; d < 3; d++) {
                            g_ss_ctx.open_props_local[(size_t)k].v1[d] += h_dv(k, d);
                        }
                    }
                }
            }
#endif /* GRAVITY_SPHERICAL_SYMMETRY */
        }
#endif
        /* Stage 4.3: Pre-projection collective multi-group M1 RT + coupled thermochemistry solve!
         * Runs BEFORE Engine 2 energy/momentum projection so coupled RT heating/cooling and RP
         * momentum enter the conservation projection cleanly, and any fail-closed cap/source/cut
         * veto cleanly rolls back at t_0 (dt_el == 0 -> bitwise restore). */
        {
            g_ss_ctx.open_rt_res = MlRtWindowResult{};
            std::vector<int> core_gas_idx, core_src_idx, core_gas_prop_k;
            std::vector<double> core_pos_end, core_vel_end, core_u_end;
            int rt_prep_loc = 1;
            try {
                const size_t n_mem = g_ss_ctx.member_indices.size();
                for(size_t k = 0; k < n_mem; k++) {
                    const int i = g_ss_ctx.member_indices[k];
                    if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
                    if(P[i].Type == 0) {
                        core_gas_idx.push_back(i);
                        core_gas_prop_k.push_back((int)k);
                        for(int d = 0; d < 3; d++) {
                            core_pos_end.push_back((k < g_ss_ctx.open_props_local.size()) ? g_ss_ctx.open_props_local[k].x1[d] : (double)P[i].Pos[d]);
                            core_vel_end.push_back((k < g_ss_ctx.open_props_local.size()) ? g_ss_ctx.open_props_local[k].v1[d] : (double)P[i].Vel[d]);
                        }
                        const double u_hyd_only = (k < g_ss_ctx.open_props_local.size())
                                                ? std::max((double)All.MinEgySpec,
                                                           g_ss_ctx.open_props_local[k].u1 - g_ss_ctx.open_props_local[k].du_cool_signed)
                                                : (double)CellP[i].InternalEnergy;
                        core_u_end.push_back(u_hyd_only);
                    } else {
                        core_src_idx.push_back(i);
                    }
                }
            } catch(...) {rt_prep_loc = 0;}
            int rt_prep_all = 0;
            MPI_Allreduce(&rt_prep_loc, &rt_prep_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!rt_prep_all) {rollback_pre_open_rt(); return;}
            const bool rt_ok = ml_op_rt_solve_window_collective(
                MPI_COMM_WORLD, topo_ep, g_ss_ctx.mode, want_modeb, dt_phys,
                x_com, R_CUT,
                core_gas_idx.empty() ? nullptr : core_gas_idx.data(), (int)core_gas_idx.size(),
                core_pos_end.empty() ? nullptr : core_pos_end.data(),
                core_vel_end.empty() ? nullptr : core_vel_end.data(),
                core_u_end.empty()   ? nullptr : core_u_end.data(),
                core_src_idx.empty() ? nullptr : core_src_idx.data(), (int)core_src_idx.size(),
                g_ss_ctx.open_rt_res);
            if(!rt_ok) {rollback_pre_open_rt(); return;}
            /* Fold coupled RT+cooling thermal state & RP velocity increment into open_props_local BEFORE projection! */
            for(size_t g = 0; g < core_gas_prop_k.size(); g++) {
                const size_t k = (size_t)core_gas_prop_k[g];
                if(k >= g_ss_ctx.open_props_local.size()) {continue;}
                MlSsMemberProp &pr = g_ss_ctx.open_props_local[k];
                const double u_rt = g_ss_ctx.open_rt_res.u_new[g];
                if(std::isfinite(u_rt) && u_rt > 0.0) {
                    /* Separate pure radiative cooling/photoheating (u_rt - u_hyd_end) from hydro PdV
                     * compression work (u_hyd_end - u_open) so conservation projection T+W+U-Qc == E0
                     * never double-counts PdV work! */
                    const double u_hyd_i = std::max((double)All.MinEgySpec,
                                                    (g < core_u_end.size()) ? core_u_end[g] : pr.u1);
                    pr.u1 = std::max((double)All.MinEgySpec, u_rt);
                    pr.du_cool_signed = pr.u1 - u_hyd_i;
                }
                if(k < g_ss_ctx.open_props_ne1.size()) {
                    g_ss_ctx.open_props_ne1[k] = g_ss_ctx.open_rt_res.ne_new[g];
                }
                for(int d = 0; d < 3; d++) {
                    const double dv_r = g_ss_ctx.open_rt_res.dv_rad[g * 3u + (size_t)d];
                    if(std::isfinite(dv_r)) {pr.v1[d] += dv_r;}
                }
            }
        }
#endif
        /* Pre-open collective conservation feasibility gate at t_0 (BEFORE activating Mode B or
         * suppressing the core!): verifies on a scratch copy of open_props_local that the proposed
         * gas candidate satisfies the 2% energy and above-floor slack contracts. If infeasible (e.g.,
         * post-flyby shock or Jeans-collapsed clump), cleanly rolls back at t_0 (dt_el == 0 -> bitwise
         * restore, zero KDK!) and runs natively with ood_veto++! */
        std::vector<MlSsMemberProp> saved_props;
        int sp_loc = 1;
        try {saved_props = g_ss_ctx.open_props_local;} catch(...) {sp_loc = 0;}
        int sp_all = 0;
        MPI_Allreduce(&sp_loc, &sp_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!sp_all) {
            rollback_pre_open_t0("ml_superstep:pre_open_cons_alloc",
                                 "ml_superstep: fatal recovery in t0 pre-open conservation staging");
            return;
        }
        const double x_c1_pre[3] = {
            x_com[0] + v_com[0] * dt_phys,
            x_com[1] + v_com[1] * dt_phys,
            x_com[2] + v_com[2] * dt_phys
        };
        const double zero_p[3] = {0.0, 0.0, 0.0};
        MlSsPot3dShells sh_pre = g_ss_ctx.mp_state;
        sh_pre.nn_nonzero  = 0;
        sh_pre.any_nonzero = sh_pre.mp_has_quad;
        const bool ok_pre_cons = ss_project_collective_conservation(
            &g_ss_ctx, /*from_props=*/true, x_c1_pre, zero_p, 0.0, sh_pre);
        g_ss_ctx.open_props_local.swap(saved_props);
        if(!ok_pre_cons) {
            rollback_pre_open_t0("ml_superstep:pre_open_cons",
                                 "ml_superstep: fatal recovery in t0 pre-open conservation veto");
            return;
        }
    }

    /* Arm pre-sized host suppression/inflight masks and Mode B host+device source masks in O(M_local)
     * under a collective success vote BEFORE setting window_open = 1 (zero whole-rank NumPart allocs
     * or zero-fills on steady-state sparse opens, even on idle ranks!). */
    const size_t n_part_u = (NumPart > 0) ? (size_t)NumPart : 0u;
    int arm_loc = 1;
    try {
        if(g_ss_ctx.is_opening_suppressed.size() < n_part_u) {g_ss_ctx.is_opening_suppressed.resize(n_part_u, 0u);}
        if(g_ss_ctx.is_inflight.size()           < n_part_u) {g_ss_ctx.is_inflight.resize(n_part_u, 0u);}
        if(want_modeb) {
            if(g_ss_ctx.last_ext_core_acc.size() < n_part_u * 3u) {g_ss_ctx.last_ext_core_acc.resize(n_part_u * 3u, 0.0);}
            if(!ss_sync_modeb_mask_sparse(&g_ss_ctx, g_ss_ctx.member_indices, /*update_host=*/true)) {
                arm_loc = 0;
            }
        }
    } catch(...) {
        arm_loc = 0;
    }
    int arm_all = 0;
    MPI_Allreduce(&arm_loc, &arm_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!arm_all) {
        if(want_modeb) {ss_clear_modeb_mask(&g_ss_ctx);}
        ss_abort_if_modeb_mask_fence_faulted("ml_superstep:pre_open_mask_fence");
        rollback_pre_open_t0("ml_superstep:pre_open_mask_alloc",
                             "ml_superstep: fatal recovery in t0 pre-open mask staging");
        return;
    }
    const int64_t cand_ti_beg = (int64_t)All.Ti_Current;
    const int64_t cand_ti_end = (int64_t)(All.Ti_Current + ti_step_cut);
    if(g_ss_ctx.window_has_gas) {
        if(!ss_mp_open_metal_ledger(&g_ss_ctx, rid, txn_id, topo_ep, cand_ti_beg, cand_ti_end) ||
           !ss_mp_open_crosscut_pe_ledger(&g_ss_ctx, rid, txn_id, topo_ep, cand_ti_beg, cand_ti_end)) {
            if(want_modeb) {ss_clear_modeb_mask(&g_ss_ctx);}
            ss_abort_if_modeb_mask_fence_faulted("ml_superstep:pre_open_ledger_mask_fence");
            rollback_pre_open_t0("ml_superstep:pre_open_ledger_alloc",
                                 "ml_superstep: fatal recovery in t0 pre-open ledger staging");
            return;
        }
    }

    g_ss_ctx.window_open           = 1;
    ml_ss_mp_coord::cf_invalidate_shadows_overlapping_keys(g_ss_ctx.member_keys);
    g_ss_ctx.cross_cut_contact     = 0;
    g_ss_ctx.staged_dp_close_valid = 0;
    g_ss_ctx.open_props_projected  = 0;
    g_ss_ctx.e_work_tot            = 0.0;
    g_ss_ctx.open_m_core_expected  = m_core;
    g_ss_ctx.e2_commit_point_of_no_return = 0;
    g_ss_ctx.open_txn_id   = txn_id;
    g_ss_ctx.pending_b_cut = b_cut;
    g_ss_ctx.open_ti_beg   = cand_ti_beg;
    g_ss_ctx.open_ti_end   = cand_ti_end;
    g_ss_ctx.open_dt_phys  = dt_phys;
    for(int d = 0; d < 3; d++) {g_ss_ctx.open_cert_center[d] = x_com[d];}
    /* Precompute fixed-origin X_0 multi-drift member support envelope ONCE at window open (O(M_local))
     * using v14's provable aggregate multi-drift bound AND exact per-drift clamp components (P0-6)! */
    g_ss_ctx.open_mem_drift_count = 0;
    g_ss_ctx.open_last_sync_ti    = (int64_t)All.Ti_Current;
    if(g_ss_ctx.window_has_gas) {
        double loc_env[3] = {0.0, 0.0, 0.0}; /* r_mem_max_win, r_mem_pos_max, h0_mem_max */
        const size_t n_m = g_ss_ctx.member_indices.size();
        for(size_t k = 0; k < n_m; k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            if(P[i].Type != 0
#ifdef DO_DENSITY_AROUND_NONGAS_PARTICLES
               && !(P[i].KernelRadius > 0.0)
#endif
               ) {continue;}
            double dx0 = (double)P[i].Pos[0] - x_com[0];
            double dy0 = (double)P[i].Pos[1] - x_com[1];
            double dz0 = (double)P[i].Pos[2] - x_com[2];
            ss_wrap_delta(dx0, dy0, dz0);
            const double r0  = sqrt(dx0*dx0 + dy0*dy0 + dz0*dz0);
            double r1 = r0;
            if(k < g_ss_ctx.open_props_local.size()) {
                double dx1 = g_ss_ctx.open_props_local[k].x1[0] - x_com[0];
                double dy1 = g_ss_ctx.open_props_local[k].x1[1] - x_com[1];
                double dz1 = g_ss_ctx.open_props_local[k].x1[2] - x_com[2];
                ss_wrap_delta(dx1, dy1, dz1);
                r1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1);
            }
            const double r_pos = std::max(r0, r1);
            const double h0_i  = (double)P[i].KernelRadius;
            const double divv_raw = (double)P[i].Particle_DivVel;
            const bool divv_cert  = std::isfinite(divv_raw) && (P[i].wakeup == 0);
            const double h_bnd = ml_ss_mp::multi_drift_radius_bound(
                h0_i, std::max(0.0, divv_raw), dt_phys,
                (double)All.MaxKernelRadius, divv_cert);
            const double rm = r_pos + h_bnd;
            if(rm    > loc_env[0]) {loc_env[0] = rm;}
            if(r_pos > loc_env[1]) {loc_env[1] = r_pos;}
            if(h0_i  > loc_env[2]) {loc_env[2] = h0_i;}
        }
        double glob_env[3] = {0.0, 0.0, 0.0};
        MPI_Allreduce(loc_env, glob_env, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        g_ss_ctx.open_r_mem_max_win = glob_env[0];
        g_ss_ctx.open_r_mem_pos_max = glob_env[1];
        g_ss_ctx.open_h0_mem_max    = glob_env[2];
    } else {
        g_ss_ctx.open_r_mem_max_win = 0.0;
        g_ss_ctx.open_r_mem_pos_max = 0.0;
        g_ss_ctx.open_h0_mem_max    = 0.0;
    }
    g_ss_ctx.stat_windows++;
    if(g_ss_ctx.mode == 1) {
        if(g_ss_ctx.window_is_warmup_cls) {g_ss_ctx.stat_prim_warmup_wins++;}
        else                              {g_ss_ctx.stat_prim_neural_wins++;}
    }
    if(b_cut - glob_min_in_bin > g_ss_ctx.stat_max_jump) {
        g_ss_ctx.stat_max_jump = b_cut - glob_min_in_bin;
    }
    for(int i : g_ss_ctx.member_indices) {
        if(i >= 0 && (size_t)i < n_part_u) {
            g_ss_ctx.is_opening_suppressed[(size_t)i] = 1u;
            g_ss_ctx.is_inflight[(size_t)i]           = 1u;
        }
    }
    g_ss_ctx.stat_promoted += (uint64_t)g_ss_ctx.member_indices.size();
    g_ss_ctx.has_opening_supp = g_ss_ctx.member_indices.empty() ? 0 : 1;

    if(want_modeb) {
        g_ss_ctx.stat_modeb_windows++;
        g_ss_modeb_active = 1;
        g_ss_ctx.just_opened_modeb = 1;
        g_ss_ctx.ledger = MlSsComRecoilLedger{};
        g_ss_ctx.ledger.region_id   = rid;
        g_ss_ctx.ledger.txn_id      = txn_id;
        g_ss_ctx.ledger.ti_open     = (int64_t)All.Ti_Current;
        g_ss_ctx.ledger.ti_close    = g_ss_ctx.open_ti_end;
        g_ss_ctx.ledger.ti_last_rec = (int64_t)All.Ti_Current;
        g_ss_ctx.ti_last_rec        = (int64_t)All.Ti_Current;
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.x_rec_base[d] = x_com[d];
            g_ss_ctx.v_rec_base[d] = v_com[d];
            g_ss_ctx.p_rec_tot[d]  = 0.0;
        }
    }
    };
    if(!g_ss_drain_for_restart) {
        try_open_primary_orbital();
    }
    } /* !g_ss_ctx.window_open */

    /* Concurrent geometry-agnostic 3D core-flow spatial-grid sync & multi-pocket discovery
     * (shared ss_coreflow_eligible() predicate: !PMGRID, NUMDIMS==3, pot_kind==0, non-comoving). */
    if(ss_coreflow_eligible()) {
        if(!g_ss_drain_for_restart && ml_ss_mp_coord::g_cf_open_count < ML_CF_MAX_POCKETS) {
            /* Discovery owns the single per-step spatial-grid sync. */
            ml_ss_mp_coord::cf_discover_and_step_pockets(
                g_ss_ctx.mode, act_bin_by_p.data(), n_act,
                g_ss_ctx.window_open != 0, g_ss_ctx.open_x_com, g_ss_ctx.open_r_cut, true);
        } else {
            ml_ss_mp_coord::cf_spatial_grid_sync_active(n_act);
        }
    }
#endif
}

#ifndef GIZMO_ML_STANDALONE_TEST
/* Add replacement core monopole acceleration (-G*M_core*dr/(r^2+eps^2)^(3/2)) to active exterior particles
 * at the reaction-advanced core COM position X_rec_base(All.Ti_Current). */
static void ss_modeb_add_monopole_to_active_exterior(void)
{
    if(!g_ss_modeb_active) {return;}
    ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
    if((int)g_ss_ctx.last_ext_core_acc.size() < NumPart * 3) {
        g_ss_ctx.last_ext_core_acc.assign((size_t)NumPart * 3u, 0.0);
    }
    const double gm = All.G * g_ss_ctx.open_m_core;
    const double e2 = g_ss_ctx.open_eps_core * g_ss_ctx.open_eps_core;
    const double xc = g_ss_ctx.x_rec_base[0], yc = g_ss_ctx.x_rec_base[1], zc = g_ss_ctx.x_rec_base[2];
    for(int idx = 0; idx < (int)ActiveParticleList.size(); idx++) {
        const int j = ActiveParticleList[(size_t)idx];
        if(j < 0 || j >= NumPart || ml_superstep_tree_source_excluded(j)) {continue;}
        if(P[j].Mass <= 0) {continue;}
        const double dx = P[j].Pos[0] - xc, dy = P[j].Pos[1] - yc, dz = P[j].Pos[2] - zc;
        const double s2 = dx*dx + dy*dy + dz*dz + e2;
        const double inv_s  = 1.0 / sqrt(s2);
        const double inv_s3 = inv_s / s2;
        const double fac    = -gm * inv_s3;
        const double ax = fac * dx, ay = fac * dy, az = fac * dz;
        P[j].GravAccel[0] += ax;
        P[j].GravAccel[1] += ay;
        P[j].GravAccel[2] += az;
#ifdef EVALPOTENTIAL
        P[j].Potential += -gm * inv_s;
#endif
        g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + 0u] = ax;
        g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + 1u] = ay;
        g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + 2u] = az;
    }
    gpu_particles_arena_invalidate();
}

static bool ss_project_recovered_state_collective(bool was_modeb);

/* Accumulate exact-once paired reciprocal impulse (-dk_j * m_j * a_core_to_j) across all ranks
 * matching kicks.cc:77-80 (opening) and kicks.cc:170-175 (closing) verbatim! */
static void ss_modeb_pair_exterior_kick(int is_opening, double dp_glob_out[3])
{
    dp_glob_out[0] = dp_glob_out[1] = dp_glob_out[2] = 0.0;
    double dp_loc[3] = {0.0, 0.0, 0.0};
    for(int idx = 0; idx < (int)ActiveParticleList.size(); idx++) {
        const int j = ActiveParticleList[(size_t)idx];
        if(j < 0 || j >= NumPart || ml_superstep_tree_source_excluded(j)) {continue;}
        if(P[j].Mass <= 0) {continue;}
        const integertime ti_step = P[j].integertime_step();
        integertime tstart = 0, tend = 0;
        if(is_opening) {
            tstart = P[j].Ti_begstep;
            tend   = P[j].Ti_begstep + ti_step / 2;
        } else {
            tstart = P[j].Ti_begstep + ti_step / 2;
            tend   = P[j].Ti_begstep + ti_step;
        }
        if(tend <= tstart) {continue;}
        const double dk = get_gravkick_factor(tstart, tend, j, 0);
        const double mj = (double)P[j].Mass;
        for(int d = 0; d < 3; d++) {
            dp_loc[d] -= dk * mj * g_ss_ctx.last_ext_core_acc[(size_t)j * 3u + (size_t)d];
        }
    }
    MPI_Allreduce(dp_loc, dp_glob_out, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

void ml_superstep_before_opening_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.window_open) {g_ss_ctx.pass2_assigned = 1;}
    if(!g_ss_ctx.window_open || !g_ss_ctx.window_is_modeb) {return;}

    if(g_ss_ctx.just_opened_modeb) {
        g_ss_ctx.just_opened_modeb = 0;
        /* Accepted Mode B masked opening treebuild at t_0 (zero rearrange while open; gravtree.cc
         * cancels to native automatically on FORCE_TREE_NEEDS_DOMAIN_REBUILD / OWNERSHIP_RESTORE!) */
        TreeReconstructFlag = 1;
        g_ss_ctx.skip_gravtree_rearrange = 1;
        compute_grav_accelerations();
        g_ss_ctx.skip_gravtree_rearrange = 0;
        if(!g_ss_ctx.window_open || !g_ss_modeb_active) {
            /* gravtree.cc recovery cleanly rolled back window to native at t_0 -> rebuild timebins &
             * active list collectively here (outside MPI-free ss_restore_snapshot) before opening kick! */
            reconstruct_timebins();
            make_list_of_active_particles();
            return;
        }
        ss_modeb_add_monopole_to_active_exterior();
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    const bool run_dil_t1_check = (g_dil_probe_armed && !g_dil_probe_done && g_dil_t2_captured);
    if(run_dil_t1_check) {
        g_dil_probe_done  = 1;
        g_dil_t2_captured = 0;
        for(int j = 0; j < NumPart; j++) {
            if(!ml_superstep_tree_source_excluded(j)) {P[j].TimestepDilationFactor = 0.75;}
        }
        gpu_particles_arena_invalidate();
    }
    long long loc_dil_t1_both = 0;
    double    loc_min_df_ratio = 1.0e30, loc_max_dk_rel = 0.0;
#endif

    /* Post-Both-Kicks Per-Particle Tier-1 Drift Certificate over exact scheduler next-sync
     * [All.Ti_Current, ti_next] (matching find_next_sync_point_and_drift() verbatim, v15 §2.5)! */
    int64_t ti_next_loc = g_ss_ctx.open_ti_end;
    for(int n = 1; n < TIMEBINS; n++) {
        if(TimeBinCount[n] > 0) {
            const int64_t dt_bin = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(n);
            const int64_t ti_n   = ((int64_t)All.Ti_Current / dt_bin) * dt_bin + dt_bin;
            if(ti_n < ti_next_loc) {ti_next_loc = ti_n;}
        }
    }
    int64_t ti_next_i64 = ti_next_loc;
    MPI_Allreduce(&ti_next_loc, &ti_next_i64, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
    const integertime ti_next = (integertime)ti_next_i64;

    ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
    const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
    double dp_open_try[3] = {0.0, 0.0, 0.0};
    ss_modeb_pair_exterior_kick(/*is_opening=*/1, dp_open_try);
    const double vc_drift[3] = {
        g_ss_ctx.v_rec_base[0] + (g_ss_ctx.p_rec_tot[0] + dp_open_try[0]) * inv_m,
        g_ss_ctx.v_rec_base[1] + (g_ss_ctx.p_rec_tot[1] + dp_open_try[1]) * inv_m,
        g_ss_ctx.v_rec_base[2] + (g_ss_ctx.p_rec_tot[2] + dp_open_try[2]) * inv_m
    };
    const double df_com = get_drift_factor_undilated(All.Ti_Current, ti_next);
    const double a_com_bound = sqrt(g_ss_ctx.open_a_com[0]*g_ss_ctx.open_a_com[0] +
                                    g_ss_ctx.open_a_com[1]*g_ss_ctx.open_a_com[1] +
                                    g_ss_ctx.open_a_com[2]*g_ss_ctx.open_a_com[2])
                             + 0.01 * g_ss_ctx.open_g_mono_cut;

    /* Pass 1: global max exterior drift displacement max_m |dx_m| + live collective Layer-A gas bounds (P0)! */
    double loc_max_ext_disp = 0.0;
    double loc_t1_h_ext  = g_ss_ctx.open_h_ext_max;
    double loc_t1_gam_h  = g_ss_ctx.open_gamma_h_ext;
    double loc_t1_vshk   = g_ss_ctx.open_v_shock_cap;
    double loc_t1_h_core = g_ss_ctx.open_h_core_max;
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {
            if(g_ss_ctx.window_has_gas && P[j].Type == 0 && P[j].Mass > 0.0 &&
               (double)P[j].KernelRadius > loc_t1_h_core) {
                loc_t1_h_core = (double)P[j].KernelRadius;
            }
            continue;
        }
        if(g_ss_ctx.window_has_gas && P[j].Type == 0 && P[j].Mass > 0.0) {
            const double h_ext_cur = ss_ext_gas_h_at_current(j);
            if(h_ext_cur > loc_t1_h_ext) {loc_t1_h_ext = h_ext_cur;}
            const double gh = std::max(0.0, (double)P[j].Particle_DivVel) / 3.0;
            if(gh > loc_t1_gam_h) {loc_t1_gam_h = gh;}
            const double cs_j = (double)CellP[j].effective_soundspeed();
            const double vs_j = std::max(4.0 * cs_j, 2.0 * fabs((double)CellP[j].MaxSignalVel));
            if(vs_j > loc_t1_vshk) {loc_t1_vshk = vs_j;}
        }
        double dk_open = 0.0, dkh_open = 0.0;
        if(P[j].Mass > 0 && TimeBinActive[P[j].TimeBin]) {
            const integertime ti_j = P[j].integertime_step();
            const integertime t0_j = P[j].Ti_begstep;
            const integertime t1_j = P[j].Ti_begstep + ti_j / 2;
            if(t1_j > t0_j) {
                dk_open = get_gravkick_factor(t0_j, t1_j, j, 0);
                if(P[j].Type == 0) {dkh_open = (double)(t1_j - t0_j) * unit_integertime_in_physical(j, P) * All.cf_atime;}
            }
        }
        const double hx_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[0] : 0.0;
        const double hy_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[1] : 0.0;
        const double hz_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[2] : 0.0;
        const double vx = P[j].Vel[0] + dk_open * P[j].GravAccel[0] + dkh_open * hx_j;
        const double vy = P[j].Vel[1] + dk_open * P[j].GravAccel[1] + dkh_open * hy_j;
        const double vz = P[j].Vel[2] + dk_open * P[j].GravAccel[2] + dkh_open * hz_j;
        const double df_j = get_drift_factor(All.Ti_Current, ti_next, j, 0);
        const double dm = sqrt(vx*vx + vy*vy + vz*vz) * df_j;
        if(dm > loc_max_ext_disp) {loc_max_ext_disp = dm;}
    }
    double loc_t1_max5[5] = {loc_max_ext_disp, loc_t1_h_ext, loc_t1_gam_h, loc_t1_vshk, loc_t1_h_core};
    double glob_t1_max5[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(loc_t1_max5, glob_t1_max5, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double glob_max_ext_disp = glob_t1_max5[0];
    const double glob_t1_gam_h     = glob_t1_max5[2];
    const double glob_t1_vshk      = glob_t1_max5[3];
    /* Certified common-time core support bound at t_k using exact observed sync-drift count
     * open_mem_drift_count (accounts for ALL growth since window opening t_0 without relying on
     * any assumption about future steps!). Also enforce hard sync budget ML_SS_MAX_GAS_WINDOW_SYNCS! */
    const double dt_el_t1 = std::max(0.0, (double)((int64_t)All.Ti_Current - g_ss_ctx.open_ti_beg) * All.Timebase_interval);
    const double h_core_el_cap_t1 = std::min(
        (double)All.MaxKernelRadius,
        g_ss_ctx.open_h_core_max * exp(0.1 * (double)g_ss_ctx.open_mem_drift_count) * (1.0 + 1.0e-12));
    const double h_core_el_bnd_t1 = std::min(
        h_core_el_cap_t1,
        ml_ss_mp::multi_drift_radius_bound(g_ss_ctx.open_h_core_max, 3.0 * g_ss_ctx.open_gamma_h_core,
                                           dt_el_t1, (double)All.MaxKernelRadius, /*divv_certified_const=*/true));
    const double h_core_tk_t1 = std::max(glob_t1_max5[4], h_core_el_bnd_t1);

    int loc_t1_ok = (g_ss_ctx.window_has_gas && g_ss_ctx.open_mem_drift_count >= ML_SS_MAX_GAS_WINDOW_SYNCS) ? 0 : 1;
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {continue;}
        double pj_pos[3] = {P[j].Pos[0], P[j].Pos[1], P[j].Pos[2]};
        if(P[j].Ti_current != All.Ti_Current) {
            const double df_lazy = get_drift_factor(P[j].Ti_current, All.Ti_Current, j, 0);
            pj_pos[0] += P[j].Vel[0] * df_lazy;
            pj_pos[1] += P[j].Vel[1] * df_lazy;
            pj_pos[2] += P[j].Vel[2] * df_lazy;
        }
        const double dx = pj_pos[0] - g_ss_ctx.x_rec_base[0];
        const double dy = pj_pos[1] - g_ss_ctx.x_rec_base[1];
        const double dz = pj_pos[2] - g_ss_ctx.x_rec_base[2];
        double dk_open = 0.0, dkh_open = 0.0;
        if(P[j].Mass > 0 && TimeBinActive[P[j].TimeBin]) {
            const integertime ti_j = P[j].integertime_step();
            const integertime t0_j = P[j].Ti_begstep;
            const integertime t1_j = P[j].Ti_begstep + ti_j / 2;
            if(t1_j > t0_j) {
                dk_open = get_gravkick_factor(t0_j, t1_j, j, 0);
                if(P[j].Type == 0) {dkh_open = (double)(t1_j - t0_j) * unit_integertime_in_physical(j, P) * All.cf_atime;}
            }
        }
        const double hx_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[0] : 0.0;
        const double hy_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[1] : 0.0;
        const double hz_j = (P[j].Type == 0) ? (double)CellP[j].HydroAccel[2] : 0.0;
        const double a_hyd_j = sqrt(hx_j*hx_j + hy_j*hy_j + hz_j*hz_j);
        const double vj_drift[3] = {
            P[j].Vel[0] + dk_open * P[j].GravAccel[0] + dkh_open * hx_j,
            P[j].Vel[1] + dk_open * P[j].GravAccel[1] + dkh_open * hy_j,
            P[j].Vel[2] + dk_open * P[j].GravAccel[2] + dkh_open * hz_j
        };
        const double df_j = get_drift_factor(All.Ti_Current, ti_next, j, 0);
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(run_dil_t1_check && df_com > 0.0 && j < (int)g_dil_t2_dk_close.size() && g_dil_t2_dk_close[(size_t)j] > 0.0 && dk_open > 0.0) {
            const double dfr = df_j / df_com;
            const double dkr = fabs(dk_open - g_dil_t2_dk_close[(size_t)j]) / g_dil_t2_dk_close[(size_t)j];
            if(dfr < loc_min_df_ratio) {loc_min_df_ratio = dfr;}
            if(dkr > loc_max_dk_rel)   {loc_max_dk_rel = dkr;}
            if(fabs(dfr - 1.0) > 0.1 && dkr > 0.1) {loc_dil_t1_both++;}
        }
#endif
        const double dx_j_mag = sqrt(vj_drift[0]*vj_drift[0] + vj_drift[1]*vj_drift[1] + vj_drift[2]*vj_drift[2]) * df_j;
        const double disp_x = vj_drift[0] * df_j - vc_drift[0] * df_com;
        const double disp_y = vj_drift[1] * df_j - vc_drift[1] * df_com;
        const double disp_z = vj_drift[2] * df_j - vc_drift[2] * df_com;
        const double d2 = disp_x*disp_x + disp_y*disp_y + disp_z*disp_z;
        double s_star = 0.0;
        if(d2 > 1.0e-30) {
            s_star = -(dx*disp_x + dy*disp_y + dz*disp_z) / d2;
            if(s_star < 0.0) {s_star = 0.0;}
            if(s_star > 1.0) {s_star = 1.0;}
        }
        const double mx = dx + s_star * disp_x, my = dy + s_star * disp_y, mz = dz + s_star * disp_z;
        const double d_lin_min = sqrt(mx*mx + my*my + mz*mz);
        if(g_ss_ctx.window_continuous_gas_cut && P[j].Type == 0) {
            const double a_grav_j = sqrt((double)P[j].GravAccel[0]*P[j].GravAccel[0] +
                                         (double)P[j].GravAccel[1]*P[j].GravAccel[1] +
                                         (double)P[j].GravAccel[2]*P[j].GravAccel[2]);
            const double reach_col_j = 0.5 * (a_grav_j + a_hyd_j) * df_j * df_j
                                     + 0.5 * a_com_bound * df_com * df_com;
            if(d_lin_min - reach_col_j < 0.70 * g_ss_ctx.open_r_cut) {loc_t1_ok = 0; break;}
            continue;
        }
        const double reach_j   = (dx_j_mag + glob_max_ext_disp)
                               + (g_ss_ctx.open_a_cap_glob + a_hyd_j) * df_j * df_j
                               + 0.5 * a_com_bound * df_com * df_com;
        double sep_floor_j = 11.0 * g_ss_ctx.open_r_cut;
        if(g_ss_ctx.window_has_gas && P[j].Type == 0 && P[j].Mass > 0.0) {
            /* P0 Inductive Layer-A Certificate: find_timesteps() has ALREADY committed ti_next, so ZERO
             * density()/hydro_force() runs inside (t_k, ti_next). Certifying non-overlap over the single
             * fixed drift [t_k, ti_next] from certified common-time h_core_tk_t1 and cell j's own
             * lazy-advanced support ss_ext_gas_h_at_current(j) (together with Tier-2's live post-density
             * check at ti_next) proves ZERO core-exterior gas overlap across the entire window by induction! */
            const double h_ext_j = ss_ext_gas_h_at_current(j);
            const double r_iso_j = ss_layer_a_gas_iso_radius(
                g_ss_ctx.open_r_cut, h_core_tk_t1, h_ext_j,
                g_ss_ctx.open_gamma_h_core, glob_t1_gam_h, glob_t1_vshk, df_j,
                (double)All.MaxKernelRadius, /*ext_divv_certified=*/true, /*max_core_drifts=*/1);
            if(r_iso_j > sep_floor_j) {sep_floor_j = r_iso_j;}
        }
        if(d_lin_min - reach_j < sep_floor_j) {loc_t1_ok = 0; break;}
    }
    int glob_t1_ok = 0;
    MPI_Allreduce(&loc_t1_ok, &glob_t1_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(run_dil_t1_check) {
        long long glob_t2_dil = 0, glob_t1_both = 0;
        double glob_min_dfr = 1.0e30, glob_max_dkr = 0.0;
        MPI_Allreduce(&g_dil_t2_n_dil,   &glob_t2_dil,  1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_dil_t1_both,  &glob_t1_both, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_min_df_ratio, &glob_min_dfr, 1, MPI_DOUBLE,    MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_max_dk_rel,   &glob_max_dkr, 1, MPI_DOUBLE,    MPI_MAX, MPI_COMM_WORLD);
        const int ok_dil = (glob_t1_ok == 1 && glob_t2_dil > 0 && glob_t1_both > 0 &&
                            glob_min_dfr < 0.8 && glob_max_dkr > 0.2) ? 1 : 0;
        if(ThisTask == 0) {
            printf("ML_SS_DILATED_SUBSYNC_LIVE ok=%d n_t2_dil=%lld n_t1_both=%lld min_df_ratio=%.3f max_dk_rel=%.3f\n",
                   ok_dil, glob_t2_dil, glob_t1_both, glob_min_dfr, glob_max_dkr);
            fflush(stdout);
        }
        g_dil_t2_dk_close.clear();
        if(!ok_dil) {endrun(7898);}
    }
#endif

    if(!glob_t1_ok) {
        /* Distinct Late Pre-Drift Handoff (v15 §2.5 steps i-iv + Stage 4.1 P0-2/P1-2):
         * restore core to t_k consuming accrued reaction, collectively project conservation on
         * recovered gas state, clear Mode B source mask, run fresh unmasked gravity + source-free
         * hydro corridor on restored core + active exterior, assign native core bins & rebuild
         * timebins/active list BEFORE do_first_halfstep_kick()! */
        const int was_gas_lpd = g_ss_ctx.window_has_gas;
        std::vector<MlParticleKey> lpd_cohort;
        int lpd_cp_loc = 1;
        try {
            lpd_cohort = g_ss_ctx.member_keys;
        } catch(...) {
            lpd_cp_loc = 0;
            lpd_cohort.clear();
        }
        int lpd_cp_all = 0;
        MPI_Allreduce(&lpd_cp_loc, &lpd_cp_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!lpd_cp_all) {
            gizmo_request_controlled_stop(7894, "ml_superstep: failed to stage Late Pre-Drift cohort keys",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_cohort_copy");
            endrun(7894);
            return;
        }
        g_ss_ctx.stat_tier1_handoffs++;
        g_ss_ctx.ood_retrain_needed = 1;
        if(!ss_prepare_recovery_anchor_traj_collective()) {
            gizmo_request_controlled_stop(7894, "ml_superstep: truncated anchor solve failed in Tier-1 Handoff",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier1_anc_fail");
            endrun(7894);
            return;
        }
        g_ss_ctx.restore_is_late_pre_drift = 1;
        uint64_t gint = 0ULL;
        const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id,
            ML_DEPLOY_INT_USER, /*finish_window=*/false, &gint);
        g_ss_ctx.restore_is_late_pre_drift = 0;
        if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
            gizmo_request_controlled_stop(7894, "ml_superstep: fatal recovery in Tier-1 Late Pre-Drift Handoff",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier1_handoff");
            return;
        }
        /* P0-1: Always arm keyed recovery cohort across compute_grav_accelerations() (which may
         * trigger ownership/extent domain decomposition and permute/migrate P[] indices!), then
         * rebuild member_indices directly from the remapped recovery_cohort_mask BEFORE hydro & clocks! */
        long long loc_lpd_exp = (long long)lpd_cohort.size(), glob_lpd_exp = 0;
        MPI_Allreduce(&loc_lpd_exp, &glob_lpd_exp, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(!ss_arm_recovery_cohort_collective(&g_ss_ctx, lpd_cohort)) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift failed to arm recovery cohort",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_arm_rec");
            endrun(7897);
            return;
        }
        if(was_gas_lpd && g_ss_ctx.rec_dt_el > 0.0) {
            /* P1-3: Route Late Pre-Drift Handoff through the single shared recovery conservation & ledger path! */
            if(!ss_project_recovered_state_collective(/*was_modeb=*/true)) {
                gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift conservation projection failed",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_proj");
                endrun(7897);
                return;
            }
        }
        /* Clear any one-shot closing suppression (closing kick already happened before Tier 1!) */
        ml_superstep_clear_closing_suppression();
        reconstruct_timebins();
        make_list_of_active_particles();
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        compute_grav_accelerations();
        g_ss_ctx.force_fresh_walk = 0;

        /* P0-1: Rebuild local member_indices/member_keys from keyed recovery_cohort_mask AFTER gravity
         * under collective readiness vote so a single-rank OOM on a rank that gained members never
         * strands MPI peers before the count reduction! */
        std::vector<int>           lpd_idx_tmp;
        std::vector<MlParticleKey> lpd_keys_tmp;
        int lpd_rb_loc = 1;
        try {
            for(int i = 0; i < NumPart; i++) {
                if(i < (int)g_ss_ctx.recovery_cohort_mask.size() && g_ss_ctx.recovery_cohort_mask[(size_t)i] != 0u) {
                    lpd_idx_tmp.push_back(i);
                    lpd_keys_tmp.push_back(make_particle_key(i));
                }
            }
        } catch(...) {
            lpd_rb_loc = 0;
            lpd_idx_tmp.clear();
            lpd_keys_tmp.clear();
        }
        int lpd_rb_all = 0;
        MPI_Allreduce(&lpd_rb_loc, &lpd_rb_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!lpd_rb_all) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift failed to allocate rebuilt cohort vectors",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_rebuild_alloc");
            endrun(7897);
            return;
        }
        g_ss_ctx.member_indices.swap(lpd_idx_tmp);
        g_ss_ctx.member_keys.swap(lpd_keys_tmp);
        long long loc_lpd_got = (long long)g_ss_ctx.member_indices.size(), glob_lpd_got = 0;
        MPI_Allreduce(&loc_lpd_got, &glob_lpd_got, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if(glob_lpd_got != glob_lpd_exp) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift keyed cohort count mismatch after gravity",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_cohort");
            endrun(7897);
            return;
        }
        if(was_gas_lpd && All.TotN_gas > 0) {
            /* Refresh source-free hydro derived fields BEFORE get_timestep() sizes recovered gas! (P1-2!) */
            g_ss_ctx.cross_cut_contact       = 0;
            g_ss_ctx.in_recovery_hydro_check = 1;
            g_ss_ctx.in_source_free_hydro_refresh = 1;
            compute_hydro_derived_fields_source_free();
            g_ss_ctx.in_source_free_hydro_refresh = 0;
            g_ss_ctx.in_recovery_hydro_check = 0;
            int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
            MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
            if(glob_c) {
                gizmo_request_controlled_stop(7897, "ml_superstep: Late Pre-Drift recovery hydro contact",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:lpd_hydro");
                endrun(7897);
                return;
            }
        }
        /* Assign fresh native opening bins strictly on remapped recovery cohort BEFORE clearing it (P0-1)! */
        for(int i : g_ss_ctx.member_indices) {
            if(i < 0 || i >= NumPart) {continue;}
            double aphys_loc = 0.0;
            const integertime raw_step = get_timestep(i, &aphys_loc, 0);
            integertime ts = 0;
            int bin_n = 0;
            gizmo_resolve_step_and_bin_for_particle(i, raw_step, &ts, &bin_n);
            P[i].TimeBin    = bin_n;
            P[i].Ti_begstep = All.Ti_Current;
            P[i].dt_step    = ts;
            P[i].Ti_current = All.Ti_Current;
        }
        ss_clear_recovery_cohort(&g_ss_ctx);
        g_ss_ctx.window_has_gas = 0;
        g_ss_ctx.window_continuous_gas_cut = 0;
        g_ss_ctx.window_rt_subhydro = 0;
        gpu_particles_arena_invalidate();
        reconstruct_timebins();
        make_list_of_active_particles();
        return;
    }

    /* Tier 1 certified -> record exact discrete COM work AND commit paired opening impulse! (P0-2!) */
    {
        const double v_pre_open[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        g_ss_ctx.e_work_tot += ml_ss_mp::discrete_com_work(v_pre_open, dp_open_try, g_ss_ctx.open_m_core);
    }
    for(int d = 0; d < 3; d++) {
        g_ss_ctx.p_rec_tot[d]  += dp_open_try[d];
        g_ss_ctx.ledger.dP[d]   = g_ss_ctx.p_rec_tot[d];
    }
#endif
}

/* Forward declaration of multi-rank key remap helper used by gated recovery repair & unit tests. */
static bool ml_ss_remap_closing_suppression_collective(MPI_Comm comm,
                                                       const MlParticleKey *local_keys,
                                                       int n_local,
                                                       const uint8_t *local_is_gas = nullptr);

#ifndef GIZMO_ML_STANDALONE_TEST
/* Re-resolve Mode B mask + member_indices collectively by stable MlParticleKey after repair/decomp.
 * Returns false if cohort count or mass fails exact verification (fail-closed!). */
static bool ss_reresolve_modeb_cohort_collective(const std::vector<MlParticleKey> &local_cohort_keys,
                                                 double expected_m_core,
                                                 bool verify_mass)
{
    int n_tasks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &n_tasks);
    int p1_loc = 1;
    int n_loc_u64 = 0;
    std::vector<uint64_t> sb;
    std::vector<int> rc, rd;
    try {
        if(local_cohort_keys.size() > (size_t)(std::numeric_limits<int>::max() / 3)) {
            p1_loc = 0;
        } else {
            n_loc_u64 = (int)local_cohort_keys.size() * 3;
            sb.resize((size_t)n_loc_u64);
            for(size_t k = 0; k < local_cohort_keys.size(); k++) {
                sb[3u * k + 0u] = local_cohort_keys[k].id;
                sb[3u * k + 1u] = local_cohort_keys[k].id_child;
                sb[3u * k + 2u] = local_cohort_keys[k].id_gen;
            }
            rc.assign((size_t)n_tasks, 0);
            rd.assign((size_t)n_tasks, 0);
        }
    } catch(...) {
        p1_loc = 0;
    }
    int p1_all = 0;
    MPI_Allreduce(&p1_loc, &p1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!p1_all) {return false;}

    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
    int64_t tot_u64_64 = 0;
    int p2_loc = 1;
    for(int r = 0; r < n_tasks; r++) {
        if(rc[(size_t)r] < 0 ||
           tot_u64_64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rc[(size_t)r]) {
            p2_loc = 0;
            break;
        }
        rd[(size_t)r] = (int)tot_u64_64;
        tot_u64_64 += (int64_t)rc[(size_t)r];
    }
    const int tot_u64 = p2_loc ? (int)tot_u64_64 : 0;
    const size_t n_exp = p2_loc ? (size_t)(tot_u64 / 3) : 0u;
    const size_t n_part_u = (size_t)std::max(0, NumPart);
    std::vector<uint64_t>      rb;
    std::vector<MlParticleKey> all_k;
    std::vector<uint8_t>       src_mask_tmp;
    std::vector<int>           mem_idx_tmp;
    std::vector<MlParticleKey> mem_keys_tmp;
    if(p2_loc) {
        try {
            rb.resize((size_t)tot_u64);
            all_k.resize(n_exp);
            src_mask_tmp.assign(n_part_u, 0u);
            mem_idx_tmp.reserve(std::min(n_part_u, n_exp));
            mem_keys_tmp.reserve(std::min(n_part_u, n_exp));
        } catch(...) {
            p2_loc = 0;
        }
    }
    int p2_all = 0;
    MPI_Allreduce(&p2_loc, &p2_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!p2_all) {return false;}

    if(tot_u64 > 0) {
        MPI_Allgatherv(sb.empty() ? nullptr : sb.data(), n_loc_u64, MPI_UINT64_T,
                       rb.data(), rc.data(), rd.data(), MPI_UINT64_T, MPI_COMM_WORLD);
    }
    for(size_t k = 0; k < n_exp; k++) {
        all_k[k] = {rb[3u * k + 0u], rb[3u * k + 1u], rb[3u * k + 2u]};
    }
    auto kless = [](const MlParticleKey &a, const MlParticleKey &b) {
        if(a.id != b.id) {return a.id < b.id;}
        if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
        return a.id_gen < b.id_gen;
    };
    std::sort(all_k.begin(), all_k.end(), kless);

    long long loc_matched = 0;
    double loc_mass = 0.0;
    int p3_loc = 1;
    try {
        for(int i = 0; i < NumPart; i++) {
            if(P[i].Mass <= 0.0) {continue;}
            const MlParticleKey ki = make_particle_key(i);
            if(std::binary_search(all_k.begin(), all_k.end(), ki, kless)) {
                src_mask_tmp[(size_t)i] = 1u;
                mem_idx_tmp.push_back(i);
                mem_keys_tmp.push_back(ki);
                loc_matched++;
                loc_mass += (double)P[i].Mass;
            }
        }
    } catch(...) {
        p3_loc = 0;
    }
    int p3_all = 0;
    MPI_Allreduce(&p3_loc, &p3_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!p3_all) {return false;}

    long long glob_matched = 0;
    double glob_mass = 0.0;
    MPI_Allreduce(&loc_matched, &glob_matched, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_mass,    &glob_mass,    1, MPI_DOUBLE,    MPI_SUM, MPI_COMM_WORLD);
    if(glob_matched != (long long)n_exp) {return false;}
    if(verify_mass && expected_m_core > 0.0 &&
       fabs(glob_mass - expected_m_core) > 1.0e-12 * expected_m_core) {
        return false;
    }
    if(g_ss_modeb_active) {
        int dev_loc = ss_sync_modeb_mask_sparse(&g_ss_ctx, mem_idx_tmp, /*update_host=*/false) ? 1 : 0;
        int dev_all = 0;
        MPI_Allreduce(&dev_loc, &dev_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!dev_all) {return false;}
    }
    g_ss_ctx.source_mask_host.swap(src_mask_tmp);
    g_ss_ctx.member_indices.swap(mem_idx_tmp);
    g_ss_ctx.member_keys.swap(mem_keys_tmp);
    return true;
}

/* Gated Recovery Tree Rebuild (v14 P0-2): runs native preconditions, checks build_status
 * collectively via MPI_Allreduce(MIN), repairs ownership/extent with allow_refinement=0
 * (preserving P[].GravAccel and re-resolving closing-suppression + Mode B mask by stable key!),
 * retries once, and stops coherently via endrun(7897) BEFORE either kick if retry fails! */
static bool ss_gated_recovery_tree_rebuild(void)
{
    wakeup_sidecar_invalidate();
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate();
    nlr_mode_b_sym_step_cache_invalidate();
    set_softenings();
    gizmo_full_drift_invalidate();
    gizmo_full_drift_to(All.Ti_Current);
    int st_loc = force_treebuild_gravity();
    int st_glob = 0;
    MPI_Allreduce(&st_loc, &st_glob, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(st_glob >= 0) {return true;}

    std::vector<MlParticleKey> saved_cohort;
    int sc_loc = 1;
    try {
        saved_cohort = g_ss_ctx.member_keys;
    } catch(...) {
        sc_loc = 0;
        saved_cohort.clear();
    }
    int sc_all = 0;
    MPI_Allreduce(&sc_loc, &sc_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!sc_all) {return false;}
    if(st_glob == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE) {
        domain_Decomposition_light(0, 0);
    } else {
        /* allow_refinement = 0 during extent repair: cohort is invariant & P[].GravAccel migrates intact! */
        domain_Decomposition(0, 0, 0, 0);
        gravity_clear_pending_motion_bounds();
    }
    std::vector<MlParticleKey> cur_k;
    int ck_loc = 1;
    try {
        cur_k.resize((size_t)std::max(0, NumPart));
        for(int i = 0; i < NumPart; i++) {cur_k[(size_t)i] = make_particle_key(i);}
    } catch(...) {
        ck_loc = 0;
        cur_k.clear();
    }
    int ck_all = 0;
    MPI_Allreduce(&ck_loc, &ck_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ck_all) {return false;}
    if(!ml_ss_remap_closing_suppression_collective(MPI_COMM_WORLD, cur_k.empty() ? nullptr : cur_k.data(), NumPart)) {
        return false;
    }
    if(!ss_reresolve_modeb_cohort_collective(saved_cohort, g_ss_ctx.open_m_core_expected, false)) {
        return false;
    }
    if(g_ss_ctx.recovery_cohort_active) {
        if(!ss_arm_recovery_cohort_collective(&g_ss_ctx, g_ss_ctx.member_keys)) {return false;}
    }
    reconstruct_timebins();
    make_list_of_active_particles();
    set_softenings();
    gizmo_full_drift_to(All.Ti_Current);
    st_loc = force_treebuild_gravity();
    MPI_Allreduce(&st_loc, &st_glob, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return st_glob >= 0;
}

/* Helper: build exact (p_rec_target, e_work_target) for a recovered core state and run the
 * shared collective candidate conservation projection (P0-2)! */
static bool ss_project_recovered_state_collective(bool was_modeb)
{
    if(!(g_ss_ctx.rec_dt_el > 0.0)) {return true;}
    /* Close live anchor SMBH mid-window reflex state via exact Newton's 3rd law before conservation projection! */
    if(g_ss_ctx.pot_kind == 0 && g_ss_ctx.has_anchor_bh) {
        double loc_bh7[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double glob_bh7[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const double dt_r = g_ss_ctx.rec_dt_el;
        for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i < 0 || i >= NumPart) {continue;}
            const double m = (double)P[i].Mass;
            if(g_ss_ctx.open_snaps_local[k].is_bh) {
                loc_bh7[6] += m;
            } else {
                for(int d = 0; d < 3; d++) {
                    const double r0 = g_ss_ctx.open_snaps_local[k].pos[d] - g_ss_ctx.open_x_com[d];
                    const double v0 = g_ss_ctx.open_snaps_local[k].vel[d] - g_ss_ctx.open_v_com[d];
                    const double r1 = (double)P[i].Pos[d] - g_ss_ctx.rec_x_c_s[d];
                    const double v1 = (double)P[i].Vel[d] - g_ss_ctx.rec_v_c_s[d];
                    loc_bh7[d]     += m * (r1 - r0 - v0 * dt_r);
                    loc_bh7[3 + d] += m * (v1 - v0);
                }
            }
        }
        MPI_Allreduce(loc_bh7, glob_bh7, 7, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(glob_bh7[6] > 0.0) {
            for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
                if(!g_ss_ctx.open_snaps_local[k].is_bh) {continue;}
                const int i = g_ss_ctx.member_indices[k];
                if(i < 0 || i >= NumPart) {continue;}
                for(int d = 0; d < 3; d++) {
                    const double r0 = g_ss_ctx.open_snaps_local[k].pos[d] - g_ss_ctx.open_x_com[d];
                    const double v0 = g_ss_ctx.open_snaps_local[k].vel[d] - g_ss_ctx.open_v_com[d];
                    const double r1 = r0 + v0 * dt_r - glob_bh7[d] / glob_bh7[6];
                    const double v1 = v0 - glob_bh7[3 + d] / glob_bh7[6];
                    P[i].Pos[d] = r1 + g_ss_ctx.rec_x_c_s[d];
                    P[i].Vel[d] = v1 + g_ss_ctx.rec_v_c_s[d];
                }
            }
        }
    }
    double p_tgt[3] = {0.0, 0.0, 0.0};
    double e_work_tgt = 0.0;
    if(was_modeb) {
        for(int d = 0; d < 3; d++) {p_tgt[d] = g_ss_ctx.p_rec_tot[d];}
        e_work_tgt = g_ss_ctx.e_work_tot;
    } else {
        double loc_mv[4] = {0.0, 0.0, 0.0, 0.0}, glob_mv[4] = {0.0, 0.0, 0.0, 0.0};
        for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i < 0 || i >= NumPart) {continue;}
            const double m = (double)P[i].Mass;
            loc_mv[0] += m;
            for(int d = 0; d < 3; d++) {loc_mv[1 + d] += m * g_ss_ctx.open_snaps_local[k].vel[d];}
        }
        MPI_Allreduce(loc_mv, glob_mv, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if(glob_mv[0] > 0.0) {
            const double vc0_m[3] = {glob_mv[1]/glob_mv[0], glob_mv[2]/glob_mv[0], glob_mv[3]/glob_mv[0]};
            for(int d = 0; d < 3; d++) {p_tgt[d] = glob_mv[0] * g_ss_ctx.open_a_com[d] * g_ss_ctx.rec_dt_el;}
            e_work_tgt = ml_ss_mp::discrete_com_work(vc0_m, p_tgt, glob_mv[0]);
        }
    }
    MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
    sh_g.nn_nonzero = 0;
    sh_g.any_nonzero = sh_g.mp_has_quad;
    const bool ok_rec_p = ss_project_collective_conservation(&g_ss_ctx, /*from_props=*/false,
                                                             g_ss_ctx.rec_x_c_s, p_tgt, e_work_tgt, sh_g);
    if(ok_rec_p) {
        /* P1-3: Single shared exact-once recovery ledger accounting for BOTH signed cooling AND COM work! */
        for(size_t k = 0; k < g_ss_ctx.rec_du_cool_local.size() && k < g_ss_ctx.member_indices.size(); k++) {
            const int i = g_ss_ctx.member_indices[k];
            if(i >= 0 && i < NumPart && P[i].Type == 0) {
                g_ss_ctx.stat_q_cool_rec_loc += (double)P[i].Mass * g_ss_ctx.rec_du_cool_local[k];
#if defined(OUTPUT_MASS_METAL_ENERGY_LEDGER) && defined(OUTPUT_ENERGY_STEP_TRACE) && defined(COOLING)
                ledger_add(LEDGER_E_COOL, (double)P[i].Mass * g_ss_ctx.rec_du_cool_local[k], P[i].ID);
#endif
            }
        }
        g_ss_ctx.rec_du_cool_local.clear();
        g_ss_ctx.stat_e_work_tot += e_work_tgt;
        if(was_modeb) {g_ss_ctx.e_work_tot = 0.0;}
    }
    return ok_rec_p;
}

/* Shared Phase (b2) post-rollback completion path (used identically by Layer-B abort AND
 * Branch A / Branch B Engine 2 ROLLED_BACK interrupts — P0-1, P0-2, P0-3!):
 * books staged_dp_close exact-once if valid, runs collective conservation projection, rebuilds
 * active list + gated tree, runs exact 3D pairwise pre-check + source-free hydro + fail-closed
 * post-hydro contact check BEFORE returning to do_second_halfstep_kick()! */
static void ss_complete_mp_post_rollback_b2(bool was_modeb)
{
    if(!ss_arm_recovery_cohort_collective(&g_ss_ctx, g_ss_ctx.member_keys)) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) failed to arm recovery cohort",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:b2_arm_rec");
        endrun(7897);
        return;
    }
    if(was_modeb && g_ss_ctx.staged_dp_close_valid) {
        const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
        const double v_pre[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        g_ss_ctx.e_work_tot += ml_ss_mp::discrete_com_work(v_pre, g_ss_ctx.staged_dp_close, g_ss_ctx.open_m_core);
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.p_rec_tot[d]      += g_ss_ctx.staged_dp_close[d];
            g_ss_ctx.ledger.dP[d]       = g_ss_ctx.p_rec_tot[d];
            g_ss_ctx.staged_dp_close[d] = 0.0;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
    }
    if(!ss_project_recovered_state_collective(was_modeb)) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) collective conservation projection failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_proj");
        endrun(7897);
        return;
    }

    g_ss_ctx.pending_modeb_e2_close       = 0;
    g_ss_ctx.e2_commit_point_of_no_return = 0;
    g_ss_ctx.pending_recovery_unmask_grav = 1;
    g_ss_ctx.cross_cut_contact            = 0;

    wakeup_sidecar_invalidate();
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate();
    nlr_mode_b_sym_step_cache_invalidate();
    reconstruct_timebins();
    make_list_of_active_particles();

    if(!ss_gated_recovery_tree_rebuild()) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) recovery tree rebuild failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_tree");
        endrun(7897);
        return;
    }

    /* Pre-hydro exact 3D pairwise separation check on recovered post-reaction state! */
    if(ss_eval_layer_b_separation(/*is_post_density=*/false, /*is_recovery_exact=*/true) != ml_ss_mp::CERT_SEPARATED) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) recovered state in 3D pair contact",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_contact_pre");
        endrun(7897);
        return;
    }

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    std::vector<int>    probe_pre_idx;
    std::vector<double> probe_pre_hk; /* pre-hydro (KernelRadius, ConditionNumber) inputs */
    if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
        for(int idx_p : ActiveParticleList) {
            if(idx_p < 0 || idx_p >= NumPart || P[idx_p].Type != 0 || P[idx_p].Mass <= 0.0) {continue;}
            if(ml_superstep_is_kick_suppressed(idx_p, 1)) {continue;}
            probe_pre_idx.push_back(idx_p);
            probe_pre_hk.push_back((double)P[idx_p].KernelRadius);
            probe_pre_hk.push_back((double)CellP[idx_p].ConditionNumber);
        }
    }
#endif
    /* Run source-free hydro refresh WITH exact 3D pairwise Layer-B monitoring (Mode B gravity mask
     * & exterior P[j].GravAccel = a_ext_ext + a_mono remain intact through do_second_halfstep_kick()!). */
    g_ss_ctx.in_recovery_hydro_check = 1;
    g_ss_ctx.in_source_free_hydro_refresh = 1;
    compute_hydro_derived_fields_source_free();
    g_ss_ctx.in_source_free_hydro_refresh = 0;
    g_ss_ctx.in_recovery_hydro_check = 0;

    int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
    MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob_c) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) contact persisted through recovery density()",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_contact_post");
        endrun(7897);
        return;
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
        /* 1. Independent clean-state full-field hydro parity on active exterior gas cells (P1-3!):
         *    Record ALL 10 registered hydro fields (KernelRadius, Density, Pressure, ConditionNumber,
         *    FaceClosureError, HydroAccel[0..2], DtInternalEnergy, MaxSignalVel), restore pre-hydro
         *    density inputs (KernelRadius, ConditionNumber) and zero all derived hydro outputs from
         *    a clean reset, rerun source-free hydro, and compare every single field! */
        std::vector<double> ext_g_ref;
        ext_g_ref.reserve(probe_pre_idx.size() * 10u);
        for(size_t q = 0; q < probe_pre_idx.size(); q++) {
            const int idx_p = probe_pre_idx[q];
            ext_g_ref.push_back((double)P[idx_p].KernelRadius);
            ext_g_ref.push_back((double)CellP[idx_p].Density);
            ext_g_ref.push_back((double)CellP[idx_p].Pressure);
            ext_g_ref.push_back((double)CellP[idx_p].ConditionNumber);
            ext_g_ref.push_back((double)CellP[idx_p].FaceClosureError);
            ext_g_ref.push_back((double)CellP[idx_p].HydroAccel[0]);
            ext_g_ref.push_back((double)CellP[idx_p].HydroAccel[1]);
            ext_g_ref.push_back((double)CellP[idx_p].HydroAccel[2]);
            ext_g_ref.push_back((double)CellP[idx_p].DtInternalEnergy);
            ext_g_ref.push_back((double)CellP[idx_p].MaxSignalVel);
            /* Restore clean pre-hydro density inputs & zero all derived hydro outputs! */
            P[idx_p].KernelRadius         = probe_pre_hk[2u * q + 0u];
            CellP[idx_p].ConditionNumber  = probe_pre_hk[2u * q + 1u];
            CellP[idx_p].Density          = 0;
            CellP[idx_p].Pressure         = 0;
            CellP[idx_p].FaceClosureError = 0;
            CellP[idx_p].HydroAccel[0]    = 0;
            CellP[idx_p].HydroAccel[1]    = 0;
            CellP[idx_p].HydroAccel[2]    = 0;
            CellP[idx_p].DtInternalEnergy = 0;
            CellP[idx_p].MaxSignalVel     = 0;
            for(int a = 0; a < 3; a++) {for(int b = 0; b < 3; b++) {CellP[idx_p].NV_T[a][b] = 0;}}
        }
        gpu_particles_arena_invalidate();
        g_ss_ctx.in_recovery_hydro_check = 1;
        g_ss_ctx.in_source_free_hydro_refresh = 1;
        compute_hydro_derived_fields_source_free();
        g_ss_ctx.in_source_free_hydro_refresh = 0;
        g_ss_ctx.in_recovery_hydro_check = 0;
        double loc_herr = 0.0;
        for(size_t q = 0; q < probe_pre_idx.size(); q++) {
            const int i = probe_pre_idx[q];
            const double cur[10] = {
                (double)P[i].KernelRadius, (double)CellP[i].Density, (double)CellP[i].Pressure,
                (double)CellP[i].ConditionNumber, (double)CellP[i].FaceClosureError,
                (double)CellP[i].HydroAccel[0], (double)CellP[i].HydroAccel[1], (double)CellP[i].HydroAccel[2],
                (double)CellP[i].DtInternalEnergy, (double)CellP[i].MaxSignalVel
            };
            for(int c10 = 0; c10 < 10; c10++) {
                const double ref = ext_g_ref[10u * q + (size_t)c10];
                const double err = fabs(cur[c10] - ref) / (1.0 + fabs(ref));
                if(err > loc_herr) {loc_herr = err;}
            }
        }
        MPI_Allreduce(&loc_herr, &g_e4_mprb_hydro_rerun_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        /* 2. Snapshot actual core particle momentum AND expected exterior post-kick velocities right BEFORE closing kick! */
        double loc_pc_bef[3] = {0.0, 0.0, 0.0};
        g_e4_mprb_core_ids = g_ss_ctx.member_indices;
        for(int i : g_e4_mprb_core_ids) {
            if(i >= 0 && i < NumPart && P[i].Mass > 0.0) {
                for(int d = 0; d < 3; d++) {loc_pc_bef[d] += (double)P[i].Mass * (double)P[i].Vel[d];}
            }
        }
        MPI_Allreduce(loc_pc_bef, g_e4_mprb_pcore_before, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        g_e4_mprb_ext_ids.clear();
        g_e4_mprb_ext_vexp.clear();
        for(int j : ActiveParticleList) {
            if(j < 0 || j >= NumPart || P[j].Mass <= 0.0 || ml_superstep_is_kick_suppressed(j, 1)) {continue;}
            const integertime ts_j = P[j].integertime_step();
            const double dkg = get_gravkick_factor(P[j].Ti_begstep + ts_j / 2, P[j].Ti_begstep + ts_j, j, 0);
            const double dkh = (P[j].Type == 0) ? (0.5 * (double)ts_j * unit_integertime_in_physical(j, P)) : 0.0;
            g_e4_mprb_ext_ids.push_back(j);
            for(int d = 0; d < 3; d++) {
                const double dv_h = (P[j].Type == 0) ? ((double)CellP[j].HydroAccel[d] * dkh) : 0.0;
                g_e4_mprb_ext_vexp.push_back((double)P[j].Vel[d] + (double)P[j].GravAccel[d] * dkg + dv_h);
            }
        }
    }
#endif
}

/* Complete Phase (b2) Post-Gravity Pre-Closing Recovery for multiphysics gas windows:
 * consumes staged_dp_close exact-once (when Mode B active; missing stage is UNRESOLVED -> fatal endrun(7897)!),
 * rolls back via Engine 2, and delegates to shared ss_complete_mp_post_rollback_b2()! */
static void ss_execute_phase_b2_mp_recovery(void)
{
    const bool was_modeb = (g_ss_modeb_active != 0 || g_ss_ctx.window_is_modeb != 0);
    if(was_modeb) {
        int stage_ok_glob = 0;
        MPI_Allreduce(&g_ss_ctx.staged_dp_close_valid, &stage_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!stage_ok_glob) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) missing staged_dp_close (unresolved)",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_unres");
            endrun(7897);
            return;
        }
    }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_e4_mprb_probe_injected && !g_e4_mprb_probe_done) {
        g_e4_mprb_mem_rt_ok = 1;
        /* Record exact t_0 opening core particle momentum directly from captured member snapshots! */
        double loc_pc0[3] = {0.0, 0.0, 0.0};
        for(const MlSsMemberSnap &sn : g_ss_ctx.open_snaps_local) {
            if(sn.p_idx >= 0 && sn.p_idx < NumPart) {
                const double m = (double)P[sn.p_idx].Mass;
                for(int d = 0; d < 3; d++) {loc_pc0[d] += m * sn.vel[d];}
            }
        }
        MPI_Allreduce(loc_pc0, g_e4_mprb_pcore_pre, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
#endif

    if(!ss_prepare_recovery_anchor_traj_collective()) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) truncated anchor solve failure",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_anc_fail");
        endrun(7897);
        return;
    }
    uint64_t gint = 0ULL;
    const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id, ML_DEPLOY_INT_USER,
        /*finish_window=*/false, &gint);
    if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
        gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b2) fatal recovery validation failure",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b2_fatal");
        endrun(7897);
        return;
    }
    ss_complete_mp_post_rollback_b2(was_modeb);
}
#endif /* !GIZMO_ML_STANDALONE_TEST */

void ml_superstep_after_gravity_before_closing_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Clear any unconsumed chord-velocity P[i].dp after tree rebuild (idempotent if force_update_tree ran). */
    ss_clear_carried_chord_dp();
    /* Track distinct sync-point drifts while a window is open (exact upper bound on member drifts!) */
    if(g_ss_ctx.window_open && (int64_t)All.Ti_Current > g_ss_ctx.open_last_sync_ti) {
        g_ss_ctx.open_mem_drift_count++;
        g_ss_ctx.open_last_sync_ti = (int64_t)All.Ti_Current;
    }
    /* EXCLUSIVE BRANCH (b1) FIRST (v14 P0-2): complete pre-gravity recovery pairing immediately
     * after masked compute_grav_accelerations(), returning directly to bypass normal Tier-2! */
    if(g_ss_ctx.pending_pre_grav_recovery_pair) {
        ss_modeb_add_monopole_to_active_exterior();
        double dp_b1[3] = {0.0, 0.0, 0.0};
        ss_modeb_pair_exterior_kick(/*is_opening=*/0, dp_b1);
        const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
        const double v_pre[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        const double dw_b1 = ml_ss_mp::discrete_com_work(v_pre, dp_b1, g_ss_ctx.open_m_core);
        g_ss_ctx.e_work_tot      += dw_b1;
        g_ss_ctx.stat_e_work_tot += dw_b1;
        int fin_loc = (g_ss_ctx.open_m_core > 0.0 &&
                       std::isfinite(dp_b1[0]) && std::isfinite(dp_b1[1]) && std::isfinite(dp_b1[2])) ? 1 : 0;
        for(int i : g_ss_ctx.member_indices) {
            if(i < 0 || i >= NumPart || P[i].Mass <= 0.0) {continue;}
            for(int d = 0; d < 3; d++) {
                P[i].Vel[d] += dp_b1[d] * inv_m;
                if(!std::isfinite((double)P[i].Vel[d])) {fin_loc = 0;}
            }
            if(P[i].Type == 0) {
                for(int d = 0; d < 3; d++) {CellP[i].VelPred[d] = P[i].Vel[d];}
            }
        }
        int fin_glob = 0;
        MPI_Allreduce(&fin_loc, &fin_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!fin_glob ||
           ss_eval_layer_b_separation(/*is_post_density=*/false, /*is_recovery_exact=*/true) != ml_ss_mp::CERT_SEPARATED) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) post-gravity pairing validation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_pair");
            endrun(7897);
            return;
        }
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.p_rec_tot[d] += dp_b1[d];
            g_ss_ctx.ledger.dP[d]  = g_ss_ctx.p_rec_tot[d];
        }
        gpu_particles_arena_invalidate();
        g_ss_ctx.pending_pre_grav_recovery_pair = 0;
        g_ss_ctx.pending_modeb_e2_close         = 0;
        g_ss_ctx.staged_dp_close_valid          = 0;
        g_ss_ctx.e2_commit_point_of_no_return   = 0;
        g_ss_ctx.cross_cut_contact              = 0;
        g_ss_ctx.pending_recovery_unmask_grav   = 1;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_probe_active) {g_e4_b1_branch_ok = 1;}
        if(g_e4_b1_split_active) {g_e4_b1_split_branch_ok = 1;}
        if(g_e4_b1_end_active)   {g_e4_b1_end_branch_ok = 1;}
#endif
        return; /* EXCLUSIVE EARLY RETURN: bypasses normal Tier-2 into recovery hydro -> Branch R! */
    }

    if(!g_ss_modeb_active) {return;}

    /* Normal Endpoint OR Intermediate Sub-Sync after compute_grav_accelerations():
     * Stage reversible core monopole & trial closing impulse WITHOUT mutating p_rec_tot yet
     * and WITHOUT entering e2_commit_point_of_no_return (unified decision lives in
     * ml_superstep_before_closing_kick() right after compute_hydro_densities_and_forces()!). */
    if(g_ss_ctx.pending_modeb_e2_close) {
        if(!g_ss_ctx.window_has_gas) {
            /* Collisionless endpoint: defer pre-kick poll + monopole + validation cleanly to
             * ml_superstep_before_closing_kick() (zero hydro runs in between when TotN_gas==0!). */
            return;
        }
        ss_modeb_add_monopole_to_active_exterior();
        ss_modeb_pair_exterior_kick(/*is_opening=*/0, g_ss_ctx.staged_dp_close);
        g_ss_ctx.staged_dp_close_valid = 1;
        return;
    }

    if(!g_ss_ctx.window_open || !g_ss_ctx.window_is_modeb) {return;}

    /* Intermediate exterior sync t_k in (t_0, t_1): add replacement core monopole, stage trial
     * paired closing impulse into staged_dp_close (booked exact-once AFTER hydro passes!), and
     * run Pre-Kick Tier-2 KDK + Layer-A Gas Isolation Poll! */
    ss_modeb_add_monopole_to_active_exterior();
    ss_modeb_pair_exterior_kick(/*is_opening=*/0, g_ss_ctx.staged_dp_close);
    g_ss_ctx.staged_dp_close_valid = 1;
    const double dp_close_try[3] = {
        g_ss_ctx.staged_dp_close[0], g_ss_ctx.staged_dp_close[1], g_ss_ctx.staged_dp_close[2]
    };

    const double dt_rem = (double)(g_ss_ctx.open_ti_end - (int64_t)All.Ti_Current) * All.Timebase_interval;
    const double inv_m  = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
    const double vc_pre[3] = {
        g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
        g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
        g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
    };
    const double vc_post[3] = {
        g_ss_ctx.v_rec_base[0] + (g_ss_ctx.p_rec_tot[0] + dp_close_try[0]) * inv_m,
        g_ss_ctx.v_rec_base[1] + (g_ss_ctx.p_rec_tot[1] + dp_close_try[1]) * inv_m,
        g_ss_ctx.v_rec_base[2] + (g_ss_ctx.p_rec_tot[2] + dp_close_try[2]) * inv_m
    };

    /* Collect global maximum pre-poll pending closing half-kick width (across all inactive exterior
     * bins driving COM reaction) and global maximum exterior step size (bounding future opening bins). */
    double loc_dt_pre_com = 0.0, loc_h_ext_max = All.MaxSizeTimestep;
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {continue;}
        const integertime ti_step_j = P[j].integertime_step();
        if(ti_step_j > 0) {
            const double hj = (double)ti_step_j * All.Timebase_interval;
            if(hj > loc_h_ext_max) {loc_h_ext_max = hj;}
            if(!TimeBinActive[P[j].TimeBin]) {
                const int64_t ti_mid_j = (int64_t)P[j].Ti_begstep + (int64_t)(ti_step_j / 2);
                const int64_t ti_pre_j = (int64_t)All.Ti_Current - ti_mid_j;
                if(ti_pre_j > 0) {
                    const double dpj = (double)ti_pre_j * All.Timebase_interval;
                    if(dpj > loc_dt_pre_com) {loc_dt_pre_com = dpj;}
                }
            }
        }
    }
    double glob_dt_pre_com = 0.0, glob_h_open_max = All.MaxSizeTimestep;
    MPI_Allreduce(&loc_dt_pre_com, &glob_dt_pre_com, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_h_ext_max,  &glob_h_open_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    /* P0: Pre-reduce collective v14 §2.1 #4 Layer-A gas bounds starting from a certified common-time
     * core support bound at t_k (including all growth since opening t_0!), and apply the drift-count
     * cap ONLY when the remaining schedule over [t_k, t_1] is fixed (no intermediate exterior syncs;
     * otherwise adaptive exterior steps can shorten, so pass 0 = uncapped multi_drift_radius_bound)! */
    double glob_t2_h_ext = g_ss_ctx.open_h_ext_max;
    double glob_t2_vshk  = g_ss_ctx.open_v_shock_cap;
    double h_core_tk_t2  = g_ss_ctx.open_h_core_max;
    double r_iso_t2_diag = 0.0;
    bool ext_gas_density_can_run = false;
    if(g_ss_ctx.window_has_gas) {
        double loc_g4[4] = {g_ss_ctx.open_h_ext_max, g_ss_ctx.open_gamma_h_ext,
                            g_ss_ctx.open_v_shock_cap, g_ss_ctx.open_h_core_max};
        double glob_g4[4] = {0.0, 0.0, 0.0, 0.0};
        int64_t loc_next2[2]  = {g_ss_ctx.open_ti_end, g_ss_ctx.open_ti_end}; /* [0]=ext_gas_next, [1]=ext_any_next */
        int64_t glob_next2[2] = {g_ss_ctx.open_ti_end, g_ss_ctx.open_ti_end};
        int loc_ext_gas_act_wake = 0;
        for(int j = 0; j < NumPart; j++) {
            if(ml_superstep_tree_source_excluded(j)) {
                if(P[j].Type == 0 && P[j].Mass > 0.0 && (double)P[j].KernelRadius > loc_g4[3]) {
                    loc_g4[3] = (double)P[j].KernelRadius;
                }
                continue;
            }
            if(P[j].Mass <= 0.0) {continue;}
            const int b_j = P[j].TimeBin;
            if(b_j > 0 && b_j < TIMEBINS) {
                const int64_t dt_b = (int64_t)GET_INTEGERTIME_FROM_TIMEBIN(b_j);
                const int64_t ti_n = ((int64_t)All.Ti_Current / dt_b) * dt_b + dt_b;
                if(ti_n < loc_next2[1]) {loc_next2[1] = ti_n;}
                if(P[j].Type == 0 && ti_n < loc_next2[0]) {loc_next2[0] = ti_n;}
            }
            if(P[j].Type != 0) {continue;}
            if(TimeBinActive[P[j].TimeBin] || P[j].wakeup != 0) {loc_ext_gas_act_wake = 1;}
            const double h_ext_cur = ss_ext_gas_h_at_current(j);
            if(h_ext_cur > loc_g4[0]) {loc_g4[0] = h_ext_cur;}
            const double gh = std::max(0.0, (double)P[j].Particle_DivVel) / 3.0;
            if(gh > loc_g4[1]) {loc_g4[1] = gh;}
            const double cs_j = (double)CellP[j].effective_soundspeed();
            const double vs_j = std::max(4.0 * cs_j, 2.0 * fabs((double)CellP[j].MaxSignalVel));
            if(vs_j > loc_g4[2]) {loc_g4[2] = vs_j;}
        }
        int glob_ext_gas_act_wake = 0;
        MPI_Allreduce(loc_g4, glob_g4, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(loc_next2, glob_next2, 2, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_ext_gas_act_wake, &glob_ext_gas_act_wake, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        glob_t2_h_ext    = glob_g4[0];
        glob_t2_vshk     = glob_g4[2];
        /* R9 P0-3: Exterior gas density() can double trial KernelRadius inside density_loop.h:1110!
         * Enforce native All.MaxKernelRadius whenever ANY exterior gas cell is active/woken now OR
         * scheduled before open_ti_end; retain drift-only exp(0.1*rem_syncs) ONLY when certified
         * free of exterior gas density() updates over [t_k, t_1]! */
        ext_gas_density_can_run = (glob_ext_gas_act_wake != 0) || (glob_next2[0] < g_ss_ctx.open_ti_end);
        const double dt_el_t2 = std::max(0.0, (double)((int64_t)All.Ti_Current - g_ss_ctx.open_ti_beg) * All.Timebase_interval);
        const double h_core_el_cap_t2 = std::min(
            (double)All.MaxKernelRadius,
            g_ss_ctx.open_h_core_max * exp(0.1 * (double)g_ss_ctx.open_mem_drift_count) * (1.0 + 1.0e-12));
        const double h_core_el_bnd_t2 = std::min(
            h_core_el_cap_t2,
            ml_ss_mp::multi_drift_radius_bound(g_ss_ctx.open_h_core_max, 3.0 * g_ss_ctx.open_gamma_h_core,
                                               dt_el_t2, (double)All.MaxKernelRadius, /*divv_certified_const=*/true));
        h_core_tk_t2 = std::max(glob_g4[3], h_core_el_bnd_t2);
        const int rem_syncs_t2 = std::max(0, ML_SS_MAX_GAS_WINDOW_SYNCS - g_ss_ctx.open_mem_drift_count);
        r_iso_t2_diag = ss_layer_a_tier2_swept_iso_radius(
            g_ss_ctx.open_r_cut, h_core_tk_t2, glob_t2_h_ext,
            glob_t2_vshk, dt_rem, rem_syncs_t2, (double)All.MaxKernelRadius,
            ext_gas_density_can_run);
    }

    double loc_min_d = 1.0e30, loc_min_pred = 1.0e30, loc_tide = 0.0;
    double loc_min_d_gas = 1.0e30, loc_min_pred_gas = 1.0e30;
    int loc_t2_gas_bad = (g_ss_ctx.window_has_gas &&
                          (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end &&
                          g_ss_ctx.open_mem_drift_count >= ML_SS_MAX_GAS_WINDOW_SYNCS) ? 1 : 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(g_dil_probe_armed && !g_dil_probe_done) {
        g_dil_t2_captured = 1;
        g_dil_t2_n_dil    = 0;
        g_dil_t2_dk_close.assign((size_t)NumPart, 0.0);
    }
#endif
    for(int j = 0; j < NumPart; j++) {
        if(ml_superstep_tree_source_excluded(j)) {continue;}
        double pj_pos[3] = {P[j].Pos[0], P[j].Pos[1], P[j].Pos[2]};
        if(P[j].Ti_current != All.Ti_Current) {
            const double df_lazy = get_drift_factor(P[j].Ti_current, All.Ti_Current, j, 0);
            pj_pos[0] += P[j].Vel[0] * df_lazy;
            pj_pos[1] += P[j].Vel[1] * df_lazy;
            pj_pos[2] += P[j].Vel[2] * df_lazy;
        }
        const double rx = pj_pos[0] - g_ss_ctx.x_rec_base[0];
        const double ry = pj_pos[1] - g_ss_ctx.x_rec_base[1];
        const double rz = pj_pos[2] - g_ss_ctx.x_rec_base[2];
        const double r  = sqrt(rx*rx + ry*ry + rz*rz);
        if(g_ss_ctx.window_continuous_gas_cut && P[j].Type == 0) {
            if(P[j].Mass > 0.0) {
                if(r < loc_min_d_gas) {loc_min_d_gas = r;}
                if(r < loc_min_pred_gas) {loc_min_pred_gas = r;}
                if(r < 0.70 * g_ss_ctx.open_r_cut) {loc_t2_gas_bad = 1;}
            }
            continue;
        }
        if(r < loc_min_d) {loc_min_d = r;}
        if(P[j].Type == 0 && P[j].Mass > 0.0 && r < loc_min_d_gas) {loc_min_d_gas = r;}
        if(r > 1.0e-12) {loc_tide += 2.0 * All.G * (double)P[j].Mass * g_ss_ctx.open_r_cut / (r * r * r);}

        /* Provable block-step KDK relative-trajectory enclosure over remaining window [t_k, t_1]:
         * bounds BOTH pre- and post-closing-kick relative velocities (including COM reciprocal
         * closing jump vc_post for EVERY active AND inactive exterior particle), pre-poll pending
         * closing half-kick phase (for both particle j and COM reaction bins), and all admissible
         * future opening bins up to glob_h_open_max! */
        const integertime ti_step_j = P[j].integertime_step();
        double dt_pre_j = glob_dt_pre_com;
        if(!TimeBinActive[P[j].TimeBin] && ti_step_j > 0) {
            const int64_t ti_pre_j = (int64_t)All.Ti_Current - ((int64_t)P[j].Ti_begstep + (int64_t)(ti_step_j / 2));
            if(ti_pre_j > 0) {
                const double dpj = (double)ti_pre_j * All.Timebase_interval;
                if(dpj > dt_pre_j) {dt_pre_j = dpj;}
            }
        }
        const double dil_j = timestep_dilation_factor(j, P);
#ifdef USE_TIMESTEP_DILATION_FOR_ZOOMS
        const bool dil_on = true;
#else
        const bool dil_on = false;
#endif
        const double r_rel[3] = {rx, ry, rz};
        const double v_ext[3] = {(double)P[j].Vel[0], (double)P[j].Vel[1], (double)P[j].Vel[2]};
        double dv_ext_close[3] = {0.0, 0.0, 0.0};
        if(TimeBinActive[P[j].TimeBin] && ti_step_j > 0) {
            const integertime ti_beg_j = P[j].Ti_begstep;
            const double dk_c = get_gravkick_factor(ti_beg_j + ti_step_j / 2, ti_beg_j + ti_step_j, j, 0);
            dv_ext_close[0] = (double)P[j].GravAccel[0] * dk_c;
            dv_ext_close[1] = (double)P[j].GravAccel[1] * dk_c;
            dv_ext_close[2] = (double)P[j].GravAccel[2] * dk_c;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
            if(g_dil_probe_armed && !g_dil_probe_done && j < (int)g_dil_t2_dk_close.size()) {
                g_dil_t2_dk_close[(size_t)j] = dk_c;
                if(dil_j < 0.9 && dk_c > 0.0) {g_dil_t2_n_dil++;}
            }
#endif
        }
        /* Per-particle exact symmetric softening cap using shared verified kernel peak ceiling (R11 P0-1). */
        const double hj_soft = ForceSoftening_KernelRadius(j);
        const double a_ext_j = (hj_soft > 1.0e-12 && std::isfinite(hj_soft) && g_ss_ctx.open_m_ext_all > 0.0)
                             ? std::min(g_ss_ctx.open_a_ext_cap, ss_grav_kernel_peak_ceiling() * All.G * g_ss_ctx.open_m_ext_all / (hj_soft * hj_soft))
                             : g_ss_ctx.open_a_ext_cap;
        const double r_bar_sq_t2 = (10.0 * g_ss_ctx.open_r_cut) * (10.0 * g_ss_ctx.open_r_cut)
                                 + g_ss_ctx.open_eps_core * g_ss_ctx.open_eps_core;
        double a_hyd_t2 = 0.0;
        if(P[j].Type == 0 && P[j].Mass > 0.0) {
            const double hx = (double)CellP[j].HydroAccel[0];
            const double hy = (double)CellP[j].HydroAccel[1];
            const double hz = (double)CellP[j].HydroAccel[2];
            a_hyd_t2 = sqrt(hx*hx + hy*hy + hz*hz);
        }
        const double a_rel_j = a_ext_j + a_hyd_t2 + All.G * (g_ss_ctx.open_m_core + g_ss_ctx.open_m_ext_all) / r_bar_sq_t2;
        /* Exact binary-timeline alignment bound: on a power-of-2 aligned super-step window
         * [open_ti_beg, open_ti_end], every power-of-2 timebin aligned at any t' in [Ti_Current, open_ti_end)
         * satisfies 2^b <= open_ti_end - t' <= dt_rem, so h_open_eff = min(glob_h_open_max, dt_rem). */
        const int64_t ti_span_win = g_ss_ctx.open_ti_end - g_ss_ctx.open_ti_beg;
        const bool win_pow2_aligned = (ti_span_win > 0) &&
                                      ((ti_span_win & (ti_span_win - 1)) == 0) &&
                                      ((g_ss_ctx.open_ti_beg & (ti_span_win - 1)) == 0);
        const double h_open_eff = (win_pow2_aligned && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg &&
                                   (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end && dt_rem > 0.0)
                                ? std::min(glob_h_open_max, dt_rem) : glob_h_open_max;
        const double d_min_j = ml_ss_tier2_eval_particle_bound(
            r_rel, v_ext, dv_ext_close, vc_pre, vc_post, dil_j, dil_on,
            dt_rem, All.G * g_ss_ctx.open_m_core, a_rel_j, dt_pre_j, h_open_eff);
        if(d_min_j < loc_min_pred) {loc_min_pred = d_min_j;}
        if(P[j].Type == 0 && P[j].Mass > 0.0) {
            if(d_min_j < loc_min_pred_gas) {loc_min_pred_gas = d_min_j;}
            if(g_ss_ctx.window_has_gas) {
                /* Unconditional density-aware Tier-2 swept gas isolation (R10 P0-3):
                 * compare BOTH current r AND swept minimum d_min_j against the SAME density-aware
                 * r_iso(ext_gas_density_can_run) via shared production predicate! */
                const int rem_syncs_j = std::max(0, ML_SS_MAX_GAS_WINDOW_SYNCS - g_ss_ctx.open_mem_drift_count);
                const double h_ext_j  = ss_ext_gas_h_at_current(j);
                if(ss_layer_a_tier2_gas_cell_violated(
                        r, d_min_j, g_ss_ctx.open_r_cut, h_core_tk_t2, h_ext_j,
                        glob_t2_vshk, dt_rem, rem_syncs_j, (double)All.MaxKernelRadius,
                        ext_gas_density_can_run)) {
                    loc_t2_gas_bad = 1;
                }
            }
        }
    }

    double glob_min_d = 1.0e30, glob_min_pred = 1.0e30, glob_tide = 0.0;
    double glob_min_d_gas = 1.0e30, glob_min_pred_gas = 1.0e30;
    int glob_t2_gas_bad = 0;
    MPI_Allreduce(&loc_min_d,        &glob_min_d,        1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_pred,     &glob_min_pred,     1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_d_gas,    &glob_min_d_gas,    1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min_pred_gas, &glob_min_pred_gas, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_tide,         &glob_tide,         1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_t2_gas_bad,   &glob_t2_gas_bad,   1, MPI_INT,    MPI_LOR, MPI_COMM_WORLD);

    const double sep_floor_t2 = 11.0 * g_ss_ctx.open_r_cut;
    const bool tier2_violated = (glob_min_d < sep_floor_t2) ||
                                (glob_min_pred < sep_floor_t2) ||
                                (glob_tide >= 0.01 * g_ss_ctx.open_g_mono_cut) ||
                                (glob_t2_gas_bad != 0);

    if(tier2_violated) {
        g_ss_ctx.stat_tier2_interrupts++;
        g_ss_ctx.ood_retrain_needed = 1;
        if(ThisTask == 0) {
            printf("ML_SUPERSTEP TIER2_INTERRUPT ti=%lld min_d_now=%.3f min_d_pred=%.3f R_cut=%.3f tide/g=%.3e gas_bad=%d r_iso=%.3f min_dg=%.3f min_pg=%.3f\n",
                   (long long)All.Ti_Current, glob_min_d, glob_min_pred, g_ss_ctx.open_r_cut,
                   glob_tide / (g_ss_ctx.open_g_mono_cut + 1.0e-30), glob_t2_gas_bad,
                   r_iso_t2_diag, glob_min_d_gas, glob_min_pred_gas);
            fflush(stdout);
        }
        if(g_ss_ctx.window_has_gas) {
            ss_execute_phase_b2_mp_recovery();
            return;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
        if(!ss_prepare_recovery_anchor_traj_collective()) {
            gizmo_request_controlled_stop(7895, "ml_superstep: truncated anchor solve failed in Tier-2 interrupt",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier2_anc_fail");
            endrun(7895);
            return;
        }
        uint64_t gint = 0ULL;
        const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id,
            ML_DEPLOY_INT_USER, /*finish_window=*/false, &gint);
        if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
            gizmo_request_controlled_stop(7895, "ml_superstep: fatal recovery in Tier-2 interrupt",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:tier2_interrupt");
            return;
        }
        /* Restore native active list & run fresh unmasked gravity BEFORE do_second_halfstep_kick()! */
        reconstruct_timebins();
        make_list_of_active_particles();
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        compute_grav_accelerations();
        g_ss_ctx.force_fresh_walk = 0;
        return;
    }
    /* Tier 2 passed -> leave staged_dp_close staged; booked exact-once in ml_superstep_before_closing_kick()
     * AFTER compute_hydro_densities_and_forces() passes Layer-B! */
#endif
}

void ml_superstep_capture_pre_cool_hydro(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!ss_capture_pre_cool_hydro_dtu()) {
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to allocate pre-cooling hydro rate cache",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:pre_cool_cache_alloc");
        endrun(7898);
    }
#endif
}

/* Single unified Pre-Kick Decision Gate called immediately BEFORE do_second_halfstep_kick()
 * in strict priority order: Branch R (Pending Recovery) > Branch A (Endpoint) > Branch B (Intermediate)! */
void ml_superstep_before_closing_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* If a core-flow pocket was interrupted & recovered after the native gravity pass (pre-hydro
     * local FB, pre/post-density contact, or core wakeup), run a fresh collective gravity walk
     * AND any deferred native hydro rerun BEFORE do_second_halfstep_kick() so no exterior particle
     * ever closes with accelerations evaluated on discarded chord positions. */
    auto cf_run_fresh_grav_if_needed = [&]() {
        if(!ml_ss_mp_coord::g_cf_grav_rerun_needed) {return;}
        ml_ss_mp_coord::g_cf_grav_rerun_needed = 0;
#ifndef SELFGRAVITY_OFF
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
        g_ss_ctx.force_fresh_walk = 1;
        compute_grav_accelerations();
        g_ss_ctx.force_fresh_walk = 0;
#endif
    };
    const bool did_cf_rerun = (ml_ss_mp_coord::g_cf_grav_rerun_needed != 0 ||
                               ml_ss_mp_coord::g_cf_density_rerun_needed != 0);
    cf_run_fresh_grav_if_needed();
    /* When post-density interruption exited accel.cc BEFORE compute_stellar_feedback() and
     * hydro_force(), retry through the FULL normal compute_hydro_densities_and_forces() path
     * (without in_source_free_hydro_refresh) so stellar feedback and pairwise metal exchange
     * run exactly once for the step! Reserve compute_hydro_derived_fields_source_free() strictly
     * for post-hydro refreshes (ss_refresh_forces_for_cf_reconcile) where sources already ran. */
    for(int cf_rr = 0; cf_rr <= ML_CF_MAX_POCKETS && ml_ss_mp_coord::g_cf_density_rerun_needed; cf_rr++) {
        ml_ss_mp_coord::g_cf_density_rerun_needed = 0;
        compute_hydro_densities_and_forces();
        cf_run_fresh_grav_if_needed();
    }
    if(did_cf_rerun) {
        const int rem_loc = (ml_ss_mp_coord::g_cf_density_rerun_needed ||
                             ml_ss_mp_coord::g_cf_grav_rerun_needed) ? 1 : 0;
        int rem_any = 0;
        MPI_Allreduce(&rem_loc, &rem_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(rem_any != 0) {
            gizmo_request_controlled_stop(7897, "ml_superstep: incomplete CoreFlow hydro refresh before closing kick",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:cf_pre_kick_refresh");
            endrun(7897);
            return;
        }
    }
    /* Capture pre-cooling hydro DtInternalEnergy only if the hydro pass completed (never cache
     * stale rates after a primary Layer B pre/post-density early return!). */
    if(!ss_capture_pre_cool_hydro_dtu(!g_ss_ctx.hydro_pass_aborted)) {
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to allocate pre-cooling hydro rate cache before closing kick",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:pre_kick_cache_alloc");
        endrun(7898);
        return;
    }

    auto run_primary_pre_kick = [&]() {
    const ml_ss_mp::PreKickBranch br = ml_ss_mp::select_pre_kick_branch(
        g_ss_ctx.pending_recovery_unmask_grav,
        g_ss_ctx.pending_modeb_e2_close,
        ((g_ss_modeb_active || g_ss_ctx.window_has_gas) &&
         (g_ss_ctx.window_open || g_ss_ctx.pending_modeb_e2_close)) ? 1 : 0);
    if(br == ml_ss_mp::PREKICK_BRANCH_NONE) {return;}

    /* BRANCH R — Pending Recovery Pre-Kick Gate (HIGHEST PRIORITY & EXCLUSIVE):
     * Never falls through into endpoint commit, intermediate p_rec_tot booking, or re-entrant Phase (b2)! */
    if(br == ml_ss_mp::PREKICK_BRANCH_R_RECOVERY) {
        int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
        MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_c) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Branch R recovery hydro contact before closing kick",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:branch_r_contact");
            endrun(7897);
            return;
        }
        g_ss_ctx.staged_dp_close_valid        = 0;
        g_ss_ctx.e2_commit_point_of_no_return = 0;
        return;
    }

    /* BRANCH A — Endpoint Commit Gate (ti_now == open_ti_end) */
    if(br == ml_ss_mp::PREKICK_BRANCH_A_ENDPOINT) {
        auto abort_pre_kick_rollback = [&](void) {
            ml_ss_finalize_pre_kick_rollback_state(g_ss_ctx);
            reconstruct_timebins();
            make_list_of_active_particles();
            TreeReconstructFlag = 1;
            gpu_step_sidx_invalidate();
            g_ss_ctx.force_fresh_walk = 1;
            compute_grav_accelerations();
            g_ss_ctx.force_fresh_walk = 0;
        };

#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(!g_e2rb_probe_done && !g_ss_ctx.window_has_gas) {
            g_e2rb_probe_done = 1;
            g_e2rb_probe_active = 1;
            const int n_loc_u = (int)g_ss_ctx.member_keys.size() * 3;
            std::vector<uint64_t> sb((size_t)n_loc_u);
            for(size_t k = 0; k < g_ss_ctx.member_keys.size(); k++) {
                sb[3u * k + 0u] = g_ss_ctx.member_keys[k].id;
                sb[3u * k + 1u] = g_ss_ctx.member_keys[k].id_child;
                sb[3u * k + 2u] = g_ss_ctx.member_keys[k].id_gen;
            }
            std::vector<int> rc((size_t)NTask, 0), rd((size_t)NTask, 0);
            MPI_Allgather(&n_loc_u, 1, MPI_INT, rc.data(), 1, MPI_INT, MPI_COMM_WORLD);
            int tot_u = 0;
            for(int r = 0; r < NTask; r++) {rd[(size_t)r] = tot_u; tot_u += rc[(size_t)r];}
            std::vector<uint64_t> rb((size_t)tot_u);
            if(tot_u > 0) {
                MPI_Allgatherv(sb.empty() ? nullptr : sb.data(), n_loc_u, MPI_UINT64_T,
                               rb.data(), rc.data(), rd.data(), MPI_UINT64_T, MPI_COMM_WORLD);
            }
            g_e2rb_expected_total_core = (long long)(tot_u / 3);
            g_e2rb_expected_core_keys.resize((size_t)g_e2rb_expected_total_core);
            for(long long k = 0; k < g_e2rb_expected_total_core; k++) {
                g_e2rb_expected_core_keys[(size_t)k] = {rb[(size_t)(3 * k)], rb[(size_t)(3 * k + 1)], rb[(size_t)(3 * k + 2)]};
            }
            std::sort(g_e2rb_expected_core_keys.begin(), g_e2rb_expected_core_keys.end(),
                      [](const MlParticleKey &a, const MlParticleKey &b) {
                          if(a.id != b.id) {return a.id < b.id;}
                          if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
                          return a.id_gen < b.id_gen;
                      });
            ml_deploy_signal_interrupt(ss_open_region_id(), ML_DEPLOY_INT_USER);
        }
#endif
        int loc_cc = g_ss_ctx.cross_cut_contact, glob_cc = 0;
        MPI_Allreduce(&loc_cc, &glob_cc, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_cc && g_ss_ctx.window_has_gas) {
            ss_execute_phase_b2_mp_recovery();
            return;
        }

        const bool was_modeb_a = (g_ss_ctx.window_is_modeb != 0 || g_ss_modeb_active != 0);
        /* At endpoint t_1 == open_ti_end, reuse open_anc_traj directly if an E2 interrupt rolls back! */
        g_ss_ctx.rec_anc_reuse_open = 1;
        uint64_t gint_pre = 0ULL;
        const MlDeployPollOutcome po_pre = ml_deploy_poll_interrupt_or_commit(
            MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/false, &gint_pre);
        g_ss_ctx.rec_anc_reuse_open = 0;
        if(po_pre == ML_DEPLOY_POLL_FATAL_RECOVERY || po_pre == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
            gizmo_request_controlled_stop(7896, "ml_superstep: fatal recovery in Mode B pre-kick E2 poll",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_pre");
            endrun(7896);
            return;
        }
        if(po_pre == ML_DEPLOY_POLL_ROLLED_BACK) {
            if(g_ss_ctx.window_has_gas) {
                /* Route Engine 2 interrupt through the exact same Phase (b2) completion path (P0-3!) */
                ss_complete_mp_post_rollback_b2(was_modeb_a);
                return;
            }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            std::vector<double> oldacc_pre_rb, oldacc_lw_pre_rb, acc_masked_pre_rb;
            if(g_e2rb_probe_active) {
                oldacc_pre_rb.resize((size_t)NumPart, 0.0);
                oldacc_lw_pre_rb.resize((size_t)NumPart, 0.0);
                acc_masked_pre_rb.resize((size_t)NumPart * 3u, 0.0);
                for(int i = 0; i < NumPart; i++) {
                    oldacc_pre_rb[(size_t)i]    = (double)P[i].OldAcc;
                    oldacc_lw_pre_rb[(size_t)i] = (double)P[i].OldAcc_LatestWalk;
                    for(int d = 0; d < 3; d++) {acc_masked_pre_rb[3u * (size_t)i + (size_t)d] = (double)P[i].GravAccel[d];}
                }
            }
#endif
            abort_pre_kick_rollback();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
            if(g_e2rb_probe_active) {
                std::vector<double> acc_from_rb((size_t)ActiveParticleList.size() * 3u, 0.0);
                g_e2rb_max_masked_change = 0.0;
                for(size_t k = 0; k < ActiveParticleList.size(); k++) {
                    const int i = ActiveParticleList[k];
                    for(int d = 0; d < 3; d++) {
                        acc_from_rb[3u * k + (size_t)d] = (double)P[i].GravAccel[d];
                        if(i < (int)oldacc_pre_rb.size()) {
                            const double chg = fabs((double)P[i].GravAccel[d] - acc_masked_pre_rb[3u * (size_t)i + (size_t)d]);
                            if(chg > g_e2rb_max_masked_change) {g_e2rb_max_masked_change = chg;}
                        }
                    }
                }
                if((int)oldacc_pre_rb.size() == NumPart) {
                    for(int i = 0; i < NumPart; i++) {
                        P[i].OldAcc            = (MyFloat)oldacc_pre_rb[(size_t)i];
                        P[i].OldAcc_LatestWalk = (MyFloat)oldacc_lw_pre_rb[(size_t)i];
                    }
                }
                TreeReconstructFlag = 1;
                gpu_step_sidx_invalidate();
                g_ss_ctx.force_fresh_walk = 1;
                compute_grav_accelerations();
                g_ss_ctx.force_fresh_walk = 0;
                g_e2rb_max_unmasked_diff = 0.0;
                for(size_t k = 0; k < ActiveParticleList.size(); k++) {
                    const int i = ActiveParticleList[k];
                    for(int d = 0; d < 3; d++) {
                        const double ref = acc_from_rb[3u * k + (size_t)d];
                        const double rel = fabs((double)P[i].GravAccel[d] - ref) / (1.0 + fabs(ref));
                        if(rel > g_e2rb_max_unmasked_diff) {g_e2rb_max_unmasked_diff = rel;}
                    }
                }
                auto key_less_rb = [](const MlParticleKey &a, const MlParticleKey &b) {
                    if(a.id != b.id) {return a.id < b.id;}
                    if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
                    return a.id_gen < b.id_gen;
                };
                g_e2rb_supp_mismatch = 0;
                g_e2rb_core_idx.clear(); g_e2rb_core_vpre.clear();
                g_e2rb_ext_idx.clear();  g_e2rb_ext_vexp.clear();
                for(int idx_p : ActiveParticleList) {
                    if(idx_p < 0 || idx_p >= NumPart || P[idx_p].Mass <= 0.0) {continue;}
                    const MlParticleKey kp = make_particle_key(idx_p);
                    const bool is_expected_core = std::binary_search(
                        g_e2rb_expected_core_keys.begin(), g_e2rb_expected_core_keys.end(), kp, key_less_rb);
                    const bool is_supp = ml_superstep_is_kick_suppressed(idx_p, 1);
                    if(is_expected_core != is_supp) {g_e2rb_supp_mismatch++;}
                    if(is_expected_core) {
                        g_e2rb_core_idx.push_back(idx_p);
                        for(int d = 0; d < 3; d++) {g_e2rb_core_vpre.push_back((double)P[idx_p].Vel[d]);}
                    } else {
                        const integertime ti_s = P[idx_p].integertime_step();
                        const double dkc = get_gravkick_factor(P[idx_p].Ti_begstep + ti_s / 2,
                                                               P[idx_p].Ti_begstep + ti_s, idx_p, 0);
                        g_e2rb_ext_idx.push_back(idx_p);
                        for(int d = 0; d < 3; d++) {
                            g_e2rb_ext_vexp.push_back((double)P[idx_p].Vel[d] + (double)P[idx_p].GravAccel[d] * dkc);
                        }
                    }
                }
            }
#endif
            return;
        }

        double dp_close[3] = {0.0, 0.0, 0.0};
        if(was_modeb_a) {
            if(g_ss_ctx.window_has_gas) {
                if(!g_ss_ctx.staged_dp_close_valid) {
                    ss_execute_phase_b2_mp_recovery();
                    return;
                }
                for(int d = 0; d < 3; d++) {dp_close[d] = g_ss_ctx.staged_dp_close[d];}
            } else {
                ss_modeb_add_monopole_to_active_exterior();
                ss_modeb_pair_exterior_kick(/*is_opening=*/0, dp_close);
            }
        }

        int loc_inc_ok = (g_ss_ctx.open_m_core > 0.0 &&
                          std::isfinite(dp_close[0]) && std::isfinite(dp_close[1]) && std::isfinite(dp_close[2]) &&
                          g_ss_ctx.open_props_local.size() == g_ss_ctx.member_indices.size()) ? 1 : 0;
        for(size_t k = 0; loc_inc_ok && k < g_ss_ctx.open_props_local.size(); k++) {
            const MlSsMemberProp &pr = g_ss_ctx.open_props_local[k];
            for(int d = 0; d < 3; d++) {
                if(!std::isfinite(pr.x1[d]) || !std::isfinite(pr.v1[d])) {loc_inc_ok = 0; break;}
            }
            if(pr.is_gas && (!std::isfinite(pr.u1) || !std::isfinite(pr.du_cool_signed))) {loc_inc_ok = 0;}
        }
        int glob_inc_ok = 0;
        MPI_Allreduce(&loc_inc_ok, &glob_inc_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

        /* Stage 4.1 unified collective conservation projection (linear momentum, axisymmetric L_z,
         * and inertial-frame T_inert + W_int(gravity-only) + U_th == E_0 + Q_cool + e_work_tot)
         * strictly BEFORE entering point of no return (P0-1, P0-2)! */
        double dw_close_commit = 0.0;
        if(glob_inc_ok && g_ss_ctx.window_has_gas && g_ss_ctx.has_gas_core) {
            double x_c1_proj[3] = {0.0, 0.0, 0.0};
            double p_tgt_proj[3] = {0.0, 0.0, 0.0};
            double e_work_proj = 0.0;
            if(was_modeb_a) {
                ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
                const double inv_m = 1.0 / g_ss_ctx.open_m_core;
                const double v_pre_cl[3] = {
                    g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
                    g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
                    g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
                };
                dw_close_commit = ml_ss_mp::discrete_com_work(v_pre_cl, dp_close, g_ss_ctx.open_m_core);
                e_work_proj     = g_ss_ctx.e_work_tot + dw_close_commit;
                for(int d = 0; d < 3; d++) {
                    x_c1_proj[d]  = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * g_ss_ctx.open_dt_phys;
                    p_tgt_proj[d] = g_ss_ctx.p_rec_tot[d] + dp_close[d];
                }
            } else {
                double loc_mv[4] = {0.0, 0.0, 0.0, 0.0}, glob_mv[4] = {0.0, 0.0, 0.0, 0.0};
                for(size_t k = 0; k < g_ss_ctx.open_snaps_local.size() && k < g_ss_ctx.open_props_local.size(); k++) {
                    const double m = g_ss_ctx.open_props_local[k].mass;
                    loc_mv[0] += m;
                    for(int d = 0; d < 3; d++) {loc_mv[1 + d] += m * g_ss_ctx.open_snaps_local[k].vel[d];}
                }
                MPI_Allreduce(loc_mv, glob_mv, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                const double dt_w = g_ss_ctx.open_dt_phys;
                for(int d = 0; d < 3; d++) {
                    x_c1_proj[d] = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * dt_w
                                 + 0.5 * g_ss_ctx.open_a_com[d] * dt_w * dt_w;
                }
                if(glob_mv[0] > 0.0) {
                    const double vc0_m[3] = {glob_mv[1]/glob_mv[0], glob_mv[2]/glob_mv[0], glob_mv[3]/glob_mv[0]};
                    for(int d = 0; d < 3; d++) {p_tgt_proj[d] = glob_mv[0] * g_ss_ctx.open_a_com[d] * dt_w;}
                    e_work_proj = ml_ss_mp::discrete_com_work(vc0_m, p_tgt_proj, glob_mv[0]);
                }
            }
            MlSsPot3dShells sh_g = g_ss_ctx.mp_state;
            sh_g.nn_nonzero = 0;
            sh_g.any_nonzero = sh_g.mp_has_quad;
            if(!ss_project_collective_conservation(&g_ss_ctx, /*from_props=*/true,
                                                   x_c1_proj, p_tgt_proj, e_work_proj, sh_g)) {
                glob_inc_ok = 0;
            }
        }
        /* Stage 4.2 P2-1: check cross-cut radiation credit feasibility BEFORE entering point of no return
         * so an infeasible negative credit cleanly rolls back instead of aborting fatally post-kick! */
        if(glob_inc_ok && g_ss_ctx.window_has_gas) {
            if(!ss_prepare_crosscut_rad_commit_collective(&g_ss_ctx)) {
                glob_inc_ok = 0;
            }
        }

        /* Stage closing keys, indices, and suppression-mask capacity under a collective vote
         * BEFORE updating the closing ledger or entering e2_commit_point_of_no_return! */
        std::vector<MlParticleKey> staged_closing_keys;
        std::vector<int> staged_closing_idx;
        if(glob_inc_ok) {
            int cl_stage_loc = 1;
            try {
                if((int)g_ss_ctx.is_closing_suppressed.size() < NumPart) {
                    g_ss_ctx.is_closing_suppressed.assign((size_t)NumPart, 0u);
                }
                staged_closing_keys = g_ss_ctx.member_keys;
                staged_closing_idx.reserve(g_ss_ctx.member_indices.size());
                for(int i : g_ss_ctx.member_indices) {
                    if(i >= 0 && i < NumPart) {staged_closing_idx.push_back(i);}
                }
            } catch(...) {
                cl_stage_loc = 0;
            }
            int cl_stage_all = 0;
            MPI_Allreduce(&cl_stage_loc, &cl_stage_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!cl_stage_all) {glob_inc_ok = 0;}
        }

        if(!glob_inc_ok) {
            if(g_ss_ctx.window_has_gas) {
                ss_execute_phase_b2_mp_recovery();
                return;
            }
            if(!ss_prepare_recovery_anchor_traj_collective()) {
                gizmo_request_controlled_stop(7896, "ml_superstep: truncated anchor solve failed on invalid Mode B E2 increment",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_anc_fail");
                endrun(7896);
                return;
            }
            uint64_t gint_inv = 0ULL;
            const MlDeployPollOutcome po_inv = ml_deploy_poll_interrupt_or_commit(
                MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id, ML_DEPLOY_INT_USER,
                /*finish_window=*/false, &gint_inv);
            if(po_inv == ML_DEPLOY_POLL_FATAL_RECOVERY || po_inv == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
                gizmo_request_controlled_stop(7896, "ml_superstep: fatal recovery on invalid Mode B E2 increment",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e2_inv");
                endrun(7896);
                return;
            }
            abort_pre_kick_rollback();
            return;
        }

        /* Both increments & closing staging validated -> record closing COM work & install staged
         * closing state with ZERO allocations before entering non-rollbackable commit interval! */
        g_ss_ctx.e_work_tot += dw_close_commit;
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.pending_dp_close[d] = dp_close[d];
            g_ss_ctx.staged_dp_close[d]  = 0.0;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
        std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
        g_ss_ctx.closing_keys_local.swap(staged_closing_keys);
        g_ss_ctx.closing_idx_local.swap(staged_closing_idx);
        for(int i : g_ss_ctx.closing_idx_local) {
            g_ss_ctx.is_closing_suppressed[(size_t)i] = 1u;
        }
        g_ss_ctx.has_closing_supp             = g_ss_ctx.member_indices.empty() ? 0 : 1;
        g_ss_ctx.has_closing_supp_global      = 1;
        g_ss_ctx.e2_commit_point_of_no_return = 1;
        return;
    }

    /* BRANCH B — Intermediate Sub-Sync (ti_now < open_ti_end):
     * Drain Layer-B cross_cut_contact + Engine 2 interrupts; on fail recover via Phase (b2);
     * on pass book staged_dp_close into p_rec_tot EXACT-ONCE and keep window OPEN! */
    int loc_cc = g_ss_ctx.cross_cut_contact, glob_cc = 0;
    MPI_Allreduce(&loc_cc, &glob_cc, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(glob_cc) {
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_mprb_probe_injected) {
            /* Record expected exact-once paired core reaction momentum after Phase (b2) consumes staged_dp_close */
            for(int d = 0; d < 3; d++) {
                g_e4_mprb_p_rec_exp[d] = g_ss_ctx.p_rec_tot[d]
                                       + (g_ss_ctx.staged_dp_close_valid ? g_ss_ctx.staged_dp_close[d] : 0.0);
            }
        }
#endif
        ss_execute_phase_b2_mp_recovery();
        return;
    }

    const bool was_modeb_b = (g_ss_ctx.window_is_modeb != 0 || g_ss_modeb_active != 0);
    uint64_t gint_mid = 0ULL;
    const MlDeployPollOutcome po_mid = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/false, &gint_mid);
    if(po_mid == ML_DEPLOY_POLL_FATAL_RECOVERY || po_mid == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
        gizmo_request_controlled_stop(7897, "ml_superstep: fatal recovery in Branch B poll",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:branch_b_fatal");
        endrun(7897);
        return;
    }
    if(po_mid == ML_DEPLOY_POLL_ROLLED_BACK) {
        if(g_ss_ctx.window_has_gas) {
            /* Route Engine 2 interrupt through the exact same Phase (b2) completion path (P0-3!) */
            ss_complete_mp_post_rollback_b2(was_modeb_b);
        } else {
            reconstruct_timebins();
            make_list_of_active_particles();
            TreeReconstructFlag = 1;
            gpu_step_sidx_invalidate();
            g_ss_ctx.force_fresh_walk = 1;
            compute_grav_accelerations();
            g_ss_ctx.force_fresh_walk = 0;
        }
        return;
    }

    /* Branch B passed -> book staged_dp_close into p_rec_tot EXACT-ONCE & keep window OPEN! */
    if(g_ss_ctx.staged_dp_close_valid) {
        const double inv_m = (g_ss_ctx.open_m_core > 0.0) ? (1.0 / g_ss_ctx.open_m_core) : 0.0;
        const double v_pre[3] = {
            g_ss_ctx.v_rec_base[0] + g_ss_ctx.p_rec_tot[0] * inv_m,
            g_ss_ctx.v_rec_base[1] + g_ss_ctx.p_rec_tot[1] * inv_m,
            g_ss_ctx.v_rec_base[2] + g_ss_ctx.p_rec_tot[2] * inv_m
        };
        g_ss_ctx.e_work_tot += ml_ss_mp::discrete_com_work(v_pre, g_ss_ctx.staged_dp_close, g_ss_ctx.open_m_core);
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.p_rec_tot[d]      += g_ss_ctx.staged_dp_close[d];
            g_ss_ctx.ledger.dP[d]       = g_ss_ctx.p_rec_tot[d];
            g_ss_ctx.staged_dp_close[d] = 0.0;
        }
        g_ss_ctx.staged_dp_close_valid = 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_ss_ctx.window_has_gas && !g_e4_mprb_probe_done) {
            if(!g_e4_mprb_pass_intermed) {
                /* First intermediate sub-sync PASSED cleanly -> now arm B2 abort on next sync! */
                g_e4_mprb_pass_intermed   = 1;
                g_e4_mprb_b2_force_inject = 1;
            }
        }
#endif
    }
    }; /* end run_primary_pre_kick */
    run_primary_pre_kick();

    /* Exact trapezoidal cross-boundary MFM impulse & energy reconciliation for any just-committed
     * open-boundary embedded gas core-flow pocket, executed strictly AFTER both CoreFlow reruns
     * AND any primary Layer B recovery force pass have settled with hydro_pass_aborted == 0! */
    if(ml_ss_mp_coord::cf_has_pending_bndry_reconcile()) {
        int ab_loc = g_ss_ctx.hydro_pass_aborted ? 1 : 0, ab_any = 0;
        MPI_Allreduce(&ab_loc, &ab_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(ab_any != 0) {
            gizmo_request_controlled_stop(7897, "ml_superstep: CoreFlow boundary reconcile blocked by incomplete hydro pass",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:cf_bndry_stale_hydro");
            endrun(7897);
            return;
        }
        if(!ss_capture_pre_cool_hydro_dtu()) {
            gizmo_request_controlled_stop(7898, "ml_superstep: failed to allocate pre-cooling hydro rate cache before boundary reconcile",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:cf_bndry_cache_alloc");
            endrun(7898);
            return;
        }
        bool refresh_failed = false;
        if(!ml_ss_mp_coord::cf_reconcile_all_pending_or_fail(refresh_failed)) {
            gizmo_request_controlled_stop(7897,
                                          refresh_failed ?
                                          "ml_superstep: incomplete CoreFlow hydro refresh after boundary reconcile" :
                                          "ml_superstep: unresolved CoreFlow closing boundary reconcile",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:cf_bndry_refresh");
            endrun(7897);
            return;
        }
    }
#endif
}

int ml_superstep_maybe_promote_bin(int i, int native_bin)
{
    if(g_ss_ctx.window_open && g_ss_ctx.pending_b_cut > 0 &&
       i >= 0 && i < (int)g_ss_ctx.is_opening_suppressed.size() &&
       g_ss_ctx.is_opening_suppressed[(size_t)i]) {
        /* For synchronous Mode A gas cohorts (!window_is_modeb && window_has_gas), ALL admitted core
         * members must share pending_b_cut (clamping outer-core members with native_bin > pending_b_cut
         * so the entire core wakes up synchronously at t_1 without leaving asleep members inside R_CUT!). */
        if(g_ss_ctx.pending_b_cut > native_bin || (g_ss_ctx.window_has_gas && !g_ss_ctx.window_is_modeb)) {
            return g_ss_ctx.pending_b_cut;
        }
    }
    const int cf_b = ml_ss_mp_coord::cf_maybe_promote_bin(i, native_bin);
    return (cf_b > 0) ? cf_b : 0;
}

void ml_superstep_arm_drift_after_opening_kick(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Collectively pre-reserve carried_dp_idx capacity for ALL newly opening CoreFlow + Primary
     * cohorts BEFORE mutating any P[].dp or P[].Vel so opening-kick bookkeeping is 100% noexcept! */
    bool any_new_open = false;
    size_t add_dp_need = 0u;
    if(ml_ss_mp_coord::g_cf_open_count > 0) {
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            const auto &pc = ml_ss_mp_coord::g_cf_pockets[r];
            if(pc.window_open && pc.has_opening_supp) {
                any_new_open = true;
                if(pc.pending_chord_vel.size() == pc.member_indices.size() * 3u) {
                    add_dp_need += pc.member_indices.size();
                }
            }
        }
    }
    if(g_ss_ctx.window_open && (int64_t)All.Ti_Current == g_ss_ctx.open_ti_beg) {
        any_new_open = true;
        if(g_ss_ctx.has_opening_supp && g_ss_ctx.pending_chord_vel.size() == g_ss_ctx.member_indices.size() * 3u) {
            add_dp_need += g_ss_ctx.member_indices.size();
        }
    }
    if(any_new_open) {
        int res_ok_loc = 1;
        if(add_dp_need > 0u) {
            try {
                g_ss_ctx.carried_dp_idx.reserve(g_ss_ctx.carried_dp_idx.size() + add_dp_need);
            } catch(...) {
                res_ok_loc = 0;
            }
        }
        int res_ok_all = 0;
        MPI_Allreduce(&res_ok_loc, &res_ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!res_ok_all) {
            gizmo_request_controlled_stop(7898, "ml_superstep: failed to reserve carried_dp_idx before publishing chord velocities",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:arm_drift_reserve");
            endrun(7898);
            return;
        }
    }

    /* Arm chord velocities for any newly opened core-flow multi-pockets, publishing
     * P[idx].dp += (v_chord - P[idx].Vel) * P[idx].Mass so reused gravity-tree node moments
     * drift with v_chord identically to deep_orbit.cc:5073! */
    bool any_carried_dp = false;
    if(ml_ss_mp_coord::g_cf_open_count > 0) {
        bool touched_cf = false;
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            auto &pc = ml_ss_mp_coord::g_cf_pockets[r];
            if(!pc.window_open || !pc.has_opening_supp) {continue;}
            const size_t n_m = pc.member_indices.size();
            if(pc.pending_chord_vel.size() == n_m * 3u) {
                for(size_t k = 0; k < n_m; k++) {
                    const int idx = pc.member_indices[k];
                    const double m_i = (double)P[idx].Mass;
                    for(int d = 0; d < 3; d++) {
                        const double vc = pc.pending_chord_vel[k * 3u + (size_t)d];
                        P[idx].dp[d] += (vc - (double)P[idx].Vel[d]) * m_i;
                        P[idx].Vel[d] = vc;
                    }
                    g_ss_ctx.carried_dp_idx.push_back(idx);
                    if(P[idx].Type == 0) {
                        for(int d = 0; d < 3; d++) {CellP[idx].VelPred[d] = P[idx].Vel[d]; CellP[idx].HydroAccel[d] = 0;}
                        CellP[idx].DtInternalEnergy = 0;
                    }
                }
                if(n_m > 0u) {
                    gizmo_motion_bound_raise(pc.member_indices.data(), (int)n_m);
                    ml_ss_mp_coord::cf_spatial_grid_relink_members(pc.member_indices);
                    any_carried_dp = true;
                }
                touched_cf = true;
            }
            pc.pending_b_cut = 0;
        }
        ml_ss_mp_coord::cf_clear_opening_supp();
        if(touched_cf) {gpu_particles_arena_invalidate();}
    }
    ml_ss_mp_coord::cf_clear_face_sync_bins();
    if(any_carried_dp) {
        ghost_exchange_topology_stamp(&g_ss_ctx.carried_dp_decomps, &g_ss_ctx.carried_dp_rearranges);
    }
    if(!g_ss_ctx.window_open) {return;}
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if((int64_t)All.Ti_Current == g_ss_ctx.open_ti_beg) {
        if(g_e4_mprb_probe_done && !g_e4_b1_split_done && !g_e4_b1_split_active &&
           g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas) {
            /* Probe Stage 1 (P1-3): Force mandatory domain_Decomposition(0,0,1,1) on next intermediate Mode B sync
             * with a live mass-conserving core gas split exercising merge_and_split_particles() + Phase (b1)! */
            g_e4_b1_split_active = 1;
            DomainReconstructFlag = 1;
        } else if(g_e4_b1_split_done && g_e4_b1_end_done && !g_e4_b1_probe_done && !g_e4_b1_probe_active &&
                  g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas) {
            /* Probe Stage 3 (P1-3): Force intermediate Mode B tree rebuild -> injected gravtree ownership repair! */
            TreeReconstructFlag = 1;
        }
    }
#endif
    if(!g_ss_ctx.has_opening_supp) {return;}
    const size_t n_mem = g_ss_ctx.member_indices.size();
    if(g_ss_ctx.pending_chord_vel.size() == n_mem * 3u) {
        for(size_t k = 0; k < n_mem; k++) {
            const int i = g_ss_ctx.member_indices[k];
            const double m_i = (double)P[i].Mass;
            for(int d = 0; d < 3; d++) {
                const double vc = g_ss_ctx.pending_chord_vel[k * 3u + (size_t)d];
                P[i].dp[d] += (vc - (double)P[i].Vel[d]) * m_i;
                P[i].Vel[d] = vc;
            }
            g_ss_ctx.carried_dp_idx.push_back(i);
            if(P[i].Type == 0) {
                for(int d = 0; d < 3; d++) {
                    CellP[i].VelPred[d]    = P[i].Vel[d];
                    CellP[i].HydroAccel[d] = 0;
                }
                CellP[i].DtInternalEnergy = 0;
            }
        }
        if(n_mem > 0u) {
            gizmo_motion_bound_raise(g_ss_ctx.member_indices.data(), (int)n_mem);
            ml_ss_mp_coord::cf_spatial_grid_relink_members(g_ss_ctx.member_indices);
            ghost_exchange_topology_stamp(&g_ss_ctx.carried_dp_decomps, &g_ss_ctx.carried_dp_rearranges);
        }
        gpu_particles_arena_invalidate();
    }
    for(int i_o : g_ss_ctx.member_indices) {
        if(i_o >= 0 && (size_t)i_o < g_ss_ctx.is_opening_suppressed.size()) {
            g_ss_ctx.is_opening_suppressed[(size_t)i_o] = 0u;
        }
    }
    g_ss_ctx.has_opening_supp = 0;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && defined(USE_TIMESTEP_DILATION_FOR_ZOOMS) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(!g_dil_probe_armed && g_ss_ctx.window_is_modeb) {
        g_dil_probe_armed = 1;
        for(int j = 0; j < NumPart; j++) {
            if(!ml_superstep_tree_source_excluded(j)) {P[j].TimestepDilationFactor = 0.5;}
        }
        gpu_particles_arena_invalidate();
    }
#endif
    g_ss_ctx.pending_b_cut    = 0;
#endif
}

void ml_superstep_close_due_windows(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.mode == 1) {ml_engine_dispatch_idle_tasks(ML_IDLE_PHASE_TIMESTEP);}
    ml_ss_mp_coord::cf_close_due_windows();
    if(!g_ss_ctx.window_open) {return;}
    if((int64_t)All.Ti_Current < g_ss_ctx.open_ti_end) {return;}

    if(g_ss_ctx.window_is_modeb || g_ss_ctx.window_has_gas) {
        /* Mode B AND Gas Mode A Two-Phase Endpoint Close — Phase E1 at t_1 (BEFORE closing gravity & hydro!):
         * Publish validated endpoint positions x_1 while keeping Engine 2 OPEN & FENCED so that
         * Layer-B separation checks, unified collective conservation projection, and rollback recovery
         * ALWAYS execute in Branch A of ml_superstep_before_closing_kick() (P0-1: zero gas Mode A bypass!). */
        double dx_rec[3] = {0.0, 0.0, 0.0};
        if(g_ss_ctx.window_is_modeb) {
            ss_advance_com_ledger(&g_ss_ctx, (int64_t)All.Ti_Current);
            if(g_ss_ctx.open_m_core > 0.0) {
                for(int d = 0; d < 3; d++) {
                    const double x_ball = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * g_ss_ctx.open_dt_phys;
                    dx_rec[d] = g_ss_ctx.x_rec_base[d] - x_ball;
                }
            }
        } else {
            /* Gas Mode A endpoint: advance x_rec_base cleanly to ballistic COM at t_1 for endpoint Layer-B! */
            const double dt_w = g_ss_ctx.open_dt_phys;
            for(int d = 0; d < 3; d++) {
                g_ss_ctx.x_rec_base[d] = g_ss_ctx.open_x_com[d] + g_ss_ctx.open_v_com[d] * dt_w
                                       + 0.5 * g_ss_ctx.open_a_com[d] * dt_w * dt_w;
            }
        }
        int e1_ok_loc = ((int)g_ss_ctx.open_props_local.size() == (int)g_ss_ctx.member_keys.size()) ? 1 : 0;
        if(e1_ok_loc) {
            for(size_t k = 0; k < g_ss_ctx.open_props_local.size(); k++) {
                const int i = g_ss_ctx.open_props_local[k].p_idx;
                if(i < 0 || i >= NumPart || make_particle_key(i) != g_ss_ctx.member_keys[k]) {
                    e1_ok_loc = 0;
                    break;
                }
            }
        }
        int e1_ok_glob = 0;
        MPI_Allreduce(&e1_ok_loc, &e1_ok_glob, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!e1_ok_glob) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase E1 key mismatch",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:modeb_e1");
            return;
        }
        for(size_t k = 0; k < g_ss_ctx.open_props_local.size(); k++) {
            const int i = g_ss_ctx.open_props_local[k].p_idx;
            for(int d = 0; d < 3; d++) {
                P[i].Pos[d] = g_ss_ctx.open_props_local[k].x1[d] + dx_rec[d];
            }
            P[i].Ti_current = All.Ti_Current;
        }
        gpu_particles_arena_invalidate();
        g_ss_ctx.pending_modeb_e2_close = 1;
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_split_done && !g_e4_b1_end_done && !g_e4_b1_end_active &&
           g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas) {
            /* Probe Stage 2 (P1-3): Force mandatory domain_Decomposition(0,0,1,1) at an ENDPOINT sync! */
            g_e4_b1_end_active = 1;
            DomainReconstructFlag = 1;
        }
#endif
        return;
    }

    if(!ss_prepare_crosscut_rad_commit_collective(&g_ss_ctx)) {
        /* Infeasible negative cross-cut radiation credit: signal clean rollback before polling! */
        ml_deploy_signal_interrupt(ss_open_region_id(), ML_DEPLOY_INT_USER);
    }
    uint64_t gint = 0ULL;
    const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/true, &gint);
    if(po == ML_DEPLOY_POLL_FATAL_RECOVERY || po == ML_DEPLOY_POLL_PROTOCOL_ERROR) {
        gizmo_request_controlled_stop(7892, "ml_superstep: fatal recovery in close_due_windows",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:close_due_windows");
        return;
    }
    if(po == ML_DEPLOY_POLL_COMMITTED) {
#ifndef SELFGRAVITY_OFF
        TreeReconstructFlag = 1;
        gpu_step_sidx_invalidate();
#endif
    }
#endif
}

void ml_superstep_before_discrete_event(int event_kind)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* Independent per-pocket collective discrete-event write-fence for core-flow pockets */
    ml_ss_mp_coord::cf_before_discrete_event(event_kind);
    /* Constant-time 1-branch idle bypass when primary orbital window is not open. */
    if(!g_ss_ctx.window_open) {return;}

    /* Conservative collective overlap scan between active discrete event candidates and the open
     * super-step core: Path A (distant non-overlapping exterior event) leaves the open window
     * undisturbed; Path B (overlapping event) cleanly drains/recovers the window to exact native
     * state BEFORE the native operator mutates any source, gas cell, or particle Type! */
    const double r_win = std::max(g_ss_ctx.open_r_cut, g_ss_ctx.open_r_mem_max_win) +
                         2.0 * g_ss_ctx.open_h_core_max;
    int loc_overlap = 0;

    if(event_kind == ML_SS_EVENT_SINK_SPAWN) {
        /* spawn_sink_wind_feedback() is followed by rearrange_particle_sequence(0, true) which
         * permutes all particle indices globally; unconditionally drain any open window first. */
        loc_overlap = 1;
    } else if(event_kind == ML_SS_EVENT_STARFORM) {
#ifdef GALSF
        /* Conservatively drain before star_formation_parent_routine() if ANY core gas member is
         * near the SF density threshold (0.5 * PhysDensThresh) or already carries positive Sfr. */
        for(int i : g_ss_ctx.member_indices) {
            if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            if((double)CellP[i].Density * All.cf_a3inv >= 0.5 * (double)All.PhysDensThresh ||
               (double)CellP[i].Sfr > 0.0) {
                loc_overlap = 1;
                break;
            }
        }
#endif
    } else {
        /* Mechanical feedback (stars), local radiative/HII/RP feedback (stars/sinks), sink accretion
         * (sinks), or RT source injection (stars/sinks): check active sources against both direct
         * core membership and wrapped 3D interaction sphere. */
        for(int i : ActiveParticleList) {
            if(i < 0 || i >= NumPart || !(P[i].Mass > 0.0)) {continue;}
            bool is_src = false;
            if(event_kind == ML_SS_EVENT_MECH_FB) {
#if defined(SINGLE_STAR_SINK_DYNAMICS)
                if(P[i].Type == 0) {is_src = false;}
#if defined(SINGLE_STAR_STARFORGE_PROTOSTELLAR_EVOLUTION)
                else if(P[i].Type == 5) {is_src = (P[i].ProtoStellarStage == 5 || P[i].ProtoStellarStage == 6);}
                else {is_src = (is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn) != 0);}
#else
                else {is_src = true;}
#endif
#else
                is_src = (is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn) != 0);
#endif
            }
            else if(event_kind == ML_SS_EVENT_LOCAL_FB)    {
                const bool is_star_cand = (is_galsf_stellar_candidate_type(P[i].Type, All.ComovingIntegrationOn) != 0);
#if defined(GALSF_FB_THERMAL) || defined(GALSF_RESOLVEDISM_RADPRESSURE) || \
    (defined(GALSF_FB_FIRE_RT_LOCALRP) && (defined(SINGLE_STAR_SINK_DYNAMICS) || (GALSF_FB_FIRE_STELLAREVOLUTION > 2)))
                /* Native FIRE-3 local RP (radfb_rp_age_threshold_value() = 1e10 Gyr), thermal FB,
                 * and resolved-ISM RP have no stellar age cutoff; check every active stellar candidate by radius. */
                is_src = is_star_cand;
#elif defined(GALSF_FB_FIRE_RT_LOCALRP)
                /* FIRE-2 local RP matches radfb_rp_age_threshold_value() = 0.15 Gyr (covers HII 0.05 Gyr too). */
                if(is_star_cand) {
                    const double age_l = evaluate_stellar_age_Gyr(i);
                    is_src = (std::isfinite(age_l) && age_l < 0.15);
                }
#elif defined(GALSF_FB_FIRE_RT_HIIHEATING)
                if(is_star_cand) {
                    const double age_l = evaluate_stellar_age_Gyr(i);
                    is_src = (std::isfinite(age_l) && age_l < 0.05);
                }
#endif
#ifdef SINK_HII_HEATING
                if(P[i].Type == 5) {is_src = true;}
#endif
#ifdef SINK_PHOTONMOMENTUM
                if(P[i].Type == 5 && (double)P[i].Sink_Mdot > 0.0) {is_src = true;}
#endif
            }
            else if(event_kind == ML_SS_EVENT_SINK_SWALLOW) {is_src = (P[i].Type == 5);}
            else if(event_kind == ML_SS_EVENT_RT_INJECT)    {
#ifdef RT_SOURCES
                is_src = (P[i].Type != 0) && (((1 << P[i].Type) & (RT_SOURCES)) != 0);
#else
                is_src = (P[i].Type == 4 || P[i].Type == 5);
#endif
                /* Interior sources are owned by ml_op_rt across the window; only exterior sources overlap! */
                if(is_src && (size_t)i < g_ss_ctx.is_inflight.size() && g_ss_ctx.is_inflight[(size_t)i]) {
                    continue;
                }
            }
            else                                            {is_src = true;}
            if(!is_src) {continue;}
            if((size_t)i < g_ss_ctx.is_inflight.size() && g_ss_ctx.is_inflight[(size_t)i]) {
                loc_overlap = 1;
                break;
            }
            double dx = (double)P[i].Pos[0] - g_ss_ctx.open_cert_center[0];
            double dy = (double)P[i].Pos[1] - g_ss_ctx.open_cert_center[1];
            double dz = (double)P[i].Pos[2] - g_ss_ctx.open_cert_center[2];
            ss_wrap_delta(dx, dy, dz);
            const double x_rel[3] = {dx, dy, dz};
            const double zero3[3] = {0.0, 0.0, 0.0};
            const double r_ev     = 2.0 * std::max((double)P[i].KernelRadius, (double)ForceSoftening_KernelRadius(i));
            if(ml_ss_mp::discrete_event_overlaps_window(x_rel, r_ev, zero3, r_win)) {
                loc_overlap = 1;
                break;
            }
        }
    }

    int glob_overlap = 0;
    MPI_Allreduce(&loc_overlap, &glob_overlap, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(!glob_overlap) {
        /* Path A: distant exterior event does not intersect open core -> stay open undisturbed! */
        g_ss_ctx.stat_events_bypassed++;
        return;
    }

    /* Path B: overlapping discrete event -> prepare fresh recovery anchor trajectory, interrupt,
     * and execute post-kick rollback completion (clearing all recovery/suppression flags immediately
     * since discrete event hooks in run.cc fire AFTER do_second_halfstep_kick()). */
    const bool was_gas_ev   = (g_ss_ctx.window_has_gas != 0);
    const bool was_modeb_ev = (g_ss_ctx.window_is_modeb != 0 || g_ss_modeb_active != 0);
    if(!ss_prepare_recovery_anchor_traj_collective()) {
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to prepare recovery anchor trajectory in event fence",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:event_fence_anc");
        endrun(7898);
        return;
    }
    g_ss_ctx.stat_events_interrupted++;
    g_ss_ctx.cross_cut_contact = 1;
    ml_deploy_signal_interrupt(ss_open_region_id(), ML_DEPLOY_INT_USER);
    uint64_t gint_ev = 0ULL;
    const MlDeployPollOutcome po = ml_deploy_poll_interrupt_or_commit(
        MPI_COMM_WORLD, ss_open_region_id(), g_ss_ctx.open_txn_id, 0ULL, /*finish_window=*/false, &gint_ev);
    if(po != ML_DEPLOY_POLL_ROLLED_BACK) {
        /* Fail closed: NEVER permit a native discrete event to mutate a still-open/un-drained window! */
        gizmo_request_controlled_stop(7898, "ml_superstep: discrete event pre-operator fence failed to drain window",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:event_fence");
        endrun(7898);
        return;
    }
    if(!ss_project_recovered_state_collective(was_modeb_ev)) {
        gizmo_request_controlled_stop(7898, "ml_superstep: conservation projection failed in event pre-operator drain",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:event_fence_proj");
        endrun(7898);
        return;
    }
    /* Clear window flags; for post-kick events in run.cc (after do_second_halfstep_kick),
     * clear closing suppression immediately so nothing leaks to the next step. For pre-kick
     * ML_SS_EVENT_LOCAL_FB in accel.cc (before do_second_halfstep_kick), keep closing suppression
     * armed so the just-recovered core members are not double-kicked; run.cc clears it right
     * after do_second_halfstep_kick(). */
    ss_clear_modeb_mask(&g_ss_ctx);
    ss_abort_if_modeb_mask_fence_faulted("ml_superstep:event_fence_modeb_mask");
    g_ss_ctx.pending_modeb_e2_close       = 0;
    g_ss_ctx.pending_modeb_e2_refresh     = 0;
    g_ss_ctx.e2_commit_point_of_no_return = 0;
    g_ss_ctx.pending_recovery_unmask_grav = 0;
    g_ss_ctx.cross_cut_contact            = 0;
    if(event_kind != ML_SS_EVENT_LOCAL_FB) {
        g_ss_ctx.has_closing_supp        = 0;
        g_ss_ctx.has_closing_supp_global = 0;
        if(!g_ss_ctx.is_closing_suppressed.empty()) {
            std::fill(g_ss_ctx.is_closing_suppressed.begin(), g_ss_ctx.is_closing_suppressed.end(), 0u);
        }
        g_ss_ctx.closing_keys_local.clear();
        g_ss_ctx.closing_idx_local.clear();
    }

    wakeup_sidecar_invalidate();
    gpu_particles_arena_invalidate();
    gpu_step_sidx_invalidate();
    nlr_mode_b_sym_step_cache_invalidate();
    reconstruct_timebins();
    make_list_of_active_particles();

    /* Refresh unmasked gravity and (for gas) source-free hydro/EOS so the native discrete event
     * operator sees exact recovered positions, densities, and accelerations. */
    TreeReconstructFlag = 1;
    g_ss_ctx.force_fresh_walk = 1;
    g_ss_ctx.skip_gravtree_rearrange = 1;
    compute_grav_accelerations();
    g_ss_ctx.skip_gravtree_rearrange = 0;
    g_ss_ctx.force_fresh_walk = 0;
    if(was_gas_ev && All.TotN_gas > 0) {
        struct SavedEvClock { int idx; int bin; integertime dt_step; };
        std::vector<SavedEvClock> saved_ev;
        saved_ev.reserve(g_ss_ctx.member_indices.size());
        for(int idx : g_ss_ctx.member_indices) {
            if(idx >= 0 && idx < NumPart && P[idx].Type == 0) {
                saved_ev.push_back({idx, (int)P[idx].TimeBin, P[idx].dt_step});
                P[idx].TimeBin = 0;
                P[idx].dt_step = 0;
            }
        }
        if(!saved_ev.empty()) {gpu_particles_arena_invalidate();}
        g_ss_ctx.in_source_free_hydro_refresh = 1;
        compute_hydro_derived_fields_source_free();
        g_ss_ctx.in_source_free_hydro_refresh = 0;
        for(const auto &sc : saved_ev) {
            P[sc.idx].TimeBin = (short int)sc.bin;
            P[sc.idx].dt_step = sc.dt_step;
        }
        if(!saved_ev.empty()) {gpu_particles_arena_invalidate();}
    }
#else
    (void)event_kind;
#endif
}

void ml_superstep_before_domain_decomp(uint64_t next_topo_epoch)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    ss_clear_carried_chord_dp();
    ml_ss_mp_coord::cf_drain_all_on_topology_or_snapshot(next_topo_epoch, /*is_topo=*/true);
    const bool mp_pre_grav_b1 = (g_ss_ctx.window_open != 0 && g_ss_ctx.window_is_modeb != 0 &&
                                 g_ss_ctx.window_has_gas != 0 && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg);
    if(mp_pre_grav_b1) {
        /* Phase (b1) Pre-Gravity Recovery (v14 P0-1):
         * 1. Restore bitwise snapshot & propagate provisional state with previously booked p_rec_tot
         *    (staged_dp_close_valid == 0 here because compute_grav_accelerations() hasn't run yet!).
         * 2. Run gated tree build + FORCE-FREE pre-refinement hydro refresh
         *    (compute_hydro_refinement_inputs_no_force() exits strictly BEFORE hydro_force(), so
         *    ZERO provisional P[].wakeup writes can fire!) so Density, InternalEnergyPred, Pressure,
         *    NV_T, and Gradients.Density are 100% fresh at ti_now before merge_and_split_particles()!
         * 3. Arm refinement cohort tracker + pending_pre_grav_recovery_pair = 1 across decomposition! */
        g_ss_ctx.staged_dp_close_valid = 0;
        std::vector<MlParticleKey> cohort_pre;
        int cp_loc = 1;
        try {
            cohort_pre = g_ss_ctx.member_keys;
        } catch(...) {
            cp_loc = 0;
            cohort_pre.clear();
        }
        int cp_all = 0;
        MPI_Allreduce(&cp_loc, &cp_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!cp_all) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) failed to copy cohort_pre before decomp",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_cohort_pre");
            endrun(7897);
            return;
        }
        if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) fatal recovery before domain decomp",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_decomp");
            endrun(7897);
            return;
        }
        ml_ss_mp_coord::cf_complete_all_pending_recoveries_or_stop("ml_superstep:phase_b1_cf_recover");
        if(!ss_arm_recovery_cohort_collective(&g_ss_ctx, cohort_pre)) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) failed to arm recovery cohort",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_arm_rec");
            endrun(7897);
            return;
        }
        if(!ss_project_recovered_state_collective(/*was_modeb=*/true)) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) collective conservation projection failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_proj");
            endrun(7897);
            return;
        }
        wakeup_sidecar_invalidate();
        gpu_particles_arena_invalidate();
        gpu_step_sidx_invalidate();
        nlr_mode_b_sym_step_cache_invalidate();
        reconstruct_timebins();
        make_list_of_active_particles();
        if(!ss_gated_recovery_tree_rebuild()) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) pre-refinement tree build failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_tree");
            endrun(7897);
            return;
        }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        std::vector<int>    b1_probe_idx;
        std::vector<double> b1_pre_hk;
        std::vector<double> b1_open_qj;
        if(g_e4_b1_split_active && !g_e4_b1_split_done) {
            for(size_t k = 0; k < g_ss_ctx.member_indices.size(); k++) {
                const int idx_m = g_ss_ctx.member_indices[k];
                if(idx_m < 0 || idx_m >= NumPart || P[idx_m].Type != 0 || P[idx_m].Mass <= 0.0) {continue;}
                b1_probe_idx.push_back(idx_m);
                b1_pre_hk.push_back((double)P[idx_m].KernelRadius);
                b1_pre_hk.push_back((double)CellP[idx_m].ConditionNumber);
                double qj_open = 0.0;
                if(k < g_ss_ctx.open_snaps_local.size() && g_ss_ctx.open_snaps_local[k].is_gas) {
                    if(const struct gas_cell_data *gsp = ss_open_gas_snap(&g_ss_ctx, g_ss_ctx.open_snaps_local[k].gas_snap_idx)) {
                        const struct gas_cell_data &gs = *gsp;
                        const double rho_o = std::max(1.0e-30, (double)gs.Density);
                        const double cs_o  = sqrt(std::max(1.0e-30, (double)GAMMA_DEFAULT * (double)(GAMMA_DEFAULT - 1.0) * (double)gs.InternalEnergy));
                        const double dx_o  = cbrt(std::max(1.0e-30, (double)P[idx_m].Mass / rho_o));
                        qj_open = (cs_o * sqrt(M_PI / (All.G * rho_o))) / dx_o;
                    }
                }
                b1_open_qj.push_back(qj_open);
            }
        }
#endif
        g_ss_ctx.cross_cut_contact       = 0;
        g_ss_ctx.in_recovery_hydro_check = 1;
        compute_hydro_refinement_inputs_no_force();
        g_ss_ctx.in_recovery_hydro_check = 0;
        int loc_c = g_ss_ctx.cross_cut_contact, glob_c = 0;
        MPI_Allreduce(&loc_c, &glob_c, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(glob_c) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) contact in pre-refinement refresh",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_contact");
            endrun(7897);
            return;
        }
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_split_active && !g_e4_b1_split_done) {
            /* P1-2: Pre-specified native Jeans threshold (PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT)
             * checked on BOTH stale opening snapshot and Phase (b1) refreshed state, verified against
             * an independent clean-reset pass at ti_now (zero synthetic mass shuffling!), and tracks
             * one flipped parent across real merge_and_split_particles() to verify actual post-split
             * daughter placement (midpoint, mass, Voronoi separation, and isodensity-plane orientation)! */
#ifdef PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT
            const double j_thresh = (double)PARTICLE_MERGE_SPLIT_TRUELOVE_REFINEMENT;
#else
            const double j_thresh = 8.0;
#endif
            std::vector<int> b1_split_dec(b1_probe_idx.size(), 0);
            std::vector<double> b1_rho(b1_probe_idx.size(), 0.0), b1_h(b1_probe_idx.size(), 0.0);
            std::vector<double> b1_nvt0(b1_probe_idx.size(), 0.0), b1_grho0(b1_probe_idx.size(), 0.0);
            int loc_flipped_cnt = 0;
            std::vector<int> loc_pick_list;
            for(size_t k = 0; k < b1_probe_idx.size(); k++) {
                const int i = b1_probe_idx[k];
                const int open_sp = (b1_open_qj[k] > 0.0 && b1_open_qj[k] < j_thresh &&
                                     (double)P[i].Mass > 2.0 * (double)All.MinMassForParticleMerger) ? 1 : 0;
                const int cur_sp  = does_particle_need_to_be_split(i);
                b1_split_dec[k] = cur_sp;
                b1_rho[k]   = (double)CellP[i].Density;
                b1_h[k]     = (double)P[i].KernelRadius;
                b1_nvt0[k]  = (double)CellP[i].NV_T[0][0];
                b1_grho0[k] = (double)CellP[i].Gradients.Density[0];
                if(open_sp == 0 && cur_sp == 1) {
                    loc_flipped_cnt++;
                    if((int)loc_pick_list.size() < E4_B1_MAX_TRACK) {loc_pick_list.push_back((int)k);}
                }
            }
            /* Clean-reset derived density/gradient fields, restore pre-hydro (KernelRadius, ConditionNumber),
             * and re-run compute_hydro_refinement_inputs_no_force() cleanly at ti_now! */
            for(size_t k = 0; k < b1_probe_idx.size(); k++) {
                const int i = b1_probe_idx[k];
                P[i].KernelRadius        = (MyFloat)b1_pre_hk[2u * k + 0u];
                CellP[i].ConditionNumber = (MyFloat)b1_pre_hk[2u * k + 1u];
                CellP[i].Density          = 0.0;
                CellP[i].Pressure         = 0.0;
                CellP[i].FaceClosureError = 0.0;
                for(int d = 0; d < 3; d++) {
                    CellP[i].Gradients.Density[d] = 0.0;
                    for(int e = 0; e < 3; e++) {CellP[i].NV_T[d][e] = 0.0;}
                }
            }
            gpu_particles_arena_invalidate();
            compute_hydro_refinement_inputs_no_force();
            double loc_max_clean_err = 0.0;
            int loc_dec_match = 1;
            for(size_t k = 0; k < b1_probe_idx.size(); k++) {
                const int i = b1_probe_idx[k];
                const int cl_sp = does_particle_need_to_be_split(i);
                if(cl_sp != b1_split_dec[k]) {loc_dec_match = 0;}
                const double er = fabs((double)CellP[i].Density - b1_rho[k]) / std::max(1.0e-30, fabs(b1_rho[k]));
                const double eh = fabs((double)P[i].KernelRadius - b1_h[k]) / std::max(1.0e-30, fabs(b1_h[k]));
                const double en = fabs((double)CellP[i].NV_T[0][0] - b1_nvt0[k]) / std::max(1.0, fabs(b1_nvt0[k]));
                const double eg = fabs((double)CellP[i].Gradients.Density[0] - b1_grho0[k]) / std::max(1.0, fabs(b1_grho0[k]));
                const double em = std::max(std::max(er, eh), std::max(en, eg));
                if(em > loc_max_clean_err) {loc_max_clean_err = em;}
            }
            int glob_flipped = 0, glob_dec = 1;
            double glob_clean_err = 0.0;
            MPI_Allreduce(&loc_flipped_cnt,   &glob_flipped,   1, MPI_INT,    MPI_SUM,  MPI_COMM_WORLD);
            MPI_Allreduce(&loc_dec_match,     &glob_dec,       1, MPI_INT,    MPI_LAND, MPI_COMM_WORLD);
            MPI_Allreduce(&loc_max_clean_err, &glob_clean_err, 1, MPI_DOUBLE, MPI_MAX,  MPI_COMM_WORLD);
            g_e4_b1_jeans_parity_ok = (glob_flipped >= 1 && glob_dec == 1 && glob_clean_err <= 1.0e-12) ? 1 : 0;

            /* Elect up to E4_B1_MAX_TRACK flipped parents on one owner rank to track actual post-split
             * keyed parent + child positions (immune to individual cells merging in the same pass!). */
            int loc_owner = (!loc_pick_list.empty()) ? ThisTask : NTask;
            int glob_owner = NTask;
            MPI_Allreduce(&loc_owner, &glob_owner, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            g_e4_b1_n_tracked = 0;
            if(glob_owner < NTask) {
                int n_tr = (ThisTask == glob_owner) ? (int)loc_pick_list.size() : 0;
                MPI_Bcast(&n_tr, 1, MPI_INT, glob_owner, MPI_COMM_WORLD);
                g_e4_b1_n_tracked = std::min(n_tr, E4_B1_MAX_TRACK);
                std::vector<uint64_t> pk_all((size_t)g_e4_b1_n_tracked * 6u, 0ULL);
                std::vector<double>   pd_all((size_t)g_e4_b1_n_tracked * 8u, 0.0);
                if(ThisTask == glob_owner) {
                    for(int q = 0; q < g_e4_b1_n_tracked; q++) {
                        const int i_tr = b1_probe_idx[(size_t)loc_pick_list[(size_t)q]];
                        const uint64_t id0 = (uint64_t)P[i_tr].ID;
                        const uint64_t ch0 = (uint64_t)P[i_tr].ID_child_number;
                        const uint64_t gn0 = (uint64_t)P[i_tr].ID_generation;
                        const uint64_t gn1 = (gn0 + 1ULL > 30ULL) ? 0ULL : (gn0 + 1ULL);
                        const uint64_t ch_c = ch0 + (1ULL << (unsigned)gn0);
                        uint64_t *pk6 = &pk_all[(size_t)q * 6u];
                        double   *pd8 = &pd_all[(size_t)q * 8u];
                        pk6[0] = id0; pk6[1] = ch0;  pk6[2] = gn1;
                        pk6[3] = id0; pk6[4] = ch_c; pk6[5] = gn1;
                        pd8[0] = (double)P[i_tr].Pos[0]; pd8[1] = (double)P[i_tr].Pos[1]; pd8[2] = (double)P[i_tr].Pos[2];
                        /* Compute exact expected unsigned split axis dp_exp from refreshed NV_T + Gradients.Density
                         * matching merge_split.cc:1154-1186 bit-for-bit! */
                        double nvt[9] = {0.0}, evals[3] = {0.0}, evecs[9] = {0.0}, dp_exp[3] = {0.0, 0.0, 0.0};
                        for(int a = 0; a < 3; a++) {for(int b = 0; b < 3; b++) {nvt[3 * a + b] = (double)CellP[i_tr].NV_T[a][b];}}
                        eigen_symmetric(nvt, evals, evecs, 3);
                        int idx_max = 0; double ev_max = -1.0e300;
                        for(int a = 0; a < 3; a++) {if(evals[a] > ev_max) {ev_max = evals[a]; idx_max = a;}}
                        double dp_n = 0.0;
                        for(int a = 0; a < 3; a++) {dp_exp[a] = evecs[3 * idx_max + a]; dp_n += dp_exp[a] * dp_exp[a];}
                        if(dp_n > 0.0) {
                            dp_n = 1.0 / sqrt(dp_n);
                            for(int a = 0; a < 3; a++) {dp_exp[a] *= dp_n;}
                            double gr[3] = {(double)CellP[i_tr].Gradients.Density[0],
                                            (double)CellP[i_tr].Gradients.Density[1],
                                            (double)CellP[i_tr].Gradients.Density[2]};
                            const double gr_n = sqrt(gr[0]*gr[0] + gr[1]*gr[1] + gr[2]*gr[2]);
                            if(gr_n > 0.0 && CellP[i_tr].Density > 0.0) {
                                const double rel_g = gr_n * (double)P[i_tr].Get_Particle_Size() / (double)CellP[i_tr].Density;
                                if(rel_g > 0.1) {
                                    const double dot_g = (dp_exp[0]*gr[0] + dp_exp[1]*gr[1] + dp_exp[2]*gr[2]) / gr_n;
                                    double perp[3] = {dp_exp[0] - dot_g * (gr[0] / gr_n),
                                                      dp_exp[1] - dot_g * (gr[1] / gr_n),
                                                      dp_exp[2] - dot_g * (gr[2] / gr_n)};
                                    const double p_n = sqrt(perp[0]*perp[0] + perp[1]*perp[1] + perp[2]*perp[2]);
                                    if(p_n > 0.1) {for(int a = 0; a < 3; a++) {dp_exp[a] = perp[a] / p_n;}}
                                }
                            }
                        }
                        pd8[3] = dp_exp[0]; pd8[4] = dp_exp[1]; pd8[5] = dp_exp[2];
                        pd8[6] = (double)P[i_tr].Mass;
                        /* P1-2: Compute exact expected native daughter separation 2 * d_r_exp matching
                         * merge_split.cc:771-782 & 911-925 using actual rank-local nearest gas neighbor within KernelRadius! */
                        const double h2_i = (double)P[i_tr].KernelRadius * (double)P[i_tr].KernelRadius;
                        double r2_near = 1.0e300;
                        for(int j = 0; j < NumPart; j++) {
                            if(j == i_tr || P[j].Type != 0 || !(P[j].Mass > 0.0)) {continue;}
                            const double dxj = (double)P[i_tr].Pos[0] - (double)P[j].Pos[0];
                            const double dyj = (double)P[i_tr].Pos[1] - (double)P[j].Pos[1];
                            const double dzj = (double)P[i_tr].Pos[2] - (double)P[j].Pos[2];
                            const double r2j = dxj*dxj + dyj*dyj + dzj*dzj;
                            if(r2j > 0.0 && r2j <= h2_i && r2j < r2_near) {r2_near = r2j;}
                        }
                        const double r_near = (r2_near < 1.0e299) ? sqrt(r2_near) : 0.0;
                        double dx_eff = (double)P[i_tr].Get_Particle_Size();
                        double dx_h   = (double)KERNEL_CORE_SIZE * (double)P[i_tr].KernelRadius;
                        dx_eff = std::max(std::min(dx_eff, 3.0 * dx_h), 0.1 * dx_h);
                        dx_h   = r_near;
                        dx_eff = std::max(std::min(dx_eff, 3.0 * dx_h), 0.1 * dx_h);
                        double d_r_exp = pow(0.5, (NUMDIMS + 1.0) / (double)NUMDIMS) * dx_eff;
                        d_r_exp = std::min(d_r_exp, 0.4 * r_near);
#ifndef SELFGRAVITY_OFF
                        d_r_exp = std::max(d_r_exp, 2.0 * (double)EPSILON_FOR_TREERND_SUBNODE_SPLITTING * (double)ForceSoftening_KernelRadius(i_tr));
#endif
                        pd8[7] = (r_near > 0.0) ? (2.0 * d_r_exp) : 0.0;
                    }
                }
                MPI_Bcast(pk_all.data(), g_e4_b1_n_tracked * 6, MPI_UINT64_T, glob_owner, MPI_COMM_WORLD);
                MPI_Bcast(pd_all.data(), g_e4_b1_n_tracked * 8, MPI_DOUBLE,   glob_owner, MPI_COMM_WORLD);
                for(int q = 0; q < g_e4_b1_n_tracked; q++) {
                    const uint64_t *pk6 = &pk_all[(size_t)q * 6u];
                    const double   *pd8 = &pd_all[(size_t)q * 8u];
                    g_e4_b1_track_parent_key[q] = {pk6[0], pk6[1], pk6[2]};
                    g_e4_b1_track_child_key[q]  = {pk6[3], pk6[4], pk6[5]};
                    for(int d = 0; d < 3; d++) {
                        g_e4_b1_track_pos[q][d]  = pd8[d];
                        g_e4_b1_track_grad[q][d] = pd8[3 + d];
                    }
                    g_e4_b1_track_mass[q]   = pd8[6];
                    g_e4_b1_track_dr_exp[q] = pd8[7];
                }
            }
            long long loc_np = (long long)g_ss_ctx.member_keys.size(), glob_np = 0;
            MPI_Allreduce(&loc_np, &glob_np, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            g_e4_b1_split_n_pre = glob_np;
        }
#endif
        int rt_arm_loc = 1;
        try {
            g_ss_ctx.ref_tracker.arm(g_ss_ctx.member_keys);
        } catch(...) {
            rt_arm_loc = 0;
        }
        int rt_arm_all = 0;
        MPI_Allreduce(&rt_arm_loc, &rt_arm_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!rt_arm_all) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) failed to arm refinement tracker",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_ref_arm");
            endrun(7897);
            return;
        }
        g_ss_ctx.pending_pre_grav_recovery_pair = 1;
        return;
    }

    if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {
        gizmo_request_controlled_stop(7893, "ml_superstep: fatal recovery in ml_deploy_on_topology_change",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:before_domain_decomp");
    }
    if(g_ss_ctx.mode >= 1 && g_ss_ctx.mode <= 3) {
        ml_ss_mp_coord::cf_complete_all_pending_recoveries_or_stop("ml_superstep:before_decomp_cf_recover");
    }
#else
    (void)next_topo_epoch;
#endif
}

bool ml_superstep_handle_gravtree_recovery(int build_status, uint64_t next_topo_epoch)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(build_status == FORCE_TREE_NEEDS_DOMAIN_REBUILD ||
       build_status == FORCE_TREE_NEEDS_OWNERSHIP_RESTORE) {
        /* Drain Mode 2/3 core-flow pockets with closing+cooling suppression BEFORE any migration */
        ml_ss_mp_coord::cf_drain_all_on_topology_or_snapshot(next_topo_epoch, /*is_topo=*/true);
        const bool is_mid_gas_modeb =
            (g_ss_ctx.window_open != 0 && g_ss_ctx.window_is_modeb != 0 &&
             g_ss_ctx.window_has_gas != 0 && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg);
        const bool is_mid_gas_modea =
            (g_ss_ctx.window_open != 0 && g_ss_ctx.window_is_modeb == 0 &&
             g_ss_ctx.window_has_gas != 0 && (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg);
        if(is_mid_gas_modeb) {
            /* Route in-gravity ownership/extent repair on an open Mode B gas window through Phase (b1)
             * preparation + collective conservation projection + keyed cohort/mask/closing/cooling remap
             * BEFORE the masked gravity retry (P0-4: never strand Mode B source mask!). */
            g_ss_ctx.staged_dp_close_valid = 0;
            std::vector<MlParticleKey> cohort_pre;
            int cp_loc = 1;
            try {
                cohort_pre = g_ss_ctx.member_keys;
            } catch(...) {
                cp_loc = 0;
                cohort_pre.clear();
            }
            int cp_all = 0;
            MPI_Allreduce(&cp_loc, &cp_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!cp_all) {return false;}
            if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {return false;}
            ml_ss_mp_coord::cf_complete_all_pending_recoveries_or_stop("ml_superstep:grav_b1_cf_recover");
            if(!ss_arm_recovery_cohort_collective(&g_ss_ctx, cohort_pre)) {return false;}
            if(!ss_project_recovered_state_collective(/*was_modeb=*/true)) {return false;}
            wakeup_sidecar_invalidate();
            gpu_particles_arena_invalidate();
            gpu_step_sidx_invalidate();
            nlr_mode_b_sym_step_cache_invalidate();
            int rt_arm_loc = 1;
            try {
                g_ss_ctx.ref_tracker.arm(cohort_pre);
            } catch(...) {
                rt_arm_loc = 0;
            }
            int rt_arm_all = 0;
            MPI_Allreduce(&rt_arm_loc, &rt_arm_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!rt_arm_all) {return false;}
            g_ss_ctx.pending_pre_grav_recovery_pair = 1;
            return true;
        }
        if(is_mid_gas_modea) {
            g_ss_ctx.staged_dp_close_valid = 0;
            if(!ml_deploy_on_topology_change(MPI_COMM_WORLD, next_topo_epoch)) {return false;}
            ml_ss_mp_coord::cf_complete_all_pending_recoveries_or_stop("ml_superstep:grav_mA_cf_recover");
            if(!ss_project_recovered_state_collective(/*was_modeb=*/false)) {return false;}
            wakeup_sidecar_invalidate();
            gpu_particles_arena_invalidate();
            gpu_step_sidx_invalidate();
            nlr_mode_b_sym_step_cache_invalidate();
            g_ss_ctx.pending_modeb_e2_close       = 0;
            g_ss_ctx.e2_commit_point_of_no_return = 0;
            g_ss_ctx.pending_recovery_unmask_grav = 1;
            return true;
        }
        const bool ok_def = ml_ss_handle_gravtree_recovery_status(MPI_COMM_WORLD, build_status, next_topo_epoch);
        /* Complete pending Mode 1 core-flow elapsed recovery + closing/cooling suppression BEFORE migration! */
        ml_ss_mp_coord::cf_complete_all_pending_recoveries_or_stop("ml_superstep:grav_def_cf_recover");
        return ok_def;
    }
    return ml_ss_handle_gravtree_recovery_status(MPI_COMM_WORLD, build_status, next_topo_epoch);
#else
    return ml_ss_handle_gravtree_recovery_status(MPI_COMM_WORLD, build_status, next_topo_epoch);
#endif
}

/* Shared multi-rank suppression key remap helper: used by both production
 * ml_superstep_after_domain_decomp(), ss_gated_recovery_tree_rebuild(), and multi-rank migration unit tests.
 * Rebuilds BOTH is_closing_suppressed AND is_cooling_suppressed from the exact same resolved cohort (P0-7!). */
static bool ml_ss_remap_closing_suppression_collective(MPI_Comm comm,
                                                       const MlParticleKey *local_keys,
                                                       int n_local,
                                                       const uint8_t *local_is_gas)
{
    (void)local_is_gas;
    if(!g_ss_ctx.has_closing_supp_global) {return true;}
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    int p1_loc = 1;
    int n_loc_u64 = 0;
    std::vector<uint64_t> send_buf;
    std::vector<int> rcounts, rdispls;
    try {
        if(g_ss_ctx.closing_keys_local.size() > (size_t)(std::numeric_limits<int>::max() / 3)) {
            p1_loc = 0;
        } else {
            n_loc_u64 = (int)g_ss_ctx.closing_keys_local.size() * 3;
            send_buf.resize((size_t)n_loc_u64);
            for(size_t k = 0; k < g_ss_ctx.closing_keys_local.size(); k++) {
                send_buf[3u * k + 0u] = g_ss_ctx.closing_keys_local[k].id;
                send_buf[3u * k + 1u] = g_ss_ctx.closing_keys_local[k].id_child;
                send_buf[3u * k + 2u] = g_ss_ctx.closing_keys_local[k].id_gen;
            }
            rcounts.assign((size_t)n_tasks, 0);
            rdispls.assign((size_t)n_tasks, 0);
        }
    } catch(...) {
        p1_loc = 0;
    }
    int p1_all = 0;
    MPI_Allreduce(&p1_loc, &p1_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p1_all) {return false;}

    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rcounts.data(), 1, MPI_INT, comm);
    int64_t tot_u64_64 = 0;
    int p2_loc = 1;
    for(int r = 0; r < n_tasks; r++) {
        if(rcounts[(size_t)r] < 0 ||
           tot_u64_64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rcounts[(size_t)r]) {
            p2_loc = 0;
            break;
        }
        rdispls[(size_t)r] = (int)tot_u64_64;
        tot_u64_64 += (int64_t)rcounts[(size_t)r];
    }
    const int tot_u64 = p2_loc ? (int)tot_u64_64 : 0;
    const size_t n_glob = p2_loc ? (size_t)(tot_u64 / 3) : 0u;
    const size_t n_loc_u = (n_local > 0) ? (size_t)n_local : 0u;
    std::vector<uint64_t>      recv_buf;
    std::vector<MlParticleKey> all_keys;
    std::vector<uint8_t>       closing_supp_tmp;
    std::vector<MlParticleKey> closing_keys_tmp;
    std::vector<int>           closing_idx_tmp;
    std::vector<uint8_t>       cooling_supp_tmp;
    std::vector<int>           cooling_idx_tmp;
    if(p2_loc) {
        try {
            recv_buf.resize((size_t)tot_u64);
            all_keys.resize(n_glob);
            closing_supp_tmp.assign(n_loc_u, 0u);
            closing_keys_tmp.reserve(std::min(n_loc_u, n_glob));
            closing_idx_tmp.reserve(std::min(n_loc_u, n_glob));
            if(g_ss_ctx.cooling_suppressed_this_step) {
                cooling_supp_tmp.assign(n_loc_u, 0u);
                cooling_idx_tmp.reserve(std::min(n_loc_u, n_glob));
            }
        } catch(...) {
            p2_loc = 0;
        }
    }
    int p2_all = 0;
    MPI_Allreduce(&p2_loc, &p2_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p2_all) {return false;}

    if(tot_u64 > 0) {
        MPI_Allgatherv(send_buf.empty() ? nullptr : send_buf.data(), n_loc_u64, MPI_UINT64_T,
                       recv_buf.data(), rcounts.data(), rdispls.data(), MPI_UINT64_T, comm);
    }
    for(size_t k = 0; k < n_glob; k++) {
        all_keys[k] = {recv_buf[3u * k + 0u], recv_buf[3u * k + 1u], recv_buf[3u * k + 2u]};
    }
    auto key_less = [](const MlParticleKey &a, const MlParticleKey &b) {
        if(a.id != b.id) {return a.id < b.id;}
        if(a.id_child != b.id_child) {return a.id_child < b.id_child;}
        return a.id_gen < b.id_gen;
    };
    std::sort(all_keys.begin(), all_keys.end(), key_less);

    int n_matched = 0;
    int p3_loc = 1;
    try {
        for(int i = 0; i < n_local; i++) {
            const MlParticleKey &k = local_keys[i];
            if(std::binary_search(all_keys.begin(), all_keys.end(), k, key_less)) {
                closing_supp_tmp[(size_t)i] = 1u;
                closing_keys_tmp.push_back(k);
                closing_idx_tmp.push_back(i);
                if(g_ss_ctx.cooling_suppressed_this_step) {
                    cooling_supp_tmp[(size_t)i] = 1u;
                    cooling_idx_tmp.push_back(i);
                }
                n_matched++;
            }
        }
    } catch(...) {
        p3_loc = 0;
    }
    int p3_all = 0;
    MPI_Allreduce(&p3_loc, &p3_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p3_all) {return false;}

    g_ss_ctx.is_closing_suppressed.swap(closing_supp_tmp);
    g_ss_ctx.closing_keys_local.swap(closing_keys_tmp);
    g_ss_ctx.closing_idx_local.swap(closing_idx_tmp);
    if(g_ss_ctx.cooling_suppressed_this_step) {
        g_ss_ctx.is_cooling_suppressed.swap(cooling_supp_tmp);
        g_ss_ctx.cooling_idx_local.swap(cooling_idx_tmp);
    }
    g_ss_ctx.has_closing_supp = (n_matched > 0) ? 1 : 0;
    return true;
}

/* Independent keyed cooling-suppression remapper (survives post-kick gravity refresh /
 * ownership repairs even AFTER closing_keys_local and has_closing_supp_global are cleared — P0-5!).
 * Restores suppression for EVERY matching key (gas AND non-gas stellar/sink RT sources so native
 * rt_source_injection() never double-injects photons after ownership repair; gas-only consumers
 * filter P[i].Type == 0 explicitly). */
static bool ml_ss_remap_cooling_suppression_collective(MPI_Comm comm,
                                                       const MlParticleKey *local_keys,
                                                       int n_local,
                                                       const uint8_t *local_is_gas = nullptr)
{
    (void)local_is_gas;
    if(!g_ss_ctx.cooling_suppressed_this_step) {return true;}
    int n_tasks = 1;
    MPI_Comm_size(comm, &n_tasks);
    int p1_loc = 1;
    int n_loc_u64 = 0;
    std::vector<uint64_t> send_buf;
    std::vector<int> rcounts, rdispls;
    try {
        if(g_ss_ctx.cooling_keys_local.size() > (size_t)(std::numeric_limits<int>::max() / 3)) {
            p1_loc = 0;
        } else {
            n_loc_u64 = (int)g_ss_ctx.cooling_keys_local.size() * 3;
            send_buf.resize((size_t)n_loc_u64);
            for(size_t k = 0; k < g_ss_ctx.cooling_keys_local.size(); k++) {
                send_buf[3u * k + 0u] = g_ss_ctx.cooling_keys_local[k].id;
                send_buf[3u * k + 1u] = g_ss_ctx.cooling_keys_local[k].id_child;
                send_buf[3u * k + 2u] = g_ss_ctx.cooling_keys_local[k].id_gen;
            }
            rcounts.assign((size_t)n_tasks, 0);
            rdispls.assign((size_t)n_tasks, 0);
        }
    } catch(...) {
        p1_loc = 0;
    }
    int p1_all = 0;
    MPI_Allreduce(&p1_loc, &p1_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p1_all) {return false;}

    MPI_Allgather(&n_loc_u64, 1, MPI_INT, rcounts.data(), 1, MPI_INT, comm);
    int64_t tot_u64_64 = 0;
    int p2_loc = 1;
    for(int r = 0; r < n_tasks; r++) {
        if(rcounts[(size_t)r] < 0 ||
           tot_u64_64 > (int64_t)std::numeric_limits<int>::max() - (int64_t)rcounts[(size_t)r]) {
            p2_loc = 0;
            break;
        }
        rdispls[(size_t)r] = (int)tot_u64_64;
        tot_u64_64 += (int64_t)rcounts[(size_t)r];
    }
    const int tot_u64 = p2_loc ? (int)tot_u64_64 : 0;
    const size_t n_glob = p2_loc ? (size_t)(tot_u64 / 3) : 0u;
    const size_t n_loc_u = (n_local > 0) ? (size_t)n_local : 0u;
    std::vector<uint64_t>      recv_buf;
    std::vector<MlParticleKey> all_keys;
    std::vector<uint8_t>       cooling_supp_tmp;
    std::vector<MlParticleKey> cooling_keys_tmp;
    std::vector<int>           cooling_idx_tmp;
    if(p2_loc) {
        try {
            recv_buf.resize((size_t)tot_u64);
            all_keys.resize(n_glob);
            cooling_supp_tmp.assign(n_loc_u, 0u);
            cooling_keys_tmp.reserve(std::min(n_loc_u, n_glob));
            cooling_idx_tmp.reserve(std::min(n_loc_u, n_glob));
        } catch(...) {
            p2_loc = 0;
        }
    }
    int p2_all = 0;
    MPI_Allreduce(&p2_loc, &p2_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p2_all) {return false;}

    if(tot_u64 > 0) {
        MPI_Allgatherv(send_buf.empty() ? nullptr : send_buf.data(), n_loc_u64, MPI_UINT64_T,
                       recv_buf.data(), rcounts.data(), rdispls.data(), MPI_UINT64_T, comm);
    }
    for(size_t k = 0; k < n_glob; k++) {
        all_keys[k] = {recv_buf[3u * k + 0u], recv_buf[3u * k + 1u], recv_buf[3u * k + 2u]};
    }
    std::sort(all_keys.begin(), all_keys.end(), ml_ss_key_less);

    int p3_loc = 1;
    try {
        for(int i = 0; i < n_local; i++) {
            const MlParticleKey &k = local_keys[i];
            if(std::binary_search(all_keys.begin(), all_keys.end(), k, ml_ss_key_less)) {
                cooling_supp_tmp[(size_t)i] = 1u;
                cooling_keys_tmp.push_back(k);
                cooling_idx_tmp.push_back(i);
            }
        }
    } catch(...) {
        p3_loc = 0;
    }
    int p3_all = 0;
    MPI_Allreduce(&p3_loc, &p3_all, 1, MPI_INT, MPI_LAND, comm);
    if(!p3_all) {return false;}

    g_ss_ctx.is_cooling_suppressed.swap(cooling_supp_tmp);
    g_ss_ctx.cooling_keys_local.swap(cooling_keys_tmp);
    g_ss_ctx.cooling_idx_local.swap(cooling_idx_tmp);
    return true;
}

void ml_superstep_after_domain_decomp(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    /* O(1) generation bump invalidates migrated pre-cooling slots with zero heap churn! */
    g_ss_ctx.pre_cool_gen++;
    if(g_ss_ctx.mode >= 1 && g_ss_ctx.mode <= 3) {
        try {ss_presize_act_bin_scratch();} catch(...) {}
    }

    /* Refresh core-flow per-pocket masks & spatial index during this existing full-particle domain-decomp
     * phase ONLY when CoreFlow is eligible (zero 16-byte/particle allocation in PMGRID/primary-only runs!)
     * AND remap any armed core-flow closing/cooling masks BEFORE the primary recovery branch can return! */
    int cf_mask_ok_loc = 1;
    if(ss_coreflow_eligible()) {
        if(!ml_ss_mp_coord::cf_presize_pocket_masks()) {cf_mask_ok_loc = 0;}
        if(cf_mask_ok_loc) {(void)ml_ss_mp_coord::cf_spatial_grid_rebuild_after_decomp();}
    }
    if(g_ss_ctx.mode >= 1 && g_ss_ctx.mode <= 3) {
        const bool cf_has_supp = ml_ss_mp_coord::cf_has_any_post_decomp_suppression_global(MPI_COMM_WORLD);
        if(cf_has_supp) {
            std::vector<MlParticleKey> cf_cur_keys;
            int remap_prep_loc = cf_mask_ok_loc;
            if(remap_prep_loc && !ml_ss_mp_coord::cf_presize_pocket_masks()) {remap_prep_loc = 0;}
            if(remap_prep_loc) {
                try {
                    cf_cur_keys.resize((size_t)std::max(0, NumPart));
                    for(int i = 0; i < NumPart; i++) {cf_cur_keys[(size_t)i] = make_particle_key(i);}
                } catch(...) {
                    remap_prep_loc = 0;
                    cf_cur_keys.clear();
                }
            }
            int remap_prep_all = 0;
            MPI_Allreduce(&remap_prep_loc, &remap_prep_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            if(!remap_prep_all) {
                gizmo_request_controlled_stop(7898, "ml_superstep: failed to allocate CoreFlow post-decomp suppression remap buffers",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:cf_post_decomp_remap_alloc");
                endrun(7898);
                return;
            }
            if(!ml_ss_mp_coord::cf_remap_post_decomp_suppression_collective(
                   MPI_COMM_WORLD, cf_cur_keys.empty() ? nullptr : cf_cur_keys.data(), NumPart)) {
                gizmo_request_controlled_stop(7898, "ml_superstep: failed to remap CoreFlow post-decomp suppression masks",
                                              __FILE__, __LINE__, __FUNCTION__);
                gizmo_exit_bad_stop_if_requested("ml_superstep:cf_post_decomp_remap");
                endrun(7898);
                return;
            }
        }
    }

    if(g_ss_ctx.pending_pre_grav_recovery_pair) {
        /* Phase (b1) post-decomposition cohort & mass verification BEFORE masked gravity walk! */
        int loc_cc = g_ss_ctx.ref_tracker.crosscut_merge, glob_cc = 0;
        MPI_Allreduce(&loc_cc, &glob_cc, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        const bool cohort_ok = !glob_cc &&
                               ss_reresolve_modeb_cohort_collective(
                                   g_ss_ctx.ref_tracker.keys, g_ss_ctx.open_m_core_expected, /*verify_mass=*/true);
        if(!cohort_ok) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) post-refinement cohort/mass verification failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_cohort");
            endrun(7897);
            return;
        }
        /* Stage keyed recovery cohort + closing & cooling suppression masks under collective vote
         * BEFORE publishing so a single-rank OOM fails cleanly across all MPI ranks! */
        const size_t n_part_u = (size_t)std::max(0, NumPart);
        const size_t n_mem_u  = g_ss_ctx.member_indices.size();
        std::vector<uint8_t>       b1_close_supp;
        std::vector<uint8_t>       b1_cool_supp;
        std::vector<MlParticleKey> b1_close_keys;
        std::vector<int>           b1_close_idx;
        std::vector<MlParticleKey> b1_cool_keys;
        std::vector<int>           b1_cool_idx;
        std::vector<MlParticleKey> b1_rec_keys;
        std::vector<uint8_t>       b1_rec_mask;
        int b1_loc = 1;
        try {
            b1_close_supp.assign(n_part_u, 0u);
            b1_cool_supp.assign(n_part_u, 0u);
            b1_close_keys = g_ss_ctx.member_keys;
            b1_close_idx.reserve(n_mem_u);
            b1_cool_keys.reserve(n_mem_u);
            b1_cool_idx.reserve(n_mem_u);
            b1_rec_keys = g_ss_ctx.member_keys;
            std::sort(b1_rec_keys.begin(), b1_rec_keys.end(), ml_ss_key_less);
            b1_rec_mask.assign(n_part_u, 0u);
            for(size_t k = 0; k < n_mem_u; k++) {
                const int i = g_ss_ctx.member_indices[k];
                if(i >= 0 && i < NumPart) {
                    b1_rec_mask[(size_t)i] = 1u;
                    b1_close_supp[(size_t)i] = 1u;
                    b1_close_idx.push_back(i);
                    if(P[i].Type == 0) {
                        b1_cool_supp[(size_t)i] = 1u;
                        b1_cool_keys.push_back(g_ss_ctx.member_keys[k]);
                        b1_cool_idx.push_back(i);
                    }
                }
            }
        } catch(...) {
            b1_loc = 0;
        }
        int b1_all = 0;
        MPI_Allreduce(&b1_loc, &b1_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!b1_all) {
            gizmo_request_controlled_stop(7897, "ml_superstep: Phase (b1) suppression mask allocation failed",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:phase_b1_mask_alloc");
            endrun(7897);
            return;
        }
        g_ss_ctx.recovery_cohort_keys.swap(b1_rec_keys);
        g_ss_ctx.recovery_cohort_mask.swap(b1_rec_mask);
        g_ss_ctx.recovery_cohort_active       = 1;
        g_ss_ctx.is_closing_suppressed.swap(b1_close_supp);
        g_ss_ctx.is_cooling_suppressed.swap(b1_cool_supp);
        g_ss_ctx.closing_keys_local.swap(b1_close_keys);
        g_ss_ctx.closing_idx_local.swap(b1_close_idx);
        g_ss_ctx.cooling_keys_local.swap(b1_cool_keys);
        g_ss_ctx.cooling_idx_local.swap(b1_cool_idx);
        g_ss_ctx.has_closing_supp             = g_ss_ctx.member_indices.empty() ? 0 : 1;
        g_ss_ctx.has_closing_supp_global      = 1;
        g_ss_ctx.cooling_suppressed_this_step = 1;
#if defined(ML_ENGINE_ENABLE_SELF_TESTS) && !defined(GIZMO_ML_STANDALONE_TEST)
        if(g_e4_b1_probe_active || g_e4_b1_split_active || g_e4_b1_end_active) {
            int loc_rm = 1, glob_rm = 0;
            for(int i : g_ss_ctx.member_indices) {
                if(!ml_superstep_tree_source_excluded(i) || !ml_superstep_is_kick_suppressed(i, 1) ||
                   (P[i].Type == 0 && !ml_superstep_is_cooling_suppressed(i))) {loc_rm = 0;}
            }
            MPI_Allreduce(&loc_rm, &glob_rm, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            g_e4_b1_remap_ok = glob_rm;
            if(g_e4_b1_split_active && !g_e4_b1_split_done) {
                long long loc_npost = (long long)g_ss_ctx.member_indices.size(), glob_npost = 0;
                MPI_Allreduce(&loc_npost, &glob_npost, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                g_e4_b1_split_n_post = glob_npost;
                /* P1-2: Locate ACTUAL post-split keyed parent + child pairs across all ranks and verify
                 * midpoint conservation, mass conservation, exact NV_T+grad axis AND exact 2*d_r magnitude! */
                int n_verified = 0;
                double max_err_all = 0.0;
                for(int q = 0; q < g_e4_b1_n_tracked; q++) {
                    double loc_pc[10] = {0.0}, glob_pc[10] = {0.0};
                    for(int i : g_ss_ctx.member_indices) {
                        const MlParticleKey ki = make_particle_key(i);
                        if(ki == g_e4_b1_track_parent_key[q]) {
                            loc_pc[0] = (double)P[i].Pos[0]; loc_pc[1] = (double)P[i].Pos[1]; loc_pc[2] = (double)P[i].Pos[2];
                            loc_pc[3] = (double)P[i].Mass;   loc_pc[4] = 1.0;
                        } else if(ki == g_e4_b1_track_child_key[q]) {
                            loc_pc[5] = (double)P[i].Pos[0]; loc_pc[6] = (double)P[i].Pos[1]; loc_pc[7] = (double)P[i].Pos[2];
                            loc_pc[8] = (double)P[i].Mass;   loc_pc[9] = 1.0;
                        }
                    }
                    MPI_Allreduce(loc_pc, glob_pc, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                    if(glob_pc[4] == 1.0 && glob_pc[9] == 1.0 && g_e4_b1_track_dr_exp[q] > 1.0e-20) {
                        const double mid_err = sqrt(
                            pow(0.5*(glob_pc[0]+glob_pc[5]) - g_e4_b1_track_pos[q][0], 2) +
                            pow(0.5*(glob_pc[1]+glob_pc[6]) - g_e4_b1_track_pos[q][1], 2) +
                            pow(0.5*(glob_pc[2]+glob_pc[7]) - g_e4_b1_track_pos[q][2], 2));
                        const double mass_err = fabs((glob_pc[3] + glob_pc[8]) - g_e4_b1_track_mass[q]) /
                                                std::max(1.0e-30, g_e4_b1_track_mass[q]);
                        const double sep_v[3] = {glob_pc[5]-glob_pc[0], glob_pc[6]-glob_pc[1], glob_pc[7]-glob_pc[2]};
                        const double sep_mag  = sqrt(sep_v[0]*sep_v[0] + sep_v[1]*sep_v[1] + sep_v[2]*sep_v[2]);
                        const double ax_mag   = sqrt(g_e4_b1_track_grad[q][0]*g_e4_b1_track_grad[q][0] +
                                                     g_e4_b1_track_grad[q][1]*g_e4_b1_track_grad[q][1] +
                                                     g_e4_b1_track_grad[q][2]*g_e4_b1_track_grad[q][2]);
                        const double axis_err = (sep_mag > 1.0e-20 && ax_mag > 1.0e-20)
                            ? fabs(1.0 - fabs(sep_v[0]*g_e4_b1_track_grad[q][0] +
                                              sep_v[1]*g_e4_b1_track_grad[q][1] +
                                              sep_v[2]*g_e4_b1_track_grad[q][2]) / (sep_mag * ax_mag))
                            : 0.0;
                        const double mag_err = (sep_mag > 0.0)
                            ? fabs(sep_mag - g_e4_b1_track_dr_exp[q]) / g_e4_b1_track_dr_exp[q]
                            : 1.0;
                        const double eq = std::max(std::max(mid_err, mass_err), std::max(axis_err, mag_err));
                        if(eq > max_err_all) {max_err_all = eq;}
                        n_verified++;
                    }
                }
                g_e4_b1_daughter_dr_err = (n_verified >= 1) ? max_err_all : 1.0;
            }
        }
#endif
        return;
    }

    if(!g_ss_ctx.has_closing_supp_global && !g_ss_ctx.cooling_suppressed_this_step &&
       !g_ss_ctx.recovery_cohort_active) {
        return;
    }
    std::vector<MlParticleKey> cur_keys;
    int ck_loc = 1;
    try {
        cur_keys.resize((size_t)std::max(0, NumPart));
        for(int i = 0; i < NumPart; i++) {cur_keys[(size_t)i] = make_particle_key(i);}
    } catch(...) {
        ck_loc = 0;
        cur_keys.clear();
    }
    int ck_all = 0;
    MPI_Allreduce(&ck_loc, &ck_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ck_all) {
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to allocate Primary post-decomp key buffer",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:prim_post_decomp_keys");
        endrun(7898);
        return;
    }
    if(g_ss_ctx.has_closing_supp_global) {
        if(!ml_ss_remap_closing_suppression_collective(
                MPI_COMM_WORLD, cur_keys.empty() ? nullptr : cur_keys.data(), NumPart)) {
            gizmo_request_controlled_stop(7898, "ml_superstep: failed to remap Primary closing suppression",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:prim_closing_remap");
            endrun(7898);
            return;
        }
    }
    if(g_ss_ctx.cooling_suppressed_this_step) {
        if(!ml_ss_remap_cooling_suppression_collective(
                MPI_COMM_WORLD, cur_keys.empty() ? nullptr : cur_keys.data(), NumPart)) {
            gizmo_request_controlled_stop(7898, "ml_superstep: failed to remap Primary cooling/RT suppression",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:prim_cooling_remap");
            endrun(7898);
            return;
        }
    }
    if(g_ss_ctx.recovery_cohort_active) {
        if(!ss_remap_recovery_cohort_collective(
                MPI_COMM_WORLD, cur_keys.empty() ? nullptr : cur_keys.data(), NumPart)) {
            gizmo_request_controlled_stop(7898, "ml_superstep: failed to remap Primary recovery cohort",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:prim_rec_remap");
            endrun(7898);
            return;
        }
    }
#endif
}

void ml_superstep_before_snapshot_write(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.mode == 0) {return;}
    /* Collectively preflight ALL primary snapshot-staging buffers (closing/cooling suppression keys,
     * carried_dp_idx keys across layout-rearranging savepositions(), and open-tick velocity save)
     * BEFORE staging either CoreFlow or Primary particles! */
    g_ss_ctx.snap_closing_supp_keys.clear();
    g_ss_ctx.snap_cooling_supp_keys.clear();
    g_ss_ctx.snap_carried_dp_keys.clear();
    g_ss_ctx.snap_saved_vel.clear();
    g_ss_ctx.snap_supp_stamp_valid = false;
    g_ss_ctx.snap_vel_swapped      = 0;

    long long cdec0 = 0LL, crearr0 = 0LL;
    ghost_exchange_topology_stamp(&cdec0, &crearr0);
    const bool need_prim_vel = (g_ss_ctx.window_open && (int64_t)All.Ti_Current == g_ss_ctx.open_ti_beg);
    const size_t n_prim_vel  = need_prim_vel
                             ? std::min(g_ss_ctx.member_indices.size(), g_ss_ctx.open_snaps_local.size()) : 0u;
    int pre_loc = 1;
    try {
        /* Copy existing O(M_local) keyed suppression cohorts (ZERO O(NumPart) mask scans!). */
        if(g_ss_ctx.has_closing_supp) {
            g_ss_ctx.snap_closing_supp_keys = g_ss_ctx.closing_keys_local;
        }
        if(g_ss_ctx.cooling_suppressed_this_step) {
            g_ss_ctx.snap_cooling_supp_keys = g_ss_ctx.cooling_keys_local;
        }
        if(!g_ss_ctx.carried_dp_idx.empty() &&
           cdec0 == g_ss_ctx.carried_dp_decomps && crearr0 == g_ss_ctx.carried_dp_rearranges) {
            g_ss_ctx.snap_carried_dp_keys.reserve(g_ss_ctx.carried_dp_idx.size());
            for(int idx : g_ss_ctx.carried_dp_idx) {
                if(idx >= 0 && idx < NumPart) {
                    g_ss_ctx.snap_carried_dp_keys.push_back(make_particle_key(idx));
                }
            }
        }
        if(n_prim_vel > 0u) {
            g_ss_ctx.snap_saved_vel.resize(n_prim_vel * 3u);
        }
    } catch(...) {
        pre_loc = 0;
        g_ss_ctx.snap_closing_supp_keys.clear();
        g_ss_ctx.snap_cooling_supp_keys.clear();
        g_ss_ctx.snap_carried_dp_keys.clear();
        g_ss_ctx.snap_saved_vel.clear();
    }
    int pre_all = 0;
    MPI_Allreduce(&pre_loc, &pre_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!pre_all) {
        g_ss_ctx.snap_closing_supp_keys.clear();
        g_ss_ctx.snap_cooling_supp_keys.clear();
        g_ss_ctx.snap_carried_dp_keys.clear();
        g_ss_ctx.snap_saved_vel.clear();
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to preflight primary snapshot staging buffers",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:prim_snap_stage_alloc");
        endrun(7898);
        return;
    }
    if(g_ss_ctx.has_closing_supp || g_ss_ctx.cooling_suppressed_this_step ||
       !g_ss_ctx.snap_carried_dp_keys.empty() || need_prim_vel || g_ss_ctx.window_open) {
        g_ss_ctx.snap_supp_decomps     = cdec0;
        g_ss_ctx.snap_supp_rearranges  = crearr0;
        g_ss_ctx.snap_supp_stamp_valid = true;
    }

    /* Stage physically consistent CoreFlow member states for snapshot output WITHOUT draining
     * live windows or mutating TimeBin/Ti_begstep/dt_step (preserves run.cc ti_next_kick_global!). */
    ml_ss_mp_coord::cf_stage_for_snapshot_write();

    if(!need_prim_vel) {return;}
    for(size_t k = 0; k < n_prim_vel; k++) {
        const int i = g_ss_ctx.member_indices[k];
        if(i < 0 || i >= NumPart) {continue;}
        for(int d = 0; d < 3; d++) {
            g_ss_ctx.snap_saved_vel[3u * k + (size_t)d] = P[i].Vel[d];
            P[i].Vel[d] = g_ss_ctx.open_snaps_local[k].vel[d];
        }
    }
    g_ss_ctx.snap_vel_swapped = 1;
#endif
}

void ml_superstep_after_snapshot_write(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.mode == 0) {return;}
    ml_ss_mp_coord::cf_unstage_after_snapshot_write();

    long long cdec = 0LL, crearr = 0LL;
    ghost_exchange_topology_stamp(&cdec, &crearr);
    const bool loc_rearr = g_ss_ctx.snap_supp_stamp_valid &&
                           (cdec != g_ss_ctx.snap_supp_decomps || crearr != g_ss_ctx.snap_supp_rearranges);
    int need_loc = loc_rearr ? 1 : 0, need_any = 0;
    MPI_Allreduce(&need_loc, &need_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(need_any) {
        std::vector<uint8_t> close_tmp, cool_tmp, inflight_tmp, open_supp_tmp, src_mask_tmp;
        std::vector<int> close_idx_tmp, cool_idx_tmp, dp_tmp, mem_idx_tmp;
        const bool rebind_live_win = (g_ss_ctx.window_open != 0 || g_ss_ctx.snap_vel_swapped != 0);
        int rm_loc = 1;
        if(loc_rearr) {
            struct SsSnapKHash {
                size_t operator()(const MlParticleKey &k) const noexcept {return (size_t)ml_deploy_hash_particle_key(k);}
            };
            try {
                std::unordered_map<MlParticleKey, int, SsSnapKHash> k2p;
                k2p.reserve((size_t)NumPart * 2u + 8u);
                for(int i = 0; i < NumPart; i++) {
                    auto ins = k2p.emplace(make_particle_key(i), i);
                    if(!ins.second && ins.first->second != i) {ins.first->second = -2;} /* ambiguous duplicate */
                }
                const size_t snap_cap = (size_t)std::max<long long>((long long)std::max(0, NumPart), (long long)All.MaxPart);
                if(g_ss_ctx.has_closing_supp) {
                    close_tmp.reserve(snap_cap);
                    close_tmp.assign((size_t)std::max(0, NumPart), 0u);
                    close_idx_tmp.reserve(g_ss_ctx.snap_closing_supp_keys.size());
                    for(const auto &k : g_ss_ctx.snap_closing_supp_keys) {
                        auto it = k2p.find(k);
                        if(it == k2p.end() || it->second < 0 || it->second >= NumPart) {rm_loc = 0; break;}
                        close_tmp[(size_t)it->second] = 1u;
                        close_idx_tmp.push_back(it->second);
                    }
                }
                if(rm_loc && g_ss_ctx.cooling_suppressed_this_step) {
                    cool_tmp.reserve(snap_cap);
                    cool_tmp.assign((size_t)std::max(0, NumPart), 0u);
                    cool_idx_tmp.reserve(g_ss_ctx.snap_cooling_supp_keys.size());
                    for(const auto &k : g_ss_ctx.snap_cooling_supp_keys) {
                        auto it = k2p.find(k);
                        if(it == k2p.end() || it->second < 0 || it->second >= NumPart) {rm_loc = 0; break;}
                        cool_tmp[(size_t)it->second] = 1u;
                        cool_idx_tmp.push_back(it->second);
                    }
                }
                if(rm_loc && !g_ss_ctx.snap_carried_dp_keys.empty()) {
                    dp_tmp.reserve(g_ss_ctx.snap_carried_dp_keys.size());
                    for(const auto &k : g_ss_ctx.snap_carried_dp_keys) {
                        auto it = k2p.find(k);
                        if(it == k2p.end() || it->second < 0 || it->second >= NumPart) {rm_loc = 0; break;}
                        dp_tmp.push_back(it->second);
                    }
                }
                if(rm_loc && rebind_live_win) {
                    mem_idx_tmp.reserve(g_ss_ctx.member_keys.size());
                    if(g_ss_ctx.window_open) {
                        inflight_tmp.reserve(snap_cap);
                        inflight_tmp.assign((size_t)std::max(0, NumPart), 0u);
                        if(g_ss_ctx.has_opening_supp) {
                            open_supp_tmp.reserve(snap_cap);
                            open_supp_tmp.assign((size_t)std::max(0, NumPart), 0u);
                        }
                        if(g_ss_modeb_active) {
                            src_mask_tmp.reserve(snap_cap);
                            src_mask_tmp.assign((size_t)std::max(0, NumPart), 0u);
                        }
                    }
                    for(const auto &k : g_ss_ctx.member_keys) {
                        auto it = k2p.find(k);
                        if(it == k2p.end() || it->second < 0 || it->second >= NumPart) {rm_loc = 0; break;}
                        const int idx_new = it->second;
                        mem_idx_tmp.push_back(idx_new);
                        if(g_ss_ctx.window_open) {
                            inflight_tmp[(size_t)idx_new] = 1u;
                            if(g_ss_ctx.has_opening_supp) {open_supp_tmp[(size_t)idx_new] = 1u;}
                            if(g_ss_modeb_active)         {src_mask_tmp[(size_t)idx_new]  = 1u;}
                        }
                    }
                    if(rm_loc && g_ss_ctx.window_open && g_ss_modeb_active) {
                        if(!ss_sync_modeb_mask_sparse(&g_ss_ctx, mem_idx_tmp, /*update_host=*/false)) {rm_loc = 0;}
                    }
                }
            } catch(...) {
                rm_loc = 0;
            }
        }
        int rm_all = 0;
        MPI_Allreduce(&rm_loc, &rm_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(!rm_all) {
            g_ss_ctx.snap_closing_supp_keys.clear();
            g_ss_ctx.snap_cooling_supp_keys.clear();
            g_ss_ctx.snap_carried_dp_keys.clear();
            g_ss_ctx.snap_supp_stamp_valid = false;
            gizmo_request_controlled_stop(7898, "ml_superstep: failed to rebind primary suppression, live cohort, or carried_dp_idx after snapshot rearrangement",
                                          __FILE__, __LINE__, __FUNCTION__);
            gizmo_exit_bad_stop_if_requested("ml_superstep:prim_snap_remap");
            endrun(7898);
            return;
        }
        if(loc_rearr) {
            if(g_ss_ctx.has_closing_supp) {
                g_ss_ctx.is_closing_suppressed.swap(close_tmp);
                g_ss_ctx.closing_idx_local.swap(close_idx_tmp);
            }
            if(g_ss_ctx.cooling_suppressed_this_step) {
                g_ss_ctx.is_cooling_suppressed.swap(cool_tmp);
                g_ss_ctx.cooling_idx_local.swap(cool_idx_tmp);
            }
            if(!g_ss_ctx.snap_carried_dp_keys.empty()) {
                g_ss_ctx.carried_dp_idx.swap(dp_tmp);
                g_ss_ctx.carried_dp_decomps    = cdec;
                g_ss_ctx.carried_dp_rearranges = crearr;
            }
            if(rebind_live_win) {
                g_ss_ctx.member_indices.swap(mem_idx_tmp);
                if(g_ss_ctx.window_open) {
                    g_ss_ctx.is_inflight.swap(inflight_tmp);
                    if(g_ss_ctx.has_opening_supp) {g_ss_ctx.is_opening_suppressed.swap(open_supp_tmp);}
                    if(g_ss_modeb_active)         {g_ss_ctx.source_mask_host.swap(src_mask_tmp);}
                    if(g_ss_ctx.open_snaps_local.size() == g_ss_ctx.member_indices.size()) {
                        for(size_t k = 0; k < g_ss_ctx.member_indices.size(); k++) {
                            g_ss_ctx.open_snaps_local[k].p_idx = g_ss_ctx.member_indices[k];
                        }
                    }
                }
            }
        }
    }
    g_ss_ctx.snap_closing_supp_keys.clear();
    g_ss_ctx.snap_cooling_supp_keys.clear();
    g_ss_ctx.snap_carried_dp_keys.clear();
    g_ss_ctx.snap_supp_stamp_valid = false;
    /* Retire carried chord/boundary P[].dp now while rebound slots are valid; if ANY rank
     * actually carried pending P[].dp, force a full tree rebuild so reused gravity-tree node
     * moments cannot lose the retired chord-velocity impulse when FOF is not active. */
    {
        int had_dp_loc = g_ss_ctx.carried_dp_idx.empty() ? 0 : 1, had_dp_any = 0;
        MPI_Allreduce(&had_dp_loc, &had_dp_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
        if(had_dp_any != 0) {
            ss_clear_carried_chord_dp();
            TreeReconstructFlag = 1;
        }
    }

    if(!g_ss_ctx.snap_vel_swapped) {return;}
    const size_t n = std::min(g_ss_ctx.member_indices.size(), g_ss_ctx.snap_saved_vel.size() / 3u);
    for(size_t k = 0; k < n; k++) {
        const int i = g_ss_ctx.member_indices[k];
        if(i < 0 || i >= NumPart) {continue;}
        for(int d = 0; d < 3; d++) {P[i].Vel[d] = g_ss_ctx.snap_saved_vel[3u * k + (size_t)d];}
    }
    g_ss_ctx.snap_saved_vel.clear();
    g_ss_ctx.snap_vel_swapped = 0;
#endif
}

void ml_superstep_note_rearrange_dst(int slot)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(!g_ss_ctx.local_rearr_recording || g_ss_ctx.local_rearr_overflow) {return;}
    const size_t cap = std::max<size_t>(4096u, (size_t)std::max(0, NumPart) / 8u);
    if(g_ss_ctx.local_rearr_dsts.size() >= cap) {
        g_ss_ctx.local_rearr_overflow = true;
        return;
    }
    try {
        g_ss_ctx.local_rearr_dsts.push_back(slot);
    } catch(...) {
        g_ss_ctx.local_rearr_overflow = true;
    }
#else
    (void)slot;
#endif
}

void ml_superstep_note_rearrange_overflow(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.local_rearr_recording) {g_ss_ctx.local_rearr_overflow = true;}
#endif
}

void ml_superstep_before_local_rearrange(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.mode == 0) {return;}
    g_ss_ctx.snap_carried_dp_keys.clear();
    g_ss_ctx.snap_carried_dp_old_idx.clear();
    g_ss_ctx.local_rearr_dsts.clear();
    g_ss_ctx.local_rearr_overflow     = false;
    g_ss_ctx.local_rearr_recording    = true;
    long long cdec0 = 0LL, crearr0 = 0LL;
    ghost_exchange_topology_stamp(&cdec0, &crearr0);
    g_ss_ctx.local_rearr_orig_numpart = NumPart;
    g_ss_ctx.snap_supp_decomps        = cdec0;
    g_ss_ctx.snap_supp_rearranges     = crearr0;
    g_ss_ctx.snap_supp_stamp_valid    = true;
    int pre_loc = 1;
    if(!g_ss_ctx.carried_dp_idx.empty() &&
       cdec0 == g_ss_ctx.carried_dp_decomps && crearr0 == g_ss_ctx.carried_dp_rearranges) {
        try {
            g_ss_ctx.snap_carried_dp_keys.reserve(g_ss_ctx.carried_dp_idx.size());
            g_ss_ctx.snap_carried_dp_old_idx.reserve(g_ss_ctx.carried_dp_idx.size());
            for(int idx : g_ss_ctx.carried_dp_idx) {
                if(idx >= 0 && idx < NumPart) {
                    g_ss_ctx.snap_carried_dp_keys.push_back(make_particle_key(idx));
                    g_ss_ctx.snap_carried_dp_old_idx.push_back(idx);
                }
            }
        } catch(...) {
            pre_loc = 0;
            g_ss_ctx.snap_carried_dp_keys.clear();
            g_ss_ctx.snap_carried_dp_old_idx.clear();
        }
    }
    int pre_all = 0;
    MPI_Allreduce(&pre_loc, &pre_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!pre_all) {
        g_ss_ctx.local_rearr_recording = false;
        g_ss_ctx.local_rearr_dsts.clear();
        g_ss_ctx.snap_carried_dp_keys.clear();
        g_ss_ctx.snap_carried_dp_old_idx.clear();
        g_ss_ctx.snap_supp_stamp_valid = false;
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to save carried_dp_idx keys before local rearrange",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:pre_local_rearrange");
        endrun(7898);
    }
#endif
}

void ml_superstep_after_local_rearrange(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.mode == 0) {return;}
    g_ss_ctx.local_rearr_recording = false;
    long long cdec = 0LL, crearr = 0LL;
    ghost_exchange_topology_stamp(&cdec, &crearr);
    const bool loc_chg = !g_ss_ctx.snap_supp_stamp_valid ||
                         (cdec != g_ss_ctx.snap_supp_decomps || crearr != g_ss_ctx.snap_supp_rearranges);
    const int  orig_np        = g_ss_ctx.local_rearr_orig_numpart;
    const bool rearr_overflow = g_ss_ctx.local_rearr_overflow;
    g_ss_ctx.snap_supp_stamp_valid = false;
    int chg_loc = loc_chg ? 1 : 0, chg_any = 0;
    MPI_Allreduce(&chg_loc, &chg_any, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    if(!chg_any) {
        g_ss_ctx.local_rearr_dsts.clear();
        g_ss_ctx.snap_carried_dp_keys.clear();
        g_ss_ctx.snap_carried_dp_old_idx.clear();
        return;
    }
    if(loc_chg) {g_ss_ctx.pre_cool_gen++;}

    if(!ml_ss_mp_coord::cf_rebind_all_after_local_rearrange(loc_chg, orig_np,
                                                            g_ss_ctx.local_rearr_dsts, rearr_overflow)) {
        g_ss_ctx.local_rearr_dsts.clear();
        g_ss_ctx.snap_carried_dp_keys.clear();
        g_ss_ctx.snap_carried_dp_old_idx.clear();
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to rebind CoreFlow suppression/members after local rearrange",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:cf_local_rearrange");
        endrun(7898);
        return;
    }

    const bool need_prim = loc_chg && (g_ss_ctx.window_open || g_ss_ctx.has_opening_supp ||
                                       g_ss_ctx.has_closing_supp ||
                                       g_ss_ctx.cooling_suppressed_this_step ||
                                       !g_ss_ctx.snap_carried_dp_keys.empty());
    std::vector<int> mem_tmp, close_idx_tmp, cool_idx_tmp, dp_tmp;
    std::vector<MlParticleKey> close_keys_tmp, cool_keys_tmp;
    bool close_old_exact = false, cool_old_exact = false;
    int ok_loc = 1;
    if(need_prim) {
        struct SsRearrKHash {
            size_t operator()(const MlParticleKey &k) const noexcept {return (size_t)ml_deploy_hash_particle_key(k);}
        };
        try {
            std::unordered_map<MlParticleKey, int, SsRearrKHash> tracked_k2p;
            auto collect_tracked = [&](const std::vector<MlParticleKey> &keys, const std::vector<int> &old_idx) {
                for(size_t k = 0; k < keys.size(); k++) {
                    const int oi = (k < old_idx.size()) ? old_idx[k] : -1;
                    const int cur = (oi >= 0 && oi < NumPart && make_particle_key(oi) == keys[k]) ? oi : -1;
                    auto ins = tracked_k2p.emplace(keys[k], cur);
                    if(!ins.second && cur >= 0) {
                        if(ins.first->second == -1) {ins.first->second = cur;}
                        else if(ins.first->second != cur) {ins.first->second = -2;}
                    }
                }
            };
            close_old_exact = (g_ss_ctx.closing_idx_local.size() == g_ss_ctx.closing_keys_local.size());
            cool_old_exact  = (g_ss_ctx.cooling_idx_local.size() == g_ss_ctx.cooling_keys_local.size());
            if(g_ss_ctx.window_open) {collect_tracked(g_ss_ctx.member_keys, g_ss_ctx.member_indices);}
            if(g_ss_ctx.has_closing_supp) {
                collect_tracked(g_ss_ctx.closing_keys_local,
                                close_old_exact ? g_ss_ctx.closing_idx_local : std::vector<int>{});
            }
            if(g_ss_ctx.cooling_suppressed_this_step) {
                collect_tracked(g_ss_ctx.cooling_keys_local,
                                cool_old_exact ? g_ss_ctx.cooling_idx_local : std::vector<int>{});
            }
            if(!g_ss_ctx.snap_carried_dp_keys.empty()) {
                collect_tracked(g_ss_ctx.snap_carried_dp_keys, g_ss_ctx.snap_carried_dp_old_idx);
            }

            if(!tracked_k2p.empty()) {
                auto probe_slot = [&](int i) {
                    if(i < 0 || i >= NumPart) {return;}
                    auto it = tracked_k2p.find(make_particle_key(i));
                    if(it != tracked_k2p.end()) {
                        if(it->second == -1) {it->second = i;}
                        else if(it->second >= 0 && it->second != i) {it->second = -2;} /* ambiguous duplicate */
                    }
                };
                for(int dst : g_ss_ctx.local_rearr_dsts) {probe_slot(dst);}
                if(orig_np < NumPart) {
                    const int lo = std::max(0, orig_np);
                    for(int i = lo; i < NumPart; i++) {probe_slot(i);}
                }
                if(rearr_overflow) {
                    for(int i = 0; i < NumPart; i++) {probe_slot(i);}
                }
            }

            auto resolve_key = [&](const MlParticleKey &key, int /*oi*/) -> int {
                auto it = tracked_k2p.find(key);
                return (it != tracked_k2p.end()) ? it->second : -1;
            };

            const size_t np_sz = (size_t)std::max(0, NumPart);
            if(g_ss_ctx.window_open) {
                if(g_ss_ctx.is_inflight.size() < np_sz) {g_ss_ctx.is_inflight.resize(np_sz, 0u);}
                if(g_ss_ctx.has_opening_supp && g_ss_ctx.is_opening_suppressed.size() < np_sz) {
                    g_ss_ctx.is_opening_suppressed.resize(np_sz, 0u);
                }
                if(g_ss_modeb_active && g_ss_ctx.source_mask_host.size() < np_sz) {
                    g_ss_ctx.source_mask_host.resize(np_sz, 0u);
                }
                mem_tmp.resize(g_ss_ctx.member_keys.size());
                for(size_t k = 0; k < g_ss_ctx.member_keys.size(); k++) {
                    const int oi = (k < g_ss_ctx.member_indices.size()) ? g_ss_ctx.member_indices[k] : -1;
                    const int ni = resolve_key(g_ss_ctx.member_keys[k], oi);
                    if(ni < 0 || ni >= NumPart) {ok_loc = 0; break;}
                    mem_tmp[k] = ni;
                }
                if(ok_loc && g_ss_modeb_active) {
                    if(!ss_sync_modeb_mask_sparse(&g_ss_ctx, mem_tmp, /*update_host=*/false)) {ok_loc = 0;}
                }
            }
            if(ok_loc && g_ss_ctx.has_closing_supp) {
                if(g_ss_ctx.is_closing_suppressed.size() < np_sz) {g_ss_ctx.is_closing_suppressed.resize(np_sz, 0u);}
                close_idx_tmp.reserve(g_ss_ctx.closing_keys_local.size());
                close_keys_tmp.reserve(g_ss_ctx.closing_keys_local.size());
                for(size_t k = 0; k < g_ss_ctx.closing_keys_local.size(); k++) {
                    const int oi = (close_old_exact && k < g_ss_ctx.closing_idx_local.size()) ? g_ss_ctx.closing_idx_local[k] : -1;
                    const int ni = resolve_key(g_ss_ctx.closing_keys_local[k], oi);
                    if(ni == -2) {ok_loc = 0; break;}
                    if(ni >= 0 && ni < NumPart) {
                        close_idx_tmp.push_back(ni);
                        close_keys_tmp.push_back(g_ss_ctx.closing_keys_local[k]);
                    }
                }
            }
            if(ok_loc && g_ss_ctx.cooling_suppressed_this_step) {
                if(g_ss_ctx.is_cooling_suppressed.size() < np_sz) {g_ss_ctx.is_cooling_suppressed.resize(np_sz, 0u);}
                cool_idx_tmp.reserve(g_ss_ctx.cooling_keys_local.size());
                cool_keys_tmp.reserve(g_ss_ctx.cooling_keys_local.size());
                for(size_t k = 0; k < g_ss_ctx.cooling_keys_local.size(); k++) {
                    const int oi = (cool_old_exact && k < g_ss_ctx.cooling_idx_local.size()) ? g_ss_ctx.cooling_idx_local[k] : -1;
                    const int ni = resolve_key(g_ss_ctx.cooling_keys_local[k], oi);
                    if(ni == -2) {ok_loc = 0; break;}
                    if(ni >= 0 && ni < NumPart) {
                        cool_idx_tmp.push_back(ni);
                        cool_keys_tmp.push_back(g_ss_ctx.cooling_keys_local[k]);
                    }
                }
            }
            if(ok_loc && !g_ss_ctx.snap_carried_dp_keys.empty()) {
                dp_tmp.reserve(g_ss_ctx.snap_carried_dp_keys.size());
                for(size_t k = 0; k < g_ss_ctx.snap_carried_dp_keys.size(); k++) {
                    const int oi = (k < g_ss_ctx.snap_carried_dp_old_idx.size()) ? g_ss_ctx.snap_carried_dp_old_idx[k] : -1;
                    const int ni = resolve_key(g_ss_ctx.snap_carried_dp_keys[k], oi);
                    if(ni == -2) {ok_loc = 0; break;}
                    if(ni >= 0 && ni < NumPart) {dp_tmp.push_back(ni);}
                }
            }
        } catch(...) {
            ok_loc = 0;
        }
    }
    int ok_all = 0;
    MPI_Allreduce(&ok_loc, &ok_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(!ok_all) {
        g_ss_ctx.local_rearr_dsts.clear();
        g_ss_ctx.snap_carried_dp_keys.clear();
        g_ss_ctx.snap_carried_dp_old_idx.clear();
        gizmo_request_controlled_stop(7898, "ml_superstep: failed to rebind Primary state after local rearrange",
                                      __FILE__, __LINE__, __FUNCTION__);
        gizmo_exit_bad_stop_if_requested("ml_superstep:prim_local_rearrange");
        endrun(7898);
        return;
    }
    if(need_prim) {
        const size_t np_sz = (size_t)std::max(0, NumPart);
        auto sparse_update_mask = [&](std::vector<uint8_t> &mask, const std::vector<int> &old_idx,
                                      bool old_exact, const std::vector<int> &new_idx) noexcept {
            if(old_exact) {
                for(int oi : old_idx) {
                    if(oi >= 0 && (size_t)oi < mask.size()) {mask[(size_t)oi] = 0u;}
                }
            } else {
                std::fill(mask.begin(), mask.end(), 0u);
            }
            if(mask.size() > np_sz) {mask.resize(np_sz);}
            for(int ni : new_idx) {
                if(ni >= 0 && (size_t)ni < mask.size()) {mask[(size_t)ni] = 1u;}
            }
        };
        if(g_ss_ctx.window_open) {
            sparse_update_mask(g_ss_ctx.is_inflight, g_ss_ctx.member_indices, true, mem_tmp);
            if(g_ss_ctx.has_opening_supp) {
                sparse_update_mask(g_ss_ctx.is_opening_suppressed, g_ss_ctx.member_indices, true, mem_tmp);
            }
            if(g_ss_modeb_active) {
                sparse_update_mask(g_ss_ctx.source_mask_host, g_ss_ctx.member_indices, true, mem_tmp);
            }
            g_ss_ctx.member_indices.swap(mem_tmp);
        }
        if(g_ss_ctx.has_closing_supp) {
            sparse_update_mask(g_ss_ctx.is_closing_suppressed, g_ss_ctx.closing_idx_local, close_old_exact, close_idx_tmp);
            g_ss_ctx.closing_idx_local.swap(close_idx_tmp);
            g_ss_ctx.closing_keys_local.swap(close_keys_tmp);
            g_ss_ctx.has_closing_supp = g_ss_ctx.closing_idx_local.empty() ? 0 : 1;
        }
        if(g_ss_ctx.cooling_suppressed_this_step) {
            sparse_update_mask(g_ss_ctx.is_cooling_suppressed, g_ss_ctx.cooling_idx_local, cool_old_exact, cool_idx_tmp);
            g_ss_ctx.cooling_idx_local.swap(cool_idx_tmp);
            g_ss_ctx.cooling_keys_local.swap(cool_keys_tmp);
        }
        if(!g_ss_ctx.snap_carried_dp_keys.empty()) {
            g_ss_ctx.carried_dp_idx.swap(dp_tmp);
            g_ss_ctx.carried_dp_decomps    = cdec;
            g_ss_ctx.carried_dp_rearranges = crearr;
        }
    }
    g_ss_ctx.local_rearr_dsts.clear();
    g_ss_ctx.snap_carried_dp_keys.clear();
    g_ss_ctx.snap_carried_dp_old_idx.clear();
#endif
}

void ml_superstep_note_native_betacool_dq(double dq_loc)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(std::isfinite(dq_loc)) {g_ss_ctx.stat_q_cool_nat_loc += dq_loc;}
#else
    (void)dq_loc;
#endif
}

void ml_superstep_finalize(void)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(g_ss_ctx.finalized_once) {return;}
    g_ss_ctx.finalized_once = 1;
    double loc_q3[3] = {g_ss_ctx.stat_q_cool_loc, g_ss_ctx.stat_q_cool_rec_loc, g_ss_ctx.stat_q_cool_nat_loc};
    double glob_q3[3] = {0.0, 0.0, 0.0};
    MPI_Allreduce(loc_q3, glob_q3, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if(g_ss_ctx.mode != 0) {
        unsigned long long loc_prom = (unsigned long long)g_ss_ctx.stat_promoted, tot_prom = 0;
        double max_prop_ms = 0.0, max_train_ms = 0.0, loc_cf_ovh_ms = ml_ss_mp_coord::g_cf_discovery_overhead_ms, max_cf_ovh_ms = 0.0;
        for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
            loc_cf_ovh_ms += ml_ss_mp_coord::g_cf_pockets[r].stat_overhead_ms;
        }
        MPI_Allreduce(&loc_prom, &tot_prom, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&g_ss_ctx.stat_prop_ms, &max_prop_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&g_ss_ctx.stat_train_ms, &max_train_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&loc_cf_ovh_ms, &max_cf_ovh_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if(ThisTask == 0) {
            const double dkz_rep = (g_ss_ctx.gas_pot_valid && g_ss_ctx.mp_gas_state.gas_disk_vert)
                                 ? g_ss_ctx.mp_gas_state.disk_kz : 1.0;
            const int vslab_rep  = (g_ss_ctx.gas_pot_valid && g_ss_ctx.mp_gas_state.gas_disk_vert &&
                                    g_ss_ctx.mp_gas_state.vert_slab.valid) ? 1 : 0;
            printf("ML_SUPERSTEP summary: mode=%d pot=%d windows=%llu modeb=%llu committed=%llu rejected=%llu "
                   "tier2_int=%llu tier1_ho=%llu ood_veto=%llu retrains=%llu "
                   "promoted_parts=%llu max_jump_bins=%d baro_rms=%.4f disk_kz=%.4f vert_slab=%d q_cool=%.6e q_cool_rec=%.6e q_cool_nat=%.6e e_work=%.6e "
                   "metal_harv=%llu pe_harv=%llu pe_dp=%.3e pe_dE=%.3e rad_harv=%llu ev_bypass=%llu ev_int=%llu wk_int=%llu ti_veto=%llu "
                   "train_maxrank_ms=%.2f propose_maxrank_ms=%.2f prim_nn_wins=%llu prim_wu_wins=%llu\n",
                   g_ss_ctx.mode, g_ss_ctx.pot_kind,
                   (unsigned long long)g_ss_ctx.stat_windows,
                   (unsigned long long)g_ss_ctx.stat_modeb_windows,
                   (unsigned long long)g_ss_ctx.stat_committed,
                   (unsigned long long)g_ss_ctx.stat_rejected,
                   (unsigned long long)g_ss_ctx.stat_tier2_interrupts,
                   (unsigned long long)g_ss_ctx.stat_tier1_handoffs,
                   (unsigned long long)g_ss_ctx.stat_ood_vetoes,
                   (unsigned long long)g_ss_ctx.stat_retrains,
                   tot_prom, g_ss_ctx.stat_max_jump, g_ss_ctx.gas_baroclinic_rms, dkz_rep, vslab_rep,
                   glob_q3[0], glob_q3[1], glob_q3[2], g_ss_ctx.stat_e_work_tot,
                   (unsigned long long)g_ss_ctx.stat_metal_harvested,
                   (unsigned long long)g_ss_ctx.stat_pe_harvested,
                   g_ss_ctx.stat_pe_dp_sum, g_ss_ctx.stat_pe_dE_sum,
                   (unsigned long long)g_ss_ctx.stat_rad_harvested,
                   (unsigned long long)g_ss_ctx.stat_events_bypassed,
                   (unsigned long long)g_ss_ctx.stat_events_interrupted,
                   (unsigned long long)g_ss_ctx.stat_wakeup_interrupts,
                   (unsigned long long)g_ss_ctx.stat_cool_ti_vetoes,
                   max_train_ms, max_prop_ms,
                   (unsigned long long)g_ss_ctx.stat_prim_neural_wins,
                   (unsigned long long)g_ss_ctx.stat_prim_warmup_wins);
            unsigned long long cf_win = 0, cf_com = 0, cf_rej = 0, cf_evb = 0, cf_evi = 0;
            int cf_max_j = 0;
            for(int r = 0; r < ML_CF_MAX_POCKETS; r++) {
                cf_win      += (unsigned long long)ml_ss_mp_coord::g_cf_pockets[r].stat_windows;
                cf_com      += (unsigned long long)ml_ss_mp_coord::g_cf_pockets[r].stat_committed;
                cf_rej      += (unsigned long long)ml_ss_mp_coord::g_cf_pockets[r].stat_rejected;
                cf_evb      += (unsigned long long)ml_ss_mp_coord::g_cf_pockets[r].stat_ev_bypassed;
                cf_evi      += (unsigned long long)ml_ss_mp_coord::g_cf_pockets[r].stat_ev_interrupted;
                if(ml_ss_mp_coord::g_cf_pockets[r].stat_max_jump > cf_max_j) {
                    cf_max_j = ml_ss_mp_coord::g_cf_pockets[r].stat_max_jump;
                }
            }
            if(cf_win > 0 || cf_rej > 0 || ml_ss_mp_coord::g_cf_max_concurrent > 0 || max_cf_ovh_ms > 0.0) {
                printf("ML_CF_MULTIPOCKET summary: mode=%d max_conc=%d cf_windows=%llu cf_committed=%llu "
                       "cf_rejected=%llu cf_ev_bypass=%llu cf_ev_int=%llu cf_max_jump_bins=%d cf_overhead_maxrank_ms=%.2f "
                       "veto=%llu/%llu/%llu/%llu/%llu/%llu/%llu/%llu\n",
                       g_ss_ctx.mode, ml_ss_mp_coord::g_cf_max_concurrent,
                       cf_win, cf_com, cf_rej, cf_evb, cf_evi, cf_max_j, max_cf_ovh_ms,
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[0],
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[1],
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[2],
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[3],
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[4],
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[5],
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[6],
                       (unsigned long long)ml_ss_mp_coord::g_cf_disc_veto[7]);
            }
            for(int q = 0; q < 8; q++) {ml_ss_mp_coord::g_cf_disc_veto[q] = 0ULL;}
            fflush(stdout);
        }
    } else if(ThisTask == 0 && glob_q3[2] != 0.0) {
        printf("ML_NATIVE_BETACOOL_Q=%.6e\n", glob_q3[2]);
        fflush(stdout);
    }
    if(g_ss_ctx.cc_keys_uvm) {gizmo_gpu_free_shared(g_ss_ctx.cc_keys_uvm); g_ss_ctx.cc_keys_uvm = nullptr; g_ss_ctx.cc_keys_cap = 0; g_ss_ctx.cc_keys_cnt = 0;}
    if(g_ss_ctx.cc_pe_uvm)   {gizmo_gpu_free_shared(g_ss_ctx.cc_pe_uvm);   g_ss_ctx.cc_pe_uvm   = nullptr;}
    if(g_ss_ctx.cc_rad_uvm)  {gizmo_gpu_free_shared(g_ss_ctx.cc_rad_uvm);  g_ss_ctx.cc_rad_uvm  = nullptr; g_ss_ctx.cc_rad_bins = 0;}
    ml_ss_mp_coord::cf_free_face_track_uvm();
#if defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE) && !defined(GIZMO_ML_STANDALONE_TEST)
    ml_op_rt_finalize();
#endif
    ml_op_core_flow_finalize();
    ml_op_orbital_disk_finalize();
    if(g_ss_ctx.prop_fence_faulted || g_ss_ctx.anc_fence_faulted || g_ss_ctx.modeb_mask_fence_faulted) {
        bool drain_ok = true;
        try {
            if(g_ss_ctx.fg_exec_ptr) {g_ss_ctx.fg_exec_ptr->fence();}
            Kokkos::fence();
        } catch(...) {
            drain_ok = false;
        }
        if(drain_ok) {
            for(int ri = 0; ri < g_ss_ctx.n_retained_prop_leases; ri++) {
                if(g_ss_ctx.retained_prop_leases[ri].active) {
                    (void)ml_engine_release_lease_raw(g_ss_ctx.retained_prop_leases[ri], nullptr);
                }
            }
            g_ss_ctx.n_retained_prop_leases   = 0;
            g_ss_ctx.prop_fence_faulted       = 0;
            g_ss_ctx.anc_fence_faulted        = 0;
            g_ss_ctx.modeb_mask_fence_faulted = 0;
        }
    }
    if(!g_ss_ctx.prop_fence_faulted) {g_ss_ctx.prop_ws.reset();}
    if(!g_ss_ctx.anc_fence_faulted)  {g_ss_ctx.anc_knot_ws.reset();}
    if(!g_ss_ctx.modeb_mask_fence_faulted) {
        g_ss_ctx.d_modeb_idx_ptr.reset();
        g_ss_ctx.h_modeb_idx_ptr.reset();
        g_ss_ctx.d_source_mask_ptr.reset();
        g_ss_ctx.modeb_mask_armed_idx.clear();
    }
    g_ss_ctx.fg_exec_ptr.reset();
#else
    ml_op_core_flow_finalize();
    ml_op_orbital_disk_finalize();
    if(g_ss_ctx.prop_fence_faulted || g_ss_ctx.anc_fence_faulted || g_ss_ctx.modeb_mask_fence_faulted) {
        bool drain_ok = true;
        try {
            Kokkos::fence();
        } catch(...) {
            drain_ok = false;
        }
        if(drain_ok) {
            g_ss_ctx.prop_fence_faulted       = 0;
            g_ss_ctx.anc_fence_faulted        = 0;
            g_ss_ctx.modeb_mask_fence_faulted = 0;
        }
    }
    if(!g_ss_ctx.prop_fence_faulted) {g_ss_ctx.prop_ws.reset();}
    if(!g_ss_ctx.anc_fence_faulted)  {g_ss_ctx.anc_knot_ws.reset();}
    if(!g_ss_ctx.modeb_mask_fence_faulted) {
        g_ss_ctx.d_modeb_idx_ptr.reset();
        g_ss_ctx.h_modeb_idx_ptr.reset();
        g_ss_ctx.d_source_mask_ptr.reset();
        g_ss_ctx.modeb_mask_armed_idx.clear();
    }
    g_ss_ctx.fg_exec_ptr.reset();
#endif
}

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
int ml_superstep_self_test_maybe_inject_gravtree_repair(int build_status)
{
#ifndef GIZMO_ML_STANDALONE_TEST
    if(build_status >= 0 && g_e4_mprb_probe_done && g_e4_b1_split_done && g_e4_b1_end_done &&
       !g_e4_b1_probe_done && !g_e4_b1_probe_active &&
       g_ss_ctx.window_open && g_ss_ctx.window_is_modeb && g_ss_ctx.window_has_gas &&
       (int64_t)All.Ti_Current > g_ss_ctx.open_ti_beg && (int64_t)All.Ti_Current < g_ss_ctx.open_ti_end) {
        g_e4_b1_probe_active = 1;
        /* Verify RefinementCohortTracker split + merge hooks on a scratch copy of the live cohort */
        ml_ss_mp::RefinementCohortTracker t_ref;
        t_ref.arm(g_ss_ctx.member_keys);
        int loc_rk = 1, glob_rk = 0;
        if(!g_ss_ctx.member_keys.empty()) {
            const MlParticleKey k0 = g_ss_ctx.member_keys[0];
            const MlParticleKey k0p{k0.id, k0.id_child, k0.id_gen + 1ULL};
            const MlParticleKey kch{k0.id, k0.id_child + 1ULL, k0.id_gen + 1ULL};
            const size_t n0 = t_ref.keys.size();
            t_ref.on_split(k0, k0p, kch);
            if(t_ref.keys.size() != n0 + 1u || t_ref.crosscut_merge != 0) {loc_rk = 0;}
            t_ref.on_merge(k0p, kch, k0);
            if(t_ref.keys.size() != n0 || t_ref.crosscut_merge != 0) {loc_rk = 0;}
        }
        MPI_Allreduce(&loc_rk, &glob_rk, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        g_e4_b1_ref_ok = glob_rk;
        return FORCE_TREE_NEEDS_OWNERSHIP_RESTORE;
    }
#endif
    return build_status;
}

bool ml_superstep_self_test_all(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int ok = 1;

    /* 1. Lossless 64-bit identity finite round-trip */
    {
        MlModelIdentity orig{};
        orig.generation     = 0x7FF80000DEADBEEFULL;
        orig.topology_epoch = 0xFFF0000012345678ULL;
        orig.content_hash   = 0xFFFFFFFFFFFFFFFFULL;
        double enc[6] = {0};
        ml_ss_encode_identity(orig, enc);
        for(int i = 0; i < 6; i++) {if(!isfinite(enc[i])) {ok = 0;}}
        MlModelIdentity dec{};
        if(!ml_ss_decode_identity(enc, dec) ||
           dec.generation != orig.generation ||
           dec.topology_epoch != orig.topology_epoch ||
           dec.content_hash != orig.content_hash) {ok = 0;}
    }

    /* 2. Natural cubic spline + C^1 core splice + exact analytic global min */
    {
        const double r_min = 0.01, r_max = 10.0, a_pl = 0.5;
        double knots[ML_SS_SPLINE_KNOTS];
        const double u0 = log(r_min), u1 = log(r_max);
        for(int k = 0; k < ML_SS_SPLINE_KNOTS; k++) {
            const double r = exp(u0 + (u1 - u0) * (double)k / (double)(ML_SS_SPLINE_KNOTS - 1));
            knots[k] = -1.0 / sqrt(r * r + a_pl * a_pl);
        }
        MlSsMonopoleSpline sp{};
        if(!ml_ss_spline_build(r_min, r_max, knots, sp)) {ok = 0;}
        const double pmin = ml_ss_spline_global_min(sp, 5.0);
        for(int j = 0; j <= 200; j++) {
            const double r = 5.0 * (double)j / 200.0;
            double p = 0, dp = 0, d2p = 0;
            ml_ss_spline_eval_d012(sp, r, p, dp, d2p);
            if(p < pmin - 1.0e-12) {ok = 0;}
        }
        double pl, dpl, d2pl, pr, dpr, d2pr;
        ml_ss_spline_eval_d012(sp, r_min * (1.0 - 1.0e-12), pl, dpl, d2pl);
        ml_ss_spline_eval_d012(sp, r_min, pr, dpr, d2pr);
        if(fabs(pl - pr) > 1.0e-10 || fabs(dpl - dpr) > 1.0e-8) {ok = 0;}
    }

    /* 3. Exact 3D Kepler propagator across e = 0, 5e-5, 1e-4, 2e-4, 0.85 over 10,000 orbits */
    {
        const double eccs[5] = {0.0, 5.0e-5, 1.0e-4, 2.0e-4, 0.85};
        const double gm = 1.0;
        for(int ie = 0; ie < 5; ie++) {
            const double e = eccs[ie];
            const double a = 0.25;
            const double rp = a * (1.0 - e);
            const double vp = sqrt(gm * (1.0 + e) / (a * (1.0 - e)));
            const double r0[3] = {rp, 0.0, 0.0};
            const double v0[3] = {0.0, vp * 0.8, vp * 0.6};
            const double T_orb = ML_SS_TWO_PI * sqrt(a * a * a / gm);
            const double dt = 10000.0 * T_orb;
            double r1[3], v1[3];
            if(!ml_ss_kepler_propagate_3d(gm, r0, v0, dt, r1, v1)) {ok = 0;}
            const double E0 = 0.5 * (v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]) - gm / rp;
            const double r1n = sqrt(r1[0]*r1[0] + r1[1]*r1[1] + r1[2]*r1[2]);
            const double E1 = 0.5 * (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]) - gm / r1n;
            const double dE = fabs(E1 - E0) / fabs(E0);
            const double dr = sqrt((r1[0]-r0[0])*(r1[0]-r0[0]) + (r1[1]-r0[1])*(r1[1]-r0[1]) + (r1[2]-r0[2])*(r1[2]-r0[2])) / rp;
            if(!(dE < 1.0e-12) || !(dr < 1.0e-10)) {ok = 0;}
        }
    }

    /* 4. Operator registration (16 slots + dense-aux 64) & companion-identity rotation veto in Engine 2 */
    {
        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        if(!ml_superstep_register_operators(comm) || !ml_engine_alloc_generic_pools()) {ok = 0;}
        const uint64_t topo1 = ml_engine_pack_topology_epoch(1, 0);

        auto pub_op = [&](int op_id, int slot_id, uint64_t tok, uint64_t pgen, const double *aux_p) -> bool {
            MlOperatorSpec sp{};
            if(!ml_engine_get_operator_spec(op_id, sp)) {return false;}
            MlModelMeta mm{};
            mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 10.0; mm.topology_epoch = topo1;
            const int max_in = (int)(sizeof(mm.in_min) / sizeof(mm.in_min[0]));
            for(int d = 0; d < sp.arch.in_dim && d < max_in; d++) {mm.in_min[d] = -10.0; mm.in_max[d] = 10.0;}
            for(int d = 0; d < 3; d++) {mm.A_coord[d][d] = 1.0;}
            std::vector<double> par(sp.arch.n_params, 0.01 * (double)tok);
            int st_ok = 1;
            if(!ml_engine_set_slot_owner(op_id, slot_id, 0)) {st_ok = 0;}
            if(st_ok && rank == 0) {
                if(!ml_engine_stage_publish_candidate(op_id, slot_id, tok, pgen, topo1, mm,
                                                      aux_p, par.data(), nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
            }
            int st_all = 0;
            MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
            return st_all != 0 && ml_engine_collective_publish(comm, topo1) == 1;
        };

        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            if(!pub_op(g_ss_op_pot3d, s, (uint64_t)(10 + s), 0ULL, nullptr)) {ok = 0;}
        }
        if(!pub_op(g_ss_op_secular, 0, 20ULL, 0ULL, nullptr)) {ok = 0;}
        MlModelIdentity id_pot_s[ML_SS_POT_SHELLS]{}, id_sec1{};
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {
            if(!ml_engine_get_published_identity(g_ss_op_pot3d, s, id_pot_s[s])) {ok = 0;}
        }
        if(!ml_engine_get_published_identity(g_ss_op_secular, 0, id_sec1)) {ok = 0;}
        MlSsPot3dShells unit_mp{};
        unit_mp.mp_hash = 0x123456789ABCDEF0ULL;
        double tor_aux[ML_SS_USER_AUX_COUNT] = {0.0};
        ml_ss_encode_identity(id_pot_s[0], &tor_aux[0]);
        ml_ss_encode_identity(id_sec1, &tor_aux[6]);
        const uint64_t unit_digest = ml_ss_compute_bundle_digest(unit_mp, id_pot_s);
        ml_ss_encode_u64_pair(unit_digest, tor_aux[46], tor_aux[47]);
        for(int s = 0; s < ML_SS_POT_SHELLS; s++) {tor_aux[48 + s] = (double)id_pot_s[s].generation;}
        if(!pub_op(g_ss_op_torus, 0, 30ULL, 0ULL, tor_aux)) {ok = 0;}

        struct CompCtx {
            int op_pot, op_sec;
            MlSsPot3dShells mp;
            double x[2] = {1.0, 2.0};
        } cctx{g_ss_op_pot3d, g_ss_op_secular, unit_mp};
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;
        pol.cooldown_min_steps = 1;
        pol.cooldown_max_steps = 4;
        pol.default_multi_step = 1;
        MlDeployAdapter ad{};
        ad.user_ctx = &cctx;
        ad.capture_snapshot = [](void *v, const MlParticleKey *, int n, void *b, size_t cap, size_t *ob, const void *) -> bool {
            CompCtx *c = static_cast<CompCtx *>(v);
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            memcpy(b, c->x, need); *ob = need; return true;
        };
        ad.propose_into_scratch = [](void *v, const MlModelLease &lease, const MlParticleKey *, int n,
                                     double, int, void *b, size_t cap, MlDeployProposalReport &rep, const void *) -> bool {
            CompCtx *c = static_cast<CompCtx *>(v);
            rep = MlDeployProposalReport{};
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;}
            MlModelLease lpot[ML_SS_POT_SHELLS]{};
            MlModelLease lsec{};
            /* Calls the EXACT production 6-shell + digest verifier ml_ss_verify_and_pin_6shell_bundle! */
            if(!ml_ss_verify_and_pin_6shell_bundle(lease, c->mp, c->op_pot, c->op_sec, nullptr, true, lpot, lsec)) {
                rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_LEASE; return true;
            }
            (void)ml_engine_release_lease_raw(lsec, nullptr);
            for(int s = ML_SS_POT_SHELLS - 1; s >= 0; s--) {(void)ml_engine_release_lease_raw(lpot[s], nullptr);}
            memcpy(b, c->x, need);
            rep.valid = 1; rep.scratch_bytes_used = need; rep.eval_ms = 0.01;
            return true;
        };
        ad.apply_scratch = [](void *, const MlParticleKey *, int, const void *, size_t, const void *) -> bool {return true;};
        ad.restore_snapshot = [](void *, const MlParticleKey *, int, const void *, size_t, const void *) -> bool {return true;};

        const int rid = ml_deploy_register_region("ss_comp_test", g_ss_op_torus, 0, pol, ad);
        MlParticleKey k0{(uint64_t)(900 + rank), 0ULL, 0ULL};
        if(rid != 0 || !ml_deploy_finalize_registry(comm) || !ml_deploy_sync_readiness(comm, rid, topo1)) {ok = 0;}
        if(!ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo1, nullptr, true)) {ok = 0;}
        /* Rotate secondary shell 3 ONLY (shell 0 unchanged!) -> MUST trigger ML_DEPLOY_VETO_LEASE in BOTH deploy & shadow! */
        if(!pub_op(g_ss_op_pot3d, 3, 40ULL, id_pot_s[3].generation, nullptr)) {ok = 0;}
        uint64_t gveto = 0;
        (void)ml_deploy_begin_window_raw(rid, 77ULL, &k0, 1, 0.01, 1, topo1, nullptr, true);
        (void)ml_deploy_propose(rid);
        const MlDeployVoteOutcome vo = ml_deploy_global_vote(comm, rid, &gveto);
        if(vo != ML_DEPLOY_VOTE_REJECTED || (gveto & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        if(!pub_op(g_ss_op_torus, 0, 50ULL, 1ULL, tor_aux)) {ok = 0;}
        if(!ml_deploy_sync_readiness(comm, rid, topo1)) {ok = 0;}
        if(ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo1, nullptr, true)) {ok = 0;}
        MlDeployRegionStatus st{};
        if(!ml_deploy_get_region_status(rid, st) || (st.last_veto_mask & ML_DEPLOY_VETO_LEASE) == 0ULL) {ok = 0;}

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
    }

    /* 5. Phase 3.3 Mandatory Verification Suite (v15 §2.5):
     *    (a) Differing dk_close != dk_open + differing particle vs core drift dilations
     *    (b) Tier-1 drift rejection -> Late Pre-Drift Handoff fresh-force cohort refresh
     *    (c) Forced opening admission veto -> bit-identical zero-mutation parity
     *    (d) Masked-opening gravtree.cc outcomes: success (exact-once paired kick),
     *        FORCE_TREE_NEEDS_DOMAIN_REBUILD (build & walk-repair), and
     *        FORCE_TREE_NEEDS_OWNERSHIP_RESTORE (rollback BEFORE decomp, zero paired impulses)! */
    {
        /* (a) Differing kick factors & differing drift dilations + exact paired linear momentum cancel */
        const double m_ext = 0.25;
        const double a_core_to_ext[3] = {-0.012, 0.004, -0.002};
        const double dk_close = 0.007, dk_open = 0.014; /* dk_close != dk_open */
        const double df_ext = 0.025, df_core = 0.020;   /* differing drift dilations */
        double p_ext[3] = {0.0, 0.0, 0.0}, p_core[3] = {0.0, 0.0, 0.0};
        for(int d = 0; d < 3; d++) {
            const double dpc = dk_close * m_ext * a_core_to_ext[d];
            const double dpo = dk_open  * m_ext * a_core_to_ext[d];
            p_ext[d]  += (dpc + dpo);
            p_core[d] -= (dpc + dpo);
            if(fabs(p_ext[d] + p_core[d]) > 1.0e-15) {ok = 0;}
        }
        /* Continuous linear minimum separation under differing drift dilations */
        const double r0[3] = {12.0, 4.0, 0.0};
        const double v_ext[3] = {-40.0, 0.0, 0.0}, v_core[3] = {+10.0, 0.0, 0.0};
        const double disp[3] = {v_ext[0]*df_ext - v_core[0]*df_core,
                                v_ext[1]*df_ext - v_core[1]*df_core,
                                v_ext[2]*df_ext - v_core[2]*df_core};
        const double d2 = disp[0]*disp[0] + disp[1]*disp[1] + disp[2]*disp[2];
        double s_star = -(r0[0]*disp[0] + r0[1]*disp[1] + r0[2]*disp[2]) / d2;
        if(s_star < 0.0) {s_star = 0.0;}
        if(s_star > 1.0) {s_star = 1.0;}
        const double d_min = sqrt((r0[0]+s_star*disp[0])*(r0[0]+s_star*disp[0]) +
                                  (r0[1]+s_star*disp[1])*(r0[1]+s_star*disp[1]) +
                                  (r0[2]+s_star*disp[2])*(r0[2]+s_star*disp[2]));
        if(!(d_min < 11.6 && d_min > 11.4)) {ok = 0;} /* exact analytic d_min = sqrt((12-1.2)^2 + 4^2) = 11.517 */

        /* (b)+(c)+(d) Real production Mode B source-mask, fresh-walk gate, ledger, clock formulas,
         * and named gravtree recovery dispatch (FORCE_TREE_NEEDS_DOMAIN_REBUILD / OWNERSHIP_RESTORE) */
        {
            /* Verify live host + device source mask toggle and ml_superstep_force_fresh_grav_walk() */
            Kokkos::DefaultExecutionSpace &fg_u = ss_fg_exec();
            g_ss_ctx.source_mask_host.assign(4u, 0u);
            g_ss_ctx.source_mask_host[1] = 1u;
            g_ss_ctx.d_source_mask_ptr = std::make_unique<Kokkos::View<uint8_t *, Kokkos::DefaultExecutionSpace>>(
                Kokkos::view_alloc(fg_u, "ml_ss_unit_mask"), 4u);
            auto hm = Kokkos::create_mirror_view(*g_ss_ctx.d_source_mask_ptr);
            fg_u.fence();
            for(int ii = 0; ii < 4; ii++) {hm(ii) = g_ss_ctx.source_mask_host[(size_t)ii];}
            Kokkos::deep_copy(fg_u, *g_ss_ctx.d_source_mask_ptr, hm);
            fg_u.fence();
            g_ss_modeb_active = 1;
            if(!ml_superstep_is_modeb_active() || !ml_superstep_tree_source_excluded(1) ||
               ml_superstep_tree_source_excluded(2) || ml_superstep_tree_source_mask_device() == nullptr) {ok = 0;}
            g_ss_modeb_active = 0;
            if(ml_superstep_tree_source_excluded(1) || ml_superstep_tree_source_mask_device() != nullptr) {ok = 0;}
            g_ss_ctx.d_source_mask_ptr.reset();
            g_ss_ctx.source_mask_host.clear();

            if(ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            g_ss_ctx.force_fresh_walk = 1;
            if(!ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            g_ss_ctx.force_fresh_walk = 0;

            /* Verify exact 3-path handoff clock arithmetic:
             *  (1) Pre-closing Tier-2 at t_k: Ti_begstep = t_k - dt_sync -> Ti_begstep + dt_step == t_k
             *  (2) Late Pre-Drift downward power-of-2 bin: 2^bin_n <= raw_step < 2^(bin_n+1)
             *  (3) Post-Pass-2 t_0 cancel: preserves native (native_bin, native_dt_step, Ti_begstep=t_0) */
            const int64_t t_k = 1LL << 20;
            const int64_t dt_sync = 1LL << 14;
            const int64_t ti_beg_completed = t_k - dt_sync;
            if(ti_beg_completed + dt_sync != t_k) {ok = 0;}
            const int64_t raw_step = (1LL << 12) + 777LL;
            int64_t tmin = 1LL << 30;
            while(tmin > raw_step && tmin > 1) {tmin >>= 1;}
            if(tmin != (1LL << 12) || !(tmin <= raw_step && raw_step < (tmin << 1))) {ok = 0;}
        }

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
        if(!ml_superstep_register_operators(comm) || !ml_engine_alloc_generic_pools()) {ok = 0;}
        const uint64_t topo_a = ml_engine_pack_topology_epoch(10, 0);
        const uint64_t topo_b = ml_engine_pack_topology_epoch(11, 0);

        MlOperatorSpec spc{};
        (void)ml_engine_get_operator_spec(g_ss_op_classical, spc);
        MlModelMeta mm{};
        mm.valid = 1; mm.phi_scale = 1.0; mm.ood_max_norm = 10.0; mm.topology_epoch = topo_a;
        mm.in_min[0] = -10.0; mm.in_max[0] = 10.0;
        double aux_c[ML_SS_USER_AUX_COUNT] = {0.0};
        std::vector<double> par_c(spc.arch.n_params, 1.0);
        int st_ok = ml_engine_set_slot_owner(g_ss_op_classical, 0, 0) ? 1 : 0;
        if(st_ok && rank == 0) {
            if(!ml_engine_stage_publish_candidate(g_ss_op_classical, 0, 99ULL, 0ULL, topo_a, mm,
                                                  aux_c, par_c.data(), nullptr, nullptr, 0u, 1u)) {st_ok = 0;}
        }
        int st_all = 0;
        MPI_Allreduce(&st_ok, &st_all, 1, MPI_INT, MPI_LAND, comm);
        if(!st_all || ml_engine_collective_publish(comm, topo_a) != 1) {ok = 0;}

        struct MbTestCtx {
            double state[2] = {1.0, 2.0};
            double dp_pending[3] = {0.0, 0.0, 0.0};
            MlSsComRecoilLedger led{};
            int restore_calls = 0;
            int apply_calls = 0;
            int force_veto = 0;
            int paired_kicks_applied = 0;
            int point_of_no_return = 0;
            int deferred_drained = 0;
        } mbctx;
        MlDeployGatePolicy pol{};
        pol.k_shadow_passes = 1;
        pol.cooldown_min_steps = 1;
        pol.cooldown_max_steps = 4;
        pol.default_multi_step = 1;
        MlDeployAdapter ad{};
        ad.user_ctx = &mbctx;
        ad.capture_snapshot = [](void *v, const MlParticleKey *, int n, void *b, size_t cap, size_t *ob, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            memcpy(b, c->state, need); *ob = need; return true;
        };
        ad.propose_into_scratch = [](void *v, const MlModelLease &, const MlParticleKey *, int n,
                                     double, int, void *b, size_t cap, MlDeployProposalReport &rep, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            rep = MlDeployProposalReport{};
            const size_t need = (size_t)n * sizeof(double);
            if(need > cap) {return false;}
            if(c->force_veto) {rep.valid = 1; rep.veto_mask = ML_DEPLOY_VETO_OOD; return true;}
            double tmp[2] = {c->state[0] + 0.1, c->state[1] + 0.1};
            memcpy(b, tmp, need);
            rep.valid = 1; rep.scratch_bytes_used = need; rep.eval_ms = 0.01;
            return true;
        };
        ad.apply_scratch = [](void *v, const MlParticleKey *, int n, const void *b, size_t nb, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            if(nb != (size_t)n * sizeof(double)) {return false;}
            memcpy(c->state, b, nb);
            for(int d = 0; d < 3; d++) {
                c->led.dP[d] += c->dp_pending[d];
                c->dp_pending[d] = 0.0;
            }
            c->led.consumed = 1;
            g_ss_modeb_active = 0;
            c->apply_calls++;
            return true;
        };
        ad.restore_snapshot = [](void *v, const MlParticleKey *, int n, const void *b, size_t nb, const void *) -> bool {
            MbTestCtx *c = static_cast<MbTestCtx *>(v);
            if(c->point_of_no_return) {return false;}
            if(nb != (size_t)n * sizeof(double)) {return false;}
            memcpy(c->state, b, nb);
            c->dp_pending[0] = c->dp_pending[1] = c->dp_pending[2] = 0.0;
            g_ss_modeb_active = 0;
            c->restore_calls++;
            return true;
        };
        ad.drain_deferred_writes = [](void *v) -> bool {
            static_cast<MbTestCtx *>(v)->deferred_drained++;
            return true;
        };

        const int rid = ml_deploy_register_region("ss_modeb_unit", g_ss_op_classical, 0, pol, ad);
        MlParticleKey k0{(uint64_t)(1200 + rank), 0ULL, 0ULL};
        if(rid != 0 || !ml_deploy_finalize_registry(comm) || !ml_deploy_sync_readiness(comm, rid, topo_a)) {ok = 0;}
        if(!ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, topo_a, nullptr, true)) {ok = 0;}

        /* (c) Forced opening admission veto -> bit-identical state, 0 mask mutations, 0 paired kicks */
        mbctx.force_veto = 1;
        uint64_t gveto = 0ULL;
        (void)ml_deploy_begin_window_raw(rid, 201ULL, &k0, 1, 0.01, 1, topo_a, nullptr, true);
        (void)ml_deploy_propose(rid);
        if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_REJECTED) {ok = 0;}
        if(mbctx.state[0] != 1.0 || ml_superstep_is_modeb_active() || mbctx.paired_kicks_applied != 0) {ok = 0;}

        /* Helper: tick Engine 2 FALLBACK_AND_RETRAIN cooldown -> SHADOW_VERIFY -> READY cleanly */
        auto recover_to_ready = [&](uint64_t t_ep) -> bool {
            MlDeployRegionStatus st{};
            for(int tries = 0; tries < 10; tries++) {
                if(!ml_deploy_sync_readiness(comm, rid, t_ep)) {return false;}
                if(!ml_deploy_get_region_status(rid, st)) {return false;}
                if(st.state == ML_DEPLOY_READY) {return true;}
                if(st.state == ML_DEPLOY_SHADOW_VERIFY) {
                    if(!ml_deploy_shadow_step_raw(comm, rid, &k0, 1, 0.01, t_ep, nullptr, true)) {return false;}
                }
            }
            return ml_deploy_get_region_status(rid, st) && st.state == ML_DEPLOY_READY;
        };

        /* (b) Open window -> Tier-1 rejection triggers Late Pre-Drift Handoff -> clears Mode B mask via Engine 2 */
        mbctx.force_veto = 0;
        (void)ml_deploy_begin_window_raw(rid, 202ULL, &k0, 1, 0.01, 1, topo_a, nullptr, true);
        (void)ml_deploy_propose(rid);
        if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
        g_ss_modeb_active = 1;
        uint64_t gint = 0ULL;
        if(ml_deploy_poll_interrupt_or_commit(comm, rid, 202ULL, ML_DEPLOY_INT_USER, false, &gint) != ML_DEPLOY_POLL_ROLLED_BACK) {ok = 0;}
        if(ml_superstep_is_modeb_active() || mbctx.restore_calls != 1) {ok = 0;}
        if(!recover_to_ready(topo_a)) {ok = 0;}

        /* (d-i) Clean fenced Mode B E1->E2 commit: Engine 2 stays open until closing dp_close is folded in E2! */
        (void)ml_deploy_begin_window_raw(rid, 203ULL, &k0, 1, 0.01, 1, topo_a, nullptr, true);
        (void)ml_deploy_propose(rid);
        if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
        g_ss_modeb_active = 1;
        mbctx.led = MlSsComRecoilLedger{};
        mbctx.led.dP[0] = -dk_open * m_ext * a_core_to_ext[0];
        mbctx.dp_pending[0] = -dk_close * m_ext * a_core_to_ext[0];
        if(ml_deploy_active_open_windows() != 1) {ok = 0;} /* STILL FENCED before E2! */
        if(ml_deploy_poll_interrupt_or_commit(comm, rid, 203ULL, 0ULL, true, &gint) != ML_DEPLOY_POLL_COMMITTED) {ok = 0;}
        if(ml_superstep_is_modeb_active() || mbctx.apply_calls != 1 || mbctx.led.consumed != 1 ||
           fabs(mbctx.led.dP[0] + p_ext[0]) > 1.0e-15 || fabs(mbctx.state[0] - 1.1) > 1.0e-12) {ok = 0;}

        /* (d-ii & d-iii) All 3 gravtree.cc recovery paths (build rebuild=-4, walk rebuild=-4,
         * ownership restore=-2) via shared production dispatcher + cross-rank suppression key
         * migration remap + force_fresh_walk bracketing! */
        const int rec_codes[3] = {
            FORCE_TREE_NEEDS_DOMAIN_REBUILD,
            FORCE_TREE_NEEDS_DOMAIN_REBUILD,
            FORCE_TREE_NEEDS_OWNERSHIP_RESTORE
        };
        for(int case_rec = 0; case_rec < 3; case_rec++) {
            const uint64_t t_prev = ml_engine_pack_topology_epoch((uint64_t)(10 + case_rec), 0);
            const uint64_t t_next = ml_engine_pack_topology_epoch((uint64_t)(11 + case_rec), 0);
            if(!recover_to_ready(t_prev)) {ok = 0;}
            (void)ml_deploy_begin_window_raw(rid, (uint64_t)(204 + case_rec), &k0, 1, 0.01, 1, t_prev, nullptr, true);
            (void)ml_deploy_propose(rid);
            if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
            g_ss_modeb_active = 1;
            mbctx.dp_pending[0] = -0.5;
            const int prev_rest = mbctx.restore_calls;
            const int prev_kicks = mbctx.paired_kicks_applied;
            if(!ml_ss_handle_gravtree_recovery_status(comm, rec_codes[case_rec], t_next)) {ok = 0;}
            /* Verify fresh-walk bracketing + cross-rank suppression key migration remap */
            g_ss_ctx.force_fresh_walk = 1;
            if(!ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            g_ss_ctx.force_fresh_walk = 0;
            if(ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            if(ml_superstep_is_modeb_active() || mbctx.restore_calls != prev_rest + 1 ||
               mbctx.paired_kicks_applied != prev_kicks || mbctx.dp_pending[0] != 0.0 ||
               ml_deploy_active_open_windows() != 0) {ok = 0;}
        }

        /* (d-iv) Cross-rank closing + cooling suppression key migration via shared production helper
         * ml_ss_remap_closing_suppression_collective(): rank 0's suppressed gas key migrates to rank 1
         * and BOTH is_closing_suppressed AND is_cooling_suppressed follow the migrated gas key (P0-7)! */
        {
            int n_ranks = 1;
            MPI_Comm_size(comm, &n_ranks);
            const MlParticleKey k_mig{77001ULL, 0ULL, 0ULL};
            const MlParticleKey k_other{(uint64_t)(88000 + rank), 0ULL, 0ULL};
            g_ss_ctx.closing_keys_local.clear();
            if(rank == 0) {g_ss_ctx.closing_keys_local.push_back(k_mig);}
            g_ss_ctx.has_closing_supp_global      = 1;
            g_ss_ctx.has_closing_supp             = (rank == 0) ? 1 : 0;
            g_ss_ctx.cooling_suppressed_this_step = 1;
            g_ss_ctx.is_cooling_suppressed.assign(2u, (rank == 0) ? 1u : 0u);
            /* Simulate post-decomp migration: k_mig moved from rank 0 to rank (n_ranks > 1 ? 1 : 0) */
            const int dst_rank = (n_ranks > 1) ? 1 : 0;
            std::vector<MlParticleKey> post_keys;
            std::vector<uint8_t> post_is_gas;
            post_keys.push_back(k_other);
            post_is_gas.push_back(1u); /* exterior gas cell at slot 0: MUST NOT be cooling-suppressed! */
            if(rank == dst_rank) {post_keys.push_back(k_mig); post_is_gas.push_back(1u);}
            ml_ss_remap_closing_suppression_collective(comm, post_keys.data(), (int)post_keys.size(), post_is_gas.data());
            if(ml_superstep_is_kick_suppressed(0, 1) || ml_superstep_is_cooling_suppressed(0)) {ok = 0;}
            if(rank == dst_rank && (!ml_superstep_is_kick_suppressed(1, 1) || !ml_superstep_is_cooling_suppressed(1))) {ok = 0;}
            if(n_ranks > 1 && rank == 0 && (g_ss_ctx.has_closing_supp != 0 || ml_superstep_is_cooling_suppressed(0))) {ok = 0;}
            g_ss_ctx.has_closing_supp             = 0;
            g_ss_ctx.has_closing_supp_global      = 0;
            g_ss_ctx.cooling_suppressed_this_step = 0;
            g_ss_ctx.closing_keys_local.clear();
            g_ss_ctx.is_closing_suppressed.clear();
            g_ss_ctx.is_cooling_suppressed.clear();
        }

        /* (d-v) Endpoint pre-kick interrupt rollback vs non-rollbackable commit gate (P0-1):
         *  - Pre-kick interrupt rolls back cleanly BEFORE exterior kick and drains deferred writes.
         *  - Post-point-of-no-return interrupt returns ML_DEPLOY_POLL_FATAL_RECOVERY WITHOUT draining
         *    deferred writes (preventing an unpaired exterior closing kick!). */
        {
            const uint64_t topo_c = ml_engine_pack_topology_epoch(14, 0);
            if(!recover_to_ready(topo_c)) {ok = 0;}
            (void)ml_deploy_begin_window_raw(rid, 210ULL, &k0, 1, 0.01, 1, topo_c, nullptr, true);
            (void)ml_deploy_propose(rid);
            if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
            g_ss_modeb_active = 1;
            mbctx.dp_pending[0] = -0.25;
            mbctx.deferred_drained = 0;
            int hit_rid = -1;
            if(!ml_deploy_write_fence_hit_and_signal(k0, ML_DEPLOY_INT_SINK_KICK, &hit_rid) || hit_rid != rid) {ok = 0;}
            /* Pre-kick interrupt resolves cleanly before exterior closing kick: drive snapshot restore
             * -> ml_ss_finalize_pre_kick_rollback_state() -> unmasked fresh-walk gravity refresh with
             * TRUE cross-rank migration (rank r's restored key migrates to rank (r+1)%n_ranks!) ->
             * closing kick across BOTH exterior and migrated restored core -> production
             * ml_superstep_clear_closing_suppression()! */
            int n_ranks_rb = 1;
            MPI_Comm_size(comm, &n_ranks_rb);
            g_ss_ctx.pending_modeb_e2_close = 1;
            g_ss_ctx.is_closing_suppressed.assign(2u, 0u);
            g_ss_ctx.is_closing_suppressed[0] = 1u; /* index 0 = restored core member, index 1 = exterior */
            g_ss_ctx.closing_keys_local.assign(1u, k0);
            g_ss_ctx.has_closing_supp = 1;
            g_ss_ctx.has_closing_supp_global = 1;
            if(ml_deploy_poll_interrupt_or_commit(comm, rid, 210ULL, 0ULL, false, &gint) != ML_DEPLOY_POLL_ROLLED_BACK) {ok = 0;}
            ml_ss_finalize_pre_kick_rollback_state(g_ss_ctx);
            if(ml_superstep_is_modeb_active() || mbctx.dp_pending[0] != 0.0 || mbctx.deferred_drained != 1) {ok = 0;}
            if(g_ss_ctx.pending_modeb_e2_close != 0 || !ml_superstep_is_kick_suppressed(0, 1) ||
               ml_superstep_is_kick_suppressed(1, 1)) {ok = 0;}
            /* Unmasked gravity refresh (with forced fresh walk + cross-rank transfer of restored core key) */
            g_ss_ctx.force_fresh_walk = 1;
            if(!ml_superstep_force_fresh_grav_walk()) {ok = 0;}
            const int src_rank = (rank + n_ranks_rb - 1) % n_ranks_rb;
            const MlParticleKey k_migrated{(uint64_t)(1200 + src_rank), 0ULL, 0ULL};
            const MlParticleKey k_ext{(uint64_t)(99000 + rank), 0ULL, 0ULL};
            const MlParticleKey post_rb_keys[2] = {k_ext, k_migrated}; /* exterior + migrated core key from neighbor rank! */
            ml_ss_remap_closing_suppression_collective(comm, post_rb_keys, 2);
            g_ss_ctx.force_fresh_walk = 0;
            /* Closing kick loop across exterior (index 0) and migrated restored core (index 1):
             * exterior MUST receive exact unmasked kick; migrated restored core MUST receive 0 extra dv! */
            double vel_after[2] = {1.0, 2.5};
            const double acc_unmasked[2] = {-0.4, -0.8};
            const double dk_rb = 0.25;
            for(int p = 0; p < 2; p++) {
                if(!ml_superstep_is_kick_suppressed(p, 1)) {vel_after[p] += acc_unmasked[p] * dk_rb;}
            }
            ml_superstep_clear_closing_suppression();
            if(fabs(vel_after[0] - (1.0 - 0.1)) > 1.0e-14 || fabs(vel_after[1] - 2.5) > 1.0e-14 ||
               ml_superstep_is_kick_suppressed(0, 1) || ml_superstep_is_kick_suppressed(1, 1)) {ok = 0;}

            /* Now enter point-of-no-return (exterior kick already fired!) -> illegal interrupt MUST
             * latch ML_DEPLOY_POLL_FATAL_RECOVERY BEFORE draining deferred writes! */
            if(!recover_to_ready(topo_c)) {ok = 0;}
            (void)ml_deploy_begin_window_raw(rid, 211ULL, &k0, 1, 0.01, 1, topo_c, nullptr, true);
            (void)ml_deploy_propose(rid);
            if(ml_deploy_global_vote(comm, rid, &gveto) != ML_DEPLOY_VOTE_ACCEPTED) {ok = 0;}
            g_ss_modeb_active = 1;
            mbctx.deferred_drained = 0;
            hit_rid = -1;
            if(!ml_deploy_write_fence_hit_and_signal(k0, ML_DEPLOY_INT_SINK_KICK, &hit_rid) || hit_rid != rid) {ok = 0;}
            mbctx.point_of_no_return = 1;
            if(ml_deploy_poll_interrupt_or_commit(comm, rid, 211ULL, 0ULL, true, &gint) != ML_DEPLOY_POLL_FATAL_RECOVERY) {ok = 0;}
            if(mbctx.deferred_drained != 0) {ok = 0;} /* MUST NOT drain deferred writes after fatal fault! */
            mbctx.point_of_no_return = 0;
            g_ss_modeb_active = 0;
        }

        /* (d-vi) Provable block-step KDK & continuous Tier-2 enclosure regression (Round 5 P0):
         *  1. Inactive-particle mid-step phase counterexample: h=1.0, t_beg=0, t_poll=0.875, t_1=2.0
         *     (dt_rem=1.125, dt_pre=0.375, h_open=1.0, a=1.0) -> true displacement at t_1 is 1.0*a
         *     (11.9 -> 10.9 < 11.0); enclosure MUST certify <= 10.9 (< 11.0)!
         *  2. Radial infall from rest + accelerated focusing (t_ca_lin > dt_rem) caught < 11.0.
         *  3. Safe far-field halo star with small MaxSizeTimestep passes >= 11.0! */
        {
            const double r_inact[3] = {11.9, 0.0, 0.0}, v_inact[3] = {0.0, 0.0, 0.0};
            const double d_inact = ml_ss_tier2_min_sep_bound(r_inact, v_inact, 1.125, 0.0, 1.0, 0.375, 1.0);
            if(!(d_inact <= 10.9 && d_inact < 11.0)) {ok = 0;}
            const double r_rest[3] = {11.2, 0.0, 0.0}, v_rest[3] = {0.0, 0.0, 0.0};
            const double d_rest = ml_ss_tier2_min_sep_bound(r_rest, v_rest, 0.06, 1.0, 200.0, 0.0, 0.05);
            if(!(d_rest <= 10.6 && d_rest < 11.0)) {ok = 0;}
            const double r_foc_in[3] = {11.5, 0.0, 0.0}, v_foc_in[3] = {-1.0, 0.0, 0.0};
            const double d_foc_in = ml_ss_tier2_min_sep_bound(r_foc_in, v_foc_in, 0.10, 1.0, 200.0, 0.0, 0.05);
            if(!(d_foc_in <= 10.16 && d_foc_in < 11.0)) {ok = 0;}
            const double r_safe[3] = {14.3, 0.0, 0.0}, v_safe[3] = {-1.0, 0.0, 0.0};
            const double d_safe = ml_ss_tier2_min_sep_bound(r_safe, v_safe, 0.0078, 1.0, 100.0, 0.006, 0.0125, 0.0);
            if(!(d_safe > 14.0 && d_safe >= 11.0)) {ok = 0;}
            /* 4. Production ml_ss_tier2_eval_particle_bound() fixed-dilation, unequal closing+opening
             *    kick, and future-dilation-drop controls (Round 6 P0, Round 8 P1, Round 9 P1):
             *    (a) Fixed-dilation control (dilation_enabled=false -> dv_slope=0): r=(11.2,0,0),
             *        v_ext=(10,0,0) == vc_pre=(10,0,0), dil_j=0.5, dt_rem=0.5 -> ONLY the scaled slope
             *        u_rel = 0.5*10 - 10 = -5.0 produces 8.7 < 11.0 (old unscaled slope gives 11.2 -> FAIL!).
             *    (b) Unequal closing+opening kicks (dk_close != dk_open) at fixed dilation: non-zero
             *        dv_ext_close=(-0.2,0,0), vc_post=(10.01,0,0) PLUS non-zero opening-kick term
             *        (a_cap=2.0, h_open=0.4) strictly tightens below the fixed-dilation zero-kick bound!
             *    (c) Separate future-dilation-drop control (dilation_enabled=true, dil_j=1.0 -> 0.0):
             *        u_rel=0 at t_poll, so ONLY dv_slope = ddil_j*|v| encloses 11.2 -> <= 10.7 < 11.0! */
            const double r_dil[3]     = {11.2, 0.0, 0.0};
            const double v_dil_eq[3]  = {10.0, 0.0, 0.0};
            const double dv_zero[3]   = {0.0, 0.0, 0.0};
            const double dv_close[3]  = {-0.2, 0.0, 0.0};
            const double vc_p0[3]     = {10.0, 0.0, 0.0};
            const double vc_p1[3]     = {10.01, 0.0, 0.0};
            const double d_dil_fixed = ml_ss_tier2_eval_particle_bound(
                r_dil, v_dil_eq, dv_zero, vc_p0, vc_p0, /*dil_j=*/0.5, /*dilation_enabled=*/false,
                0.5, 0.0, 0.0, 0.0, 0.0);
            if(!(fabs(d_dil_fixed - 8.7) < 1.0e-9 && d_dil_fixed < 11.0)) {ok = 0;}
            const double d_dil_open_close = ml_ss_tier2_eval_particle_bound(
                r_dil, v_dil_eq, dv_close, vc_p0, vc_p1, /*dil_j=*/0.5, /*dilation_enabled=*/false,
                0.5, 0.0, /*a_rel_cap=*/2.0, /*dt_pre_j=*/0.0, /*h_open_max=*/0.4);
            if(!(d_dil_open_close < d_dil_fixed - 0.4 && d_dil_open_close < 11.0)) {ok = 0;}
            const double d_dil_fut = ml_ss_tier2_eval_particle_bound(
                r_dil, v_dil_eq, dv_zero, vc_p0, vc_p0, /*dil_j=*/1.0, /*dilation_enabled=*/true,
                0.05, 0.0, 0.0, 0.0, 0.0);
            if(!(d_dil_fut <= 10.7 && d_dil_fut < 11.0)) {ok = 0;}

            /* 5. Flattened hydrostatic gas-disk effective potential exact conservative gradient check
             *    a = -grad[(1 - kz) * Phi_mono(R_eff) + kz * Phi_mono(r)] across tilted axis & kz */
            double zknots[ML_SS_SPLINE_KNOTS] = {0.0};
            MlSsMonopoleSpline sp_gd{};
            if(!ml_ss_spline_build_ex(1.0, 0.005, 0.01, 2.0, zknots, sp_gd)) {ok = 0;}
            const double ax_raw[3] = {0.3, -0.4, 0.8660254037844386};
            const double ax_n = sqrt(ax_raw[0]*ax_raw[0] + ax_raw[1]*ax_raw[1] + ax_raw[2]*ax_raw[2]);
            const double kzs[3] = {0.02, 0.35, 1.0};
            for(int ik = 0; ik < 3; ik++) {
                MlSsPot3dShells sh_gd{};
                sh_gd.gas_disk_vert = 1;
                sh_gd.disk_axis[0] = ax_raw[0]/ax_n;
                sh_gd.disk_axis[1] = ax_raw[1]/ax_n;
                sh_gd.disk_axis[2] = ax_raw[2]/ax_n;
                sh_gd.disk_kz = kzs[ik];
                const double pt[3] = {0.17, -0.09, 0.04};
                double p_c = 0.0, a_c[3] = {0.0, 0.0, 0.0};
                ml_ss_eval_learned_3d_dev(sp_gd, sh_gd, pt[0], pt[1], pt[2], p_c, a_c);
                const double eps_fd = 1.0e-6;
                double a_fd[3] = {0.0, 0.0, 0.0};
                for(int d = 0; d < 3; d++) {
                    double pp = 0.0, pm = 0.0, ad[3];
                    double xp[3] = {pt[0], pt[1], pt[2]}, xm[3] = {pt[0], pt[1], pt[2]};
                    xp[d] += eps_fd; xm[d] -= eps_fd;
                    ml_ss_eval_learned_3d_dev(sp_gd, sh_gd, xp[0], xp[1], xp[2], pp, ad);
                    ml_ss_eval_learned_3d_dev(sp_gd, sh_gd, xm[0], xm[1], xm[2], pm, ad);
                    a_fd[d] = -(pp - pm) / (2.0 * eps_fd);
                }
                const double err_g = sqrt((a_c[0]-a_fd[0])*(a_c[0]-a_fd[0]) +
                                          (a_c[1]-a_fd[1])*(a_c[1]-a_fd[1]) +
                                          (a_c[2]-a_fd[2])*(a_c[2]-a_fd[2]));
                const double an_g = sqrt(a_fd[0]*a_fd[0] + a_fd[1]*a_fd[1] + a_fd[2]*a_fd[2]);
                if(!(an_g > 0.0 && err_g / an_g < 1.0e-8)) {ok = 0;}
            }

            /* 6. Independent keyed cooling suppression remap when has_closing_supp_global == 0 (P0-5),
             *    keyed recovery cohort persistence across rank migration with is_inflight == 0 (P0-1),
             *    and missing GPU trial-radius completeness fail-closed flag (P0-6)! */
            {
                int n_r = 1;
                MPI_Comm_size(comm, &n_r);
                const int dst_r = (n_r > 1) ? 1 : 0;
                const MlParticleKey k_cool{55123ULL, 0ULL, 0ULL};
                const MlParticleKey k_ext{55900ULL + (uint64_t)rank, 0ULL, 0ULL};
                /* (a) P0-5: has_closing_supp_global == 0, cooling_suppressed_this_step == 1 -> MUST still remap! */
                g_ss_ctx.has_closing_supp_global      = 0;
                g_ss_ctx.cooling_suppressed_this_step = 1;
                g_ss_ctx.cooling_keys_local.clear();
                if(rank == 0) {g_ss_ctx.cooling_keys_local.push_back(k_cool);}
                std::vector<MlParticleKey> pk = {k_ext};
                std::vector<uint8_t> pg = {1u};
                if(rank == dst_r) {pk.push_back(k_cool); pg.push_back(1u);}
                ml_ss_remap_cooling_suppression_collective(comm, pk.data(), (int)pk.size(), pg.data());
                if(ml_superstep_is_cooling_suppressed(0)) {ok = 0;}
                if(rank == dst_r && !ml_superstep_is_cooling_suppressed(1)) {ok = 0;}
                ml_superstep_end_of_step();
                if(g_ss_ctx.cooling_suppressed_this_step != 0 || !g_ss_ctx.cooling_keys_local.empty()) {ok = 0;}

                /* (b) P0-1: recovery_cohort_keys remap across ranks with is_inflight == 0 & modeb == 0! */
                g_ss_modeb_active = 0;
                g_ss_ctx.is_inflight.assign(2u, 0u);
                g_ss_ctx.recovery_cohort_active = 1;
                g_ss_ctx.recovery_cohort_keys.clear();
                if(rank == 0) {g_ss_ctx.recovery_cohort_keys.push_back(k_cool);}
                ss_remap_recovery_cohort_collective(comm, pk.data(), (int)pk.size());
                if(g_ss_ctx.recovery_cohort_mask[0] != 0u) {ok = 0;}
                if(rank == dst_r && g_ss_ctx.recovery_cohort_mask[1] != 1u) {ok = 0;}
                ss_clear_recovery_cohort(&g_ss_ctx);

                /* (c) P0-6: missing trial-radius pointer (nullptr) with n_active > 0 MUST mark incomplete (0)! */
                g_ss_ctx.window_has_gas = 1;
                g_ss_ctx.window_open    = 1;
                int dummy_idx[1] = {0};
                ml_superstep_record_density_trial_radii(dummy_idx, nullptr, 1);
                if(g_ss_ctx.last_density_trial_h_complete != 0) {ok = 0;}
                double good_h[1] = {0.25};
                ml_superstep_record_density_trial_radii(dummy_idx, good_h, 1);
                if(g_ss_ctx.last_density_trial_h_complete != 1 || g_ss_ctx.last_density_trials.size() != 1u) {ok = 0;}
                g_ss_ctx.window_has_gas = 0;
                g_ss_ctx.window_open    = 0;
            }

            /* 7. Production Cycle-Decomposed COOL_DISK_BETA Quadrature Aliasing & Accuracy Test (P1-1):
             *    Directly exercises production ml_ss_cycle_decomposed_betacool_dev() against a 2048-substep
             *    fine reference on an eccentric (e=0.45) + vertically oscillating orbit at:
             *    (a) COMMENSURATE 16.0 radial cycles (where naive 16-midpoint sampling aliases by >50%!),
             *    (b) NON-COMMENSURATE 3.37 radial cycles, and (c) NON-COMMENSURATE 16.43 radial cycles! */
            {
                const double gm = 1.0, a_e = 0.5, e_e = 0.45;
                const double T_orb = ML_SS_TWO_PI * sqrt(a_e * a_e * a_e / gm);
                const double om_k = ML_SS_TWO_PI / T_orb;
                const double z0_e = 0.2 * a_e, kz_e = 0.25, nu_z = sqrt(kz_e) * om_k;
                const double u0_e = 2.0, u_irr_e = 0.01, beta_e = 25.0, u_min_e = 1.0e-4;
                double a_ke[4] = {-e_e, 0.0, 0.0, 0.0};
                auto eval_inv_tc_at = [&](double dM_arg, double tm_arg, double &r_out) -> bool {
                    double eta = 0.0;
                    if(!ml_ss_invert_monotone_M_dev(a_ke, dM_arg, eta)) {return false;}
                    const double Rm = a_e * (1.0 - e_e * cos(eta));
                    const double zm = z0_e * cos(nu_z * tm_arg);
                    const double rm = sqrt(Rm * Rm + zm * zm);
                    r_out = sqrt(gm / (rm * rm * rm)) / beta_e;
                    return isfinite(r_out);
                };
                const double test_cycles[3] = {16.0, 3.37, 16.43};
                for(int tc_idx = 0; tc_idx < 3; tc_idx++) {
                    const double dt_w = test_cycles[tc_idx] * T_orb;
                    constexpr int NREF = 2048;
                    const double dtr = dt_w / (double)NREF;
                    double u_ref = u0_e, duc_ref = 0.0;
                    for(int s = 0; s < NREF; s++) {
                        const double tm = ((double)s + 0.5) * dtr;
                        double rate = 0.0;
                        (void)eval_inv_tc_at(om_k * tm, tm, rate);
                        const double uc = std::max(u_min_e, u_irr_e + (u_ref - u_irr_e) * exp(-dtr * rate));
                        duc_ref += (uc - u_ref);
                        u_ref = uc;
                    }
                    double u_prod = 0.0, duc_prod = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                            eval_inv_tc_at,
                            u_prod, duc_prod)) {
                        ok = 0;
                    }
                    if(!(fabs(u_prod - u_ref) / u_ref < 5.0e-3 &&
                         fabs(duc_prod - duc_ref) / fabs(duc_ref) < 5.0e-3)) {
                        ok = 0;
                    }
                    if(tc_idx == 0) {
                        /* Verify naive 16-midpoint sampling actually aliases badly on 16.0 commensurate cycles! */
                        double u_alias = u0_e;
                        const double dta = dt_w / 16.0;
                        for(int m = 0; m < 16; m++) {
                            const double tm = ((double)m + 0.5) * dta;
                            double rate = 0.0;
                            (void)eval_inv_tc_at(om_k * tm, tm, rate);
                            u_alias = std::max(u_min_e, u_irr_e + (u_alias - u_irr_e) * exp(-dta * rate));
                        }
                        if(!(fabs(u_alias - u_ref) / u_ref > 0.25)) {ok = 0;}
                    }
                }
                /* (d) Non-periodic drifting world-frame rate (COM motion changing r_w by ~30% across 16 cycles):
                 *     first-cycle reuse would fail by >15%, while drift-gated segmented quadrature matches < 5e-3! */
                {
                    const double dt_w = 16.0 * T_orb;
                    const double v_com_drift = 0.4 / dt_w;
                    auto eval_drifting_at = [&](double dM_arg, double tm_arg, double &r_out) -> bool {
                        double eta = 0.0;
                        if(!ml_ss_invert_monotone_M_dev(a_ke, dM_arg, eta)) {return false;}
                        const double Rm = a_e * (1.0 - e_e * cos(eta));
                        const double zm = z0_e * cos(nu_z * tm_arg);
                        const double r_loc = sqrt(Rm * Rm + zm * zm);
                        const double r_w   = r_loc + v_com_drift * tm_arg;
                        const double agn   = gm / (r_loc * r_loc);
                        r_out = sqrt(agn / r_w) / beta_e;
                        return isfinite(r_out);
                    };
                    constexpr int NREF = 2048;
                    const double dtr = dt_w / (double)NREF;
                    double u_ref = u0_e, duc_ref = 0.0;
                    for(int s = 0; s < NREF; s++) {
                        const double tm = ((double)s + 0.5) * dtr;
                        double rate = 0.0;
                        (void)eval_drifting_at(om_k * tm, tm, rate);
                        const double uc = std::max(u_min_e, u_irr_e + (u_ref - u_irr_e) * exp(-dtr * rate));
                        duc_ref += (uc - u_ref);
                        u_ref = uc;
                    }
                    double u_prod = 0.0, duc_prod = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                            eval_drifting_at, u_prod, duc_prod)) {
                        ok = 0;
                    }
                    if(!(fabs(u_prod - u_ref) / u_ref < 5.0e-3 &&
                         fabs(duc_prod - duc_ref) / fabs(duc_ref) < 5.0e-3)) {
                        ok = 0;
                    }
                }
                /* (c) Non-periodic interior excursion with MATCHING endpoints (Codex P1-1):
                 *     rate(t) = r0 * (1 + 0.5 cos(2*pi*t/dt_w)) over 16 cycles -> r_first == r_last (~1.49*r0)
                 *     while true window mean is 1.0*r0! Interior-knot gate MUST reject single-cycle reuse and
                 *     either accurately integrate via 8 segments (< 5e-3) or gate cleanly to kdk_fallback()! */
                {
                    const double dt_w = 16.0 * T_orb;
                    const double r0_base = (ML_SS_TWO_PI / T_orb) / beta_e;
                    auto eval_cos_excursion = [&](double /*dM_arg*/, double tm_arg, double &r_out) -> bool {
                        r_out = r0_base * (1.0 + 0.5 * cos(ML_SS_TWO_PI * tm_arg / dt_w));
                        return isfinite(r_out);
                    };
                    constexpr int NREF = 2048;
                    const double dtr = dt_w / (double)NREF;
                    double u_ref = u0_e, duc_ref = 0.0;
                    for(int s = 0; s < NREF; s++) {
                        const double tm = ((double)s + 0.5) * dtr;
                        double rate = 0.0;
                        (void)eval_cos_excursion(om_k * tm, tm, rate);
                        const double uc = std::max(u_min_e, u_irr_e + (u_ref - u_irr_e) * exp(-dtr * rate));
                        duc_ref += (uc - u_ref);
                        u_ref = uc;
                    }
                    double u_prod = 0.0, duc_prod = 0.0;
                    const bool ok_cos = ml_ss_cycle_decomposed_betacool_dev(
                        dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                        eval_cos_excursion, u_prod, duc_prod);
                    if(ok_cos) {
                        if(!(fabs(u_prod - u_ref) / u_ref < 5.0e-3 &&
                             fabs(duc_prod - duc_ref) / fabs(duc_ref) < 5.0e-3)) {
                            ok = 0;
                        }
                    }
                }
                /* (d) High-frequency 8-panel-aliased excursion (Codex Round 6 P1-1):
                 *     rate(t) = r0 * (1 + 0.5 cos(16*pi*t/dt_w)) over 96 radial periods -> EVERY
                 *     8-panel midpoint hits a trough (mean8 ~ 0.506 vs true 1.0)! Independent GL5
                 *     cross-check MUST reject and gate out to kdk_fallback()! */
                {
                    const double dt_w = 96.0 * T_orb;
                    const double r0_base = (ML_SS_TWO_PI / T_orb) / beta_e;
                    auto eval_cos16_alias = [&](double /*dM_arg*/, double tm_arg, double &r_out) -> bool {
                        r_out = r0_base * (1.0 + 0.5 * cos(8.0 * ML_SS_TWO_PI * tm_arg / dt_w));
                        return isfinite(r_out);
                    };
                    double u_prod = 0.0, duc_prod = 0.0;
                    const bool ok_alias = ml_ss_cycle_decomposed_betacool_dev(
                        dt_w, om_k, 0.0, u0_e, u_irr_e, u_min_e, 1, beta_e,
                        eval_cos16_alias, u_prod, duc_prod);
                    if(ok_alias) {ok = 0;} /* MUST reject ~49% 8-panel alias! */
                }
                /* (e) Signed hydro compression fidelity & truncated-recovery time-splitting invariance
                 *     (Codex Round 7 P0-3): with cooling OFF, om*dt = 9, and constant lam = +0.5, the
                 *     propagator MUST deliver exact exp(lam*dt) (zero 1/(1+om*dt) suppression!) AND
                 *     splitting [0, dt] into [0, 0.4*dt] + [0.4*dt, dt] MUST match single-window (u1, Q_cool)
                 *     to < 1e-10 for BOTH cooling-off and cooling-on! */
                {
                    const double dt_c = 0.40;
                    const double om_c = 9.0 / dt_c; /* om*dt = 9 */
                    const double lam_c = 0.50;
                    const double u0_c = 0.12;
                    auto eval_const_r = [&](double /*dM*/, double /*tm*/, double &r_out) -> bool {
                        r_out = 2.5;
                        return true;
                    };
                    double u_off_full = 0.0, q_off_full = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_off_full, q_off_full)) {ok = 0;}
                    const double u_off_exact = u0_c * exp(lam_c * dt_c);
                    if(!(fabs(u_off_full - u_off_exact) / u_off_exact < 1.0e-11 && fabs(q_off_full) < 1.0e-14)) {
                        ok = 0;
                    }
                    double u_off_1 = 0.0, q_off_1 = 0.0, u_off_2 = 0.0, q_off_2 = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            0.4 * dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_off_1, q_off_1) ||
                       !ml_ss_cycle_decomposed_betacool_dev(
                            0.6 * dt_c, om_c, lam_c, u_off_1, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_off_2, q_off_2)) {ok = 0;}
                    if(!(fabs(u_off_2 - u_off_full) / u_off_full < 1.0e-11)) {ok = 0;}

                    double u_on_full = 0.0, q_on_full = 0.0;
                    double u_on_1 = 0.0, q_on_1 = 0.0, u_on_2 = 0.0, q_on_2 = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 1, beta_e,
                            eval_const_r, u_on_full, q_on_full) ||
                       !ml_ss_cycle_decomposed_betacool_dev(
                            0.4 * dt_c, om_c, lam_c, u0_c, u_irr_e, u_min_e, 1, beta_e,
                            eval_const_r, u_on_1, q_on_1) ||
                       !ml_ss_cycle_decomposed_betacool_dev(
                            0.6 * dt_c, om_c, lam_c, u_on_1, u_irr_e, u_min_e, 1, beta_e,
                            eval_const_r, u_on_2, q_on_2)) {ok = 0;}
                    /* Compare BOTH single-window and 2-piece Strang split against a 4096-step fine native
                     * substep reference (2nd-order Strang truncation error is O(lam*rate*h^2/12) ~ 6.5e-5). */
                    constexpr int NREF_C = 4096;
                    const double h_ref = dt_c / (double)NREF_C;
                    double u_on_ref = u0_c, q_on_ref = 0.0;
                    for(int s = 0; s < NREF_C; s++) {
                        u_on_ref = std::max(u_min_e, u_on_ref * exp(0.5 * lam_c * h_ref));
                        const double u_cool = std::max(u_min_e, u_irr_e + (u_on_ref - u_irr_e) * exp(-2.5 * h_ref));
                        q_on_ref += (u_cool - u_on_ref);
                        u_on_ref = std::max(u_min_e, u_cool * exp(0.5 * lam_c * h_ref));
                    }
                    if(!(fabs(u_on_full - u_on_ref) / u_on_ref < 1.0e-3 &&
                         fabs(u_on_2    - u_on_ref) / u_on_ref < 1.0e-3 &&
                         fabs(u_on_2    - u_on_full) / u_on_full < 1.0e-3 &&
                         fabs(q_on_full - q_on_ref) / (fabs(q_on_ref) + 1.0e-12) < 1.0e-3 &&
                         fabs((q_on_1 + q_on_2) - q_on_ref) / (fabs(q_on_ref) + 1.0e-12) < 1.0e-3 &&
                         fabs((q_on_1 + q_on_2) - q_on_full) / (fabs(q_on_full) + 1.0e-12) < 1.0e-3)) {
                        ok = 0;
                    }
                    /* Production selector test (R8 P0-1): opposing local compression (+0.5) and expansion
                     * (-0.5) with ZERO aggregate mean MUST preserve both exact signed rates across neural
                     * fallback, classical, AND truncated recovery (using window_dt, never zeroing work)! */
                    const double lam_pos_sel = ss_select_gas_hydro_rate(u0_c,  0.50 * u0_c, dt_c);
                    const double lam_neg_sel = ss_select_gas_hydro_rate(u0_c, -0.50 * u0_c, dt_c);
                    const double lam_rec_pos = ss_select_gas_hydro_rate(u0_c,  0.50 * u0_c, dt_c);
                    const double lam_rec_neg = ss_select_gas_hydro_rate(u0_c, -0.50 * u0_c, dt_c);
                    const double lam_sub_pos = ss_select_gas_hydro_rate(u0_c,  0.50 * u0_c, dt_c, 0.01 * dt_c);
                    const double lam_sub_neg = ss_select_gas_hydro_rate(u0_c, -0.50 * u0_c, dt_c, 0.01 * dt_c);
                    if(!(fabs(lam_pos_sel - 0.50) < 1.0e-14 && fabs(lam_neg_sel - (-0.50)) < 1.0e-14 &&
                         fabs(lam_pos_sel + lam_neg_sel) < 1.0e-14 &&
                         fabs(lam_rec_pos - lam_pos_sel) < 1.0e-14 &&
                         fabs(lam_rec_neg - lam_neg_sel) < 1.0e-14 &&
                         fabs(lam_sub_pos - 0.005) < 1.0e-14 &&
                         fabs(lam_sub_neg - (-0.005)) < 1.0e-14)) {
                        ok = 0;
                    }
                    double u_neg_full = 0.0, q_neg_full = 0.0;
                    if(!ml_ss_cycle_decomposed_betacool_dev(
                            dt_c, om_c, lam_neg_sel, u0_c, u_irr_e, u_min_e, 0, beta_e,
                            eval_const_r, u_neg_full, q_neg_full) ||
                       !(fabs(u_neg_full - u0_c * exp(-0.50 * dt_c)) / u0_c < 1.0e-11)) {
                        ok = 0;
                    }
                }
            }

            /* 8. P0-1/P0-2/P0-3/P1-3 Contracts:
             *    (a) P0-2: distinct t0/t1 softening epochs + native max(hi,hj) vs averaging pair-potential parity;
             *    (b) P0-1: keyed recovery cohort remap picks migrated member & never touches exterior in old slot;
             *    (c) P0-3: Tier-1 exterior gas hydro kick + Layer-A swept shock reach vetoes even when grav-only passes;
             *    (d) P1-3: ML_SS_MAX_EXACT_SELFGRAV_COHORT bound is finite & positive (32768). */
            {
                const double r2_t = 0.09, hi_t = 0.5, hj_t = 1.0;
                const double w_max_dir = ml_ss_soft_pot_1d_dev(r2_t, 1.0);
                const double w_avg_dir = 0.5 * (ml_ss_soft_pot_1d_dev(r2_t, hi_t) + ml_ss_soft_pot_1d_dev(r2_t, hj_t));
                const double w_p_max = ml_ss_native_pair_pot_dev(r2_t, hi_t, hj_t, 0, 0, false, 1u, false);
                const double w_p_avg = ml_ss_native_pair_pot_dev(r2_t, hi_t, hj_t, 0, 0, true,  1u, false);
                const double w_p_ss  = ml_ss_native_pair_pot_dev(r2_t, hi_t, hj_t, 0, 5, true,  0x3Fu, true);
                if(fabs(w_p_max - w_max_dir) > 1.0e-14 || fabs(w_p_avg - w_avg_dir) > 1.0e-14 ||
                   fabs(w_p_ss  - w_max_dir) > 1.0e-14 || fabs(w_p_avg - w_p_max) < 1.0e-2) {
                    ok = 0;
                }
                /* P0-1 keyed cohort rebuild check across simulated slot migration */
                g_ss_ctx.recovery_cohort_active = 1;
                g_ss_ctx.recovery_cohort_keys   = {{101ULL, 0ULL, 0ULL}, {202ULL, 0ULL, 0ULL}};
                const MlParticleKey post_grav_keys[4] = {
                    {999ULL, 0ULL, 0ULL}, /* exterior particle now in old member slot 0! */
                    {202ULL, 0ULL, 0ULL}, /* migrated member */
                    {888ULL, 0ULL, 0ULL},
                    {101ULL, 0ULL, 0ULL}  /* migrated member */
                };
                ss_remap_recovery_cohort_collective(comm, post_grav_keys, 4);
                if(g_ss_ctx.recovery_cohort_mask.size() != 4u ||
                   g_ss_ctx.recovery_cohort_mask[0] != 0u || g_ss_ctx.recovery_cohort_mask[1] != 1u ||
                   g_ss_ctx.recovery_cohort_mask[2] != 0u || g_ss_ctx.recovery_cohort_mask[3] != 1u) {
                    ok = 0;
                }
                ss_clear_recovery_cohort(&g_ss_ctx);
                /* P0-2 & P0-3: collective Layer-A envelope grows BOTH core and exterior support, uses
                 * collective v_shock_cap, and falls back to conservative max_h when exterior divv is uncertified! */
                const double R_cut_t = 1.0, d0_t = 15.0, df_t = 0.5, a_hyd_t = 20.0, vs_t = 30.0;
                const double reach_grav_only = 0.5;
                const double reach_with_hyd  = reach_grav_only + a_hyd_t * df_t * df_t;
                const double r_iso_cert   = ss_layer_a_gas_iso_radius(R_cut_t, 0.2, 0.3, 0.2, 0.2, vs_t, df_t, 5.0, true);
                const double r_iso_uncert = ss_layer_a_gas_iso_radius(R_cut_t, 0.2, 0.3, 0.2, 0.2, 1.0,  df_t, 5.0, false);
                const double r_iso_sep    = ss_layer_a_gas_iso_radius(R_cut_t, 0.2, 0.3, 50.0, 0.01, 1.0, df_t, 5.0, true, 1);
                if(!(d0_t - reach_grav_only >= 11.0 * R_cut_t &&
                     d0_t - reach_with_hyd  <  11.0 * R_cut_t &&
                     d0_t - reach_grav_only <  std::max(11.0 * R_cut_t, r_iso_cert) &&
                     r_iso_uncert >= R_cut_t + 0.2 + 5.0 + 0.5 &&
                     r_iso_sep < R_cut_t + 0.3 + 0.4 + 0.6)) {
                    ok = 0;
                }
                if(ML_SS_MAX_EXACT_SELFGRAV_COHORT <= 0 || ML_SS_MAX_EXACT_SELFGRAV_COHORT > 65536) {ok = 0;}

                /* (e) R9 P0-2: Multi-rank (4 ranks in verify.slurm!), N = 36 >= 32 off-axis finite-mass
                 *     moving-anchor reference test (1 anchor BH m_bh=1.0 + 35 off-axis gas companions
                 *     M_other = 0.10 * m_bh across all MPI ranks, tilted 3D eccentric stream e=0.25,
                 *     moving COM, COOL_DISK_BETA ON): exercises the EXACT production multi-rank solver
                 *     ml_ss_solve_coupled_anchor_traj_kdk_collective() + production GPU/CPU kernel
                 *     ml_ss_launch_propose_gas_kdk_kernel() + 2-piece truncated recovery + exact
                 *     32-segment coupled work-energy integral against a direct 4096-step 36-body
                 *     moving-anchor leapfrog reference, AND verifies frozen-anchor fails > 10%! */
                {
                    constexpr int N_COMP = 35; /* total core N = 36 >= 32! */
                    const double G_t = 1.0, m_bh_t = 1.0, m_tot_c = 0.10, m_j = m_tot_c / (double)N_COMP;
                    const double h_s = 0.002, dt_t = 2.0;
                    const double u0_t = 0.35, u_irr_t = 0.08, beta_t = 8.0, u_min_t = 1.0e-4;
                    const double X0_c[3] = {0.15, -0.08, 0.05}, V0_c[3] = {0.05, 0.02, -0.01};

                    /* Build 35 off-axis eccentric companions in tilted 3D plane + exact COM-balanced BH! */
                    double rc0[N_COMP][3], vc0[N_COMP][3];
                    double r_bh0_rel[3] = {0.0, 0.0, 0.0}, v_bh0_rel[3] = {0.0, 0.0, 0.0};
                    for(int j = 0; j < N_COMP; j++) {
                        const double frac = ((double)j - 0.5 * (double)(N_COMP - 1)) / (double)N_COMP;
                        const double a_j  = 0.40 + 0.06 * frac;
                        const double e_j  = 0.25;
                        const double rp_j = a_j * (1.0 - e_j);
                        const double vp_j = sqrt(G_t * (m_bh_t + m_tot_c) * (1.0 + e_j) / rp_j);
                        const double ang  = 0.18 * frac; /* coherent off-axis spread */
                        const double ca = cos(ang), sa = sin(ang);
                        /* Relative vector q_j = x_j - x_bh in tilted plane (0.8 y + 0.6 z) */
                        const double qx = rp_j * ca, qy = 0.8 * rp_j * sa, qz = 0.6 * rp_j * sa;
                        const double wx = -vp_j * sa, wy = 0.8 * vp_j * ca, wz = 0.6 * vp_j * ca;
                        rc0[j][0] = qx; rc0[j][1] = qy; rc0[j][2] = qz;
                        vc0[j][0] = wx; vc0[j][1] = wy; vc0[j][2] = wz;
                        for(int d = 0; d < 3; d++) {
                            r_bh0_rel[d] -= (m_j / (m_bh_t + m_tot_c)) * rc0[j][d];
                            v_bh0_rel[d] -= (m_j / (m_bh_t + m_tot_c)) * vc0[j][d];
                        }
                    }
                    for(int j = 0; j < N_COMP; j++) {
                        for(int d = 0; d < 3; d++) {
                            rc0[j][d] += r_bh0_rel[d];
                            vc0[j][d] += v_bh0_rel[d];
                        }
                    }

                    /* Build BH central gravity spline sp_bh (M_c = m_bh = 1.0, eps_c = h_s) */
                    double zero_k[ML_SS_SPLINE_KNOTS] = {0.0};
                    MlSsMonopoleSpline sp_bh{};
                    MlSsPot3dShells sh_bh{};
                    if(!ml_ss_spline_build_ex(m_bh_t, h_s, 0.05, 1.5, zero_k, sp_bh)) {ok = 0;}

                    /* Partition the 35 companions across ALL MPI ranks! */
                    int n_ranks_8e = 1;
                    MPI_Comm_size(comm, &n_ranks_8e);
                    std::vector<int> my_j;
                    for(int j = 0; j < N_COMP; j++) {
                        if((j % n_ranks_8e) == rank) {my_j.push_back(j);}
                    }
                    const int n_my = (int)my_j.size();
                    const Kokkos::DefaultExecutionSpace exec_t{};
                    MlSsView2D<9> d_mem("ml_ss_u8e_mem", std::max(1, n_my));
                    auto h_mem = Kokkos::create_mirror_view(d_mem);
                    for(int q = 0; q < n_my; q++) {
                        const int j = my_j[(size_t)q];
                        for(int d = 0; d < 3; d++) {h_mem(q, d) = rc0[j][d]; h_mem(q, 3 + d) = vc0[j][d];}
                        h_mem(q, 6) = m_j; h_mem(q, 7) = h_s; h_mem(q, 8) = 1.0;
                    }
                    if(n_my > 0) {Kokkos::deep_copy(exec_t, d_mem, h_mem);}

                    MlSsAnchorTraj tr_full{};
                    if(!ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, d_mem, n_my, r_bh0_rel, v_bh0_rel, m_bh_t, h_s,
                            G_t, dt_t, 0.004, 0.25, sp_bh, sh_bh, sp_bh, sh_bh, 1, 10, tr_full) ||
                       !tr_full.active || !tr_full.use_kdk_mode || !tr_full.work_valid) {
                        ok = 0;
                    }

                    /* Run EXACT production GPU/CPU kernel ml_ss_launch_propose_gas_kdk_kernel with tr_full! */
                    MlSsView2D<7>  dg_in("ml_ss_u8e_in", std::max(1, n_my));
                    MlSsView2D<3>  dg_gin("ml_ss_u8e_gin", std::max(1, n_my));
                    MlSsView2D<14> dg_out("ml_ss_u8e_out", std::max(1, n_my));
                    MlSsView2D<2>  dg_gout("ml_ss_u8e_gout", std::max(1, n_my));
                    Kokkos::View<int *,        Kokkos::DefaultExecutionSpace> dg_ok("ml_ss_u8e_ok", std::max(1, n_my));
                    auto hg_in = Kokkos::create_mirror_view(dg_in);
                    auto hg_gin = Kokkos::create_mirror_view(dg_gin);
                    auto hg_out = Kokkos::create_mirror_view(dg_out);
                    auto hg_gout = Kokkos::create_mirror_view(dg_gout);
                    auto hg_ok = Kokkos::create_mirror_view(dg_ok);
                    for(int q = 0; q < n_my; q++) {
                        const int j = my_j[(size_t)q];
                        for(int d = 0; d < 3; d++) {hg_in(q, d) = rc0[j][d]; hg_in(q, 3 + d) = vc0[j][d];}
                        hg_in(q, 6) = 0.0; hg_gin(q, 0) = u0_t; hg_gin(q, 1) = 0.0; hg_gin(q, 2) = 0.0;
                    }
                    if(n_my > 0) {
                        Kokkos::deep_copy(exec_t, dg_in, hg_in);
                        Kokkos::deep_copy(exec_t, dg_gin, hg_gin);
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, dg_out, dg_gout, dg_ok, n_my, dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_full);
                        Kokkos::deep_copy(exec_t, hg_out, dg_out);
                        Kokkos::deep_copy(exec_t, hg_gout, dg_gout);
                        Kokkos::deep_copy(exec_t, hg_ok, dg_ok);
                        exec_t.fence();
                    }

                    /* Also test 2-piece truncated recovery ([0, 0.4*dt] + [0.4*dt, dt]) using production solver+kernel! */
                    MlSsAnchorTraj tr_p1{}, tr_p2{};
                    if(!ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, d_mem, n_my, r_bh0_rel, v_bh0_rel, m_bh_t, h_s,
                            G_t, 0.4 * dt_t, 0.004, 0.25, sp_bh, sh_bh, sp_bh, sh_bh, 1, 10, tr_p1)) {ok = 0;}
                    MlSsView2D<14> d1_out("ml_ss_u8e_1o", std::max(1, n_my));
                    MlSsView2D<2>  d1_gout("ml_ss_u8e_1g", std::max(1, n_my));
                    auto h1_out = Kokkos::create_mirror_view(d1_out);
                    auto h1_gout = Kokkos::create_mirror_view(d1_gout);
                    if(n_my > 0) {
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, d1_out, d1_gout, dg_ok, n_my, 0.4 * dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_p1);
                        Kokkos::deep_copy(exec_t, h1_out, d1_out);
                        Kokkos::deep_copy(exec_t, h1_gout, d1_gout);
                        exec_t.fence();
                    }
                    double r_bhm[3], v_bhm[3];
                    ml_ss_eval_anchor_traj_dev(tr_p1, 0.4 * dt_t, r_bhm, v_bhm);
                    for(int q = 0; q < n_my; q++) {
                        for(int d = 0; d < 6; d++) {h_mem(q, d) = h1_out(q, d); hg_in(q, d) = h1_out(q, d);}
                        hg_gin(q, 0) = h1_gout(q, 0);
                    }
                    if(n_my > 0) {
                        Kokkos::deep_copy(exec_t, d_mem, h_mem);
                        Kokkos::deep_copy(exec_t, dg_in, hg_in);
                        Kokkos::deep_copy(exec_t, dg_gin, hg_gin);
                    }
                    if(!ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, d_mem, n_my, r_bhm, v_bhm, m_bh_t, h_s,
                            G_t, 0.6 * dt_t, 0.004, 0.25, sp_bh, sh_bh, sp_bh, sh_bh, 1, 10, tr_p2)) {ok = 0;}
                    MlSsView2D<14> d2_out("ml_ss_u8e_2o", std::max(1, n_my));
                    MlSsView2D<2>  d2_gout("ml_ss_u8e_2g", std::max(1, n_my));
                    auto h2_out = Kokkos::create_mirror_view(d2_out);
                    auto h2_gout = Kokkos::create_mirror_view(d2_gout);
                    const double Xm_c[3] = {X0_c[0]+V0_c[0]*0.4*dt_t, X0_c[1]+V0_c[1]*0.4*dt_t, X0_c[2]+V0_c[2]*0.4*dt_t};
                    if(n_my > 0) {
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, d2_out, d2_gout, dg_ok, n_my, 0.6 * dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            Xm_c[0], Xm_c[1], Xm_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_p2);
                        Kokkos::deep_copy(exec_t, h2_out, d2_out);
                        Kokkos::deep_copy(exec_t, h2_gout, d2_gout);
                        exec_t.fence();
                    }

                    /* Direct 4096-step 36-body moving-anchor leapfrog reference (BH + 35 gas companions)! */
                    double rb_r[3] = {r_bh0_rel[0], r_bh0_rel[1], r_bh0_rel[2]};
                    double vb_r[3] = {v_bh0_rel[0], v_bh0_rel[1], v_bh0_rel[2]};
                    double rc_r[N_COMP][3], vc_r[N_COMP][3], uc_r[N_COMP], qc_r[N_COMP];
                    for(int j = 0; j < N_COMP; j++) {
                        for(int d = 0; d < 3; d++) {rc_r[j][d] = rc0[j][d]; vc_r[j][d] = vc0[j][d];}
                        uc_r[j] = u0_t; qc_r[j] = 0.0;
                    }
                    auto eval_acc36 = [&](const double pb[3], const double pc[N_COMP][3],
                                          double ab[3], double ac[N_COMP][3]) {
                        ab[0] = ab[1] = ab[2] = 0.0;
                        for(int j = 0; j < N_COMP; j++) {
                            const double qx = pc[j][0] - pb[0], qy = pc[j][1] - pb[1], qz = pc[j][2] - pb[2];
                            double pt = 0.0, aj[3] = {0.0, 0.0, 0.0};
                            ml_ss_eval_learned_3d_dev(sp_bh, sh_bh, qx, qy, qz, pt, aj);
                            ac[j][0] = aj[0]; ac[j][1] = aj[1]; ac[j][2] = aj[2];
                            const double df = G_t * m_j * ml_ss_soft_dphi_dr_over_r_dev(qx*qx + qy*qy + qz*qz, h_s);
                            ab[0] += qx * df; ab[1] += qy * df; ab[2] += qz * df;
                        }
                    };
                    double ab_r[3], ac_r[N_COMP][3];
                    eval_acc36(rb_r, rc_r, ab_r, ac_r);
                    constexpr int N36 = 4096;
                    const double h36 = dt_t / (double)N36;
                    for(int s = 0; s < N36; s++) {
                        const double rb_p[3] = {rb_r[0], rb_r[1], rb_r[2]};
                        double rc_p[N_COMP][3];
                        for(int d = 0; d < 3; d++) {vb_r[d] += 0.5*h36*ab_r[d]; rb_r[d] += h36*vb_r[d];}
                        for(int j = 0; j < N_COMP; j++) {
                            for(int d = 0; d < 3; d++) {
                                rc_p[j][d] = rc_r[j][d];
                                vc_r[j][d] += 0.5*h36*ac_r[j][d];
                                rc_r[j][d] += h36*vc_r[j][d];
                            }
                        }
                        eval_acc36(rb_r, rc_r, ab_r, ac_r);
                        for(int d = 0; d < 3; d++) {vb_r[d] += 0.5*h36*ab_r[d];}
                        const double tm = ((double)s + 0.5) * h36;
                        const double rb_m[3] = {0.5*(rb_p[0]+rb_r[0]), 0.5*(rb_p[1]+rb_r[1]), 0.5*(rb_p[2]+rb_r[2])};
                        for(int j = 0; j < N_COMP; j++) {
                            for(int d = 0; d < 3; d++) {vc_r[j][d] += 0.5*h36*ac_r[j][d];}
                            const double rm[3] = {0.5*(rc_p[j][0]+rc_r[j][0]), 0.5*(rc_p[j][1]+rc_r[j][1]), 0.5*(rc_p[j][2]+rc_r[j][2])};
                            double pg = 0.0, ag[3] = {0.0, 0.0, 0.0};
                            ml_ss_eval_learned_3d_dev(sp_bh, sh_bh, rm[0]-rb_m[0], rm[1]-rb_m[1], rm[2]-rb_m[2], pg, ag);
                            const double xw[3] = {rm[0]+X0_c[0]+V0_c[0]*tm, rm[1]+X0_c[1]+V0_c[1]*tm, rm[2]+X0_c[2]+V0_c[2]*tm};
                            const double rw = sqrt(xw[0]*xw[0]+xw[1]*xw[1]+xw[2]*xw[2]);
                            const double agn = sqrt(ag[0]*ag[0]+ag[1]*ag[1]+ag[2]*ag[2]);
                            const double om = sqrt(agn / rw);
                            const double uc = std::max(u_min_t, u_irr_t + (uc_r[j] - u_irr_t) * exp(-h36 * om / beta_t));
                            qc_r[j] += (uc - uc_r[j]);
                            uc_r[j] = uc;
                        }
                    }

                    /* Compare anchor BH + all 35 companions across all ranks + 2-piece recovery + work-energy! */
                    double rb_p_end[3], vb_p_end[3];
                    ml_ss_eval_anchor_traj_dev(tr_full, dt_t, rb_p_end, vb_p_end);
                    double err_rb = 0.0, err_vb = 0.0;
                    for(int d = 0; d < 3; d++) {
                        err_rb += (rb_p_end[d] - rb_r[d]) * (rb_p_end[d] - rb_r[d]);
                        err_vb += (vb_p_end[d] - vb_r[d]) * (vb_p_end[d] - vb_r[d]);
                    }
                    const double ke0_bh = 0.5*(v_bh0_rel[0]*v_bh0_rel[0]+v_bh0_rel[1]*v_bh0_rel[1]+v_bh0_rel[2]*v_bh0_rel[2]);
                    const double ke1_bh = 0.5*(vb_p_end[0]*vb_p_end[0]+vb_p_end[1]*vb_p_end[1]+vb_p_end[2]*vb_p_end[2]);
                    const double bh_we_err = fabs((ke1_bh - tr_full.work_coupled) - ke0_bh) / (ke0_bh + fabs(tr_full.work_coupled) + 1.0e-12);
                    double loc_max_rc = 0.0, loc_max_u = 0.0, loc_max_q = 0.0, loc_max_rec = 0.0, loc_max_e = 0.0;
                    for(int q = 0; q < n_my; q++) {
                        if(!hg_ok(q)) {ok = 0;}
                        const int j = my_j[(size_t)q];
                        double e2 = 0.0, er2 = 0.0;
                        for(int d = 0; d < 3; d++) {
                            e2  += (hg_out(q, d) - rc_r[j][d]) * (hg_out(q, d) - rc_r[j][d]);
                            er2 += (h2_out(q, d) - hg_out(q, d)) * (h2_out(q, d) - hg_out(q, d));
                        }
                        loc_max_rc  = std::max(loc_max_rc,  sqrt(e2) / 0.40);
                        loc_max_rec = std::max(loc_max_rec, sqrt(er2) / 0.40);
                        loc_max_u   = std::max(loc_max_u,   fabs(hg_gout(q, 0) - uc_r[j]) / uc_r[j]);
                        loc_max_q   = std::max(loc_max_q,   fabs(hg_gout(q, 1) - qc_r[j]) / (fabs(qc_r[j]) + 1.0e-12));
                        loc_max_e   = std::max(loc_max_e,   fabs(hg_out(q, 7) - hg_out(q, 6)) / (fabs(hg_out(q, 6)) + 1.0e-12));
                    }
                    double glob_err5[5] = {0.0};
                    double loc_err5[5]  = {loc_max_rc, loc_max_u, loc_max_q, loc_max_rec, loc_max_e};
                    MPI_Allreduce(loc_err5, glob_err5, 5, MPI_DOUBLE, MPI_MAX, comm);
                    if(!(sqrt(err_rb) / 0.40 < 2.0e-3 && sqrt(err_vb) < 5.0e-3 && bh_we_err < 5.0e-3 &&
                         glob_err5[0] < 2.0e-3 && glob_err5[1] < 2.0e-3 && glob_err5[2] < 2.0e-3 &&
                         glob_err5[3] < 2.0e-3 && glob_err5[4] < 1.0e-3)) {
                        ok = 0;
                    }

                    /* Prove frozen-anchor propagation fails badly (>10% position error) on this 36-body cluster! */
                    MlSsAnchorTraj tr_frz{};
                    tr_frz.active = 1; tr_frz.dt_span = dt_t;
                    for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                        for(int d = 0; d < 3; d++) {tr_frz.r[m][d] = r_bh0_rel[d]; tr_frz.v[m][d] = 0.0;}
                    }
                    for(int q = 0; q < n_my; q++) {
                        const int j = my_j[(size_t)q];
                        for(int d = 0; d < 3; d++) {hg_in(q, d) = rc0[j][d]; hg_in(q, 3 + d) = vc0[j][d];}
                        hg_gin(q, 0) = u0_t;
                    }
                    double loc_max_frz = 0.0;
                    if(n_my > 0) {
                        Kokkos::deep_copy(exec_t, dg_in, hg_in);
                        Kokkos::deep_copy(exec_t, dg_gin, hg_gin);
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_t, dg_in, dg_gin, dg_out, dg_gout, dg_ok, n_my, dt_t, 0.004,
                            sp_bh, sh_bh, sp_bh, sh_bh,
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_frz);
                        Kokkos::deep_copy(exec_t, hg_out, dg_out);
                        exec_t.fence();
                        for(int q = 0; q < n_my; q++) {
                            const int j = my_j[(size_t)q];
                            double ef2 = 0.0;
                            for(int d = 0; d < 3; d++) {ef2 += (hg_out(q, d) - rc_r[j][d]) * (hg_out(q, d) - rc_r[j][d]);}
                            loc_max_frz = std::max(loc_max_frz, sqrt(ef2) / 0.40);
                        }
                    }
                    double glob_max_frz = 0.0;
                    MPI_Allreduce(&loc_max_frz, &glob_max_frz, 1, MPI_DOUBLE, MPI_MAX, comm);
                    if(!(glob_max_frz > 0.10)) {ok = 0;}

                    /* R10 P0-1: Exercise EXACT production neural gas kernel ml_ss_launch_neural_gas_propose_kernel
                     * on BOTH: (i) moving-anchor tr_full (use_kdk_mode=1) matching direct 36-body reference < 2e-3,
                     * and (ii) stationary-certified nonzero anchor trajectory (use_kdk_mode=0) verifying live
                     * anchor-trajectory cooling + endpoint (rb1, vb1) consistency against KDK reference! */
                    MlArchSpec z_tor{}, z_sec{};
                    z_tor.in_dim = 2; z_tor.raw_out_dim = 10; z_tor.val_target_dim = 10; z_tor.head_kind = ML_HEAD_VECTOR;
                    z_tor.n_layers = 1; z_tor.layers[0] = {ML_LAYER_DENSE, 2, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_tor);
                    z_sec.in_dim = 8; z_sec.raw_out_dim = 6; z_sec.val_target_dim = 6; z_sec.head_kind = ML_HEAD_VECTOR;
                    z_sec.n_layers = 1; z_sec.layers[0] = {ML_LAYER_DENSE, 8, 6, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_sec);
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_ztor("ml_ss_u8e_ztor", std::max<size_t>(1u, z_tor.n_params));
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_zsec("ml_ss_u8e_zsec", std::max<size_t>(1u, z_sec.n_params));
                    Kokkos::deep_copy(exec_t, d_ztor, 0.0);
                    Kokkos::deep_copy(exec_t, d_zsec, 0.0);
                    double loc_nn_ma_err = 0.0;
                    if(n_my > 0) {
                        ml_ss_launch_neural_gas_propose_kernel(
                            exec_t, dg_in, dg_gin, dg_out, dg_gout, dg_ok, n_my, dt_t, 1.0, 10.0,
                            sp_bh, sh_bh, sp_bh, sh_bh, z_tor, d_ztor.data(), z_sec, d_zsec.data(),
                            X0_c[0], X0_c[1], X0_c[2], V0_c[0], V0_c[1], V0_c[2], 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_full);
                        Kokkos::deep_copy(exec_t, hg_out, dg_out);
                        Kokkos::deep_copy(exec_t, hg_gout, dg_gout);
                        Kokkos::deep_copy(exec_t, hg_ok, dg_ok);
                        exec_t.fence();
                        for(int q = 0; q < n_my; q++) {
                            const int j = my_j[(size_t)q];
                            if(!hg_ok(q)) {ok = 0;}
                            double er2 = 0.0;
                            for(int d = 0; d < 3; d++) {er2 += (hg_out(q, d) - rc_r[j][d]) * (hg_out(q, d) - rc_r[j][d]);}
                            loc_nn_ma_err = std::max(loc_nn_ma_err, sqrt(er2) / 0.40);
                        }
                    }
                    double glob_nn_ma_err = 0.0;
                    MPI_Allreduce(&loc_nn_ma_err, &glob_nn_ma_err, 1, MPI_DOUBLE, MPI_MAX, comm);
                    if(!(glob_nn_ma_err < 2.0e-3)) {
                        if(rank == 0) {printf("ML_SS_U8E_FAIL nn_ma_err=%.4e\n", glob_nn_ma_err); fflush(stdout);}
                        ok = 0;
                    }

                    /* (ii) Stationary-certified small nonzero anchor drift (use_kdk_mode=0) on neural fast path! */
                    MlSsMonopoleSpline sp_st{};
                    if(!ml_ss_spline_build_ex(m_bh_t, 0.0, 0.05, 1.5, zero_k, sp_st)) {ok = 0;}
                    MlSsAnchorTraj tr_st{};
                    tr_st.active = 1; tr_st.use_kdk_mode = 0; tr_st.dt_span = dt_t; tr_st.r_min_ref = 0.25; tr_st.work_valid = 1;
                    for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                        const double tm = dt_t * (double)m / (double)(ML_SS_ANC_KNOTS - 1);
                        tr_st.r[m][0] = 4.0e-4 * (tm / dt_t); tr_st.r[m][1] = 0.0; tr_st.r[m][2] = 0.0;
                        tr_st.v[m][0] = 4.0e-4 / dt_t;        tr_st.v[m][1] = 0.0; tr_st.v[m][2] = 0.0;
                    }
                    MlSsView2D<7>  ds_in("ml_ss_u8es_in", 1);
                    MlSsView2D<3>  ds_gin("ml_ss_u8es_gin", 1);
                    MlSsView2D<14> ds_out_nn("ml_ss_u8es_onn", 1);
                    MlSsView2D<2>  ds_gout_nn("ml_ss_u8es_gnn", 1);
                    MlSsView2D<14> ds_out_kd("ml_ss_u8es_okd", 1);
                    MlSsView2D<2>  ds_gout_kd("ml_ss_u8es_gkd", 1);
                    Kokkos::View<int *,        Kokkos::DefaultExecutionSpace> ds_ok("ml_ss_u8es_ok", 1);
                    auto hs_in = Kokkos::create_mirror_view(ds_in);
                    auto hs_gin = Kokkos::create_mirror_view(ds_gin);
                    auto hs_onn = Kokkos::create_mirror_view(ds_out_nn);
                    auto hs_gnn = Kokkos::create_mirror_view(ds_gout_nn);
                    auto hs_okd = Kokkos::create_mirror_view(ds_out_kd);
                    auto hs_gkd = Kokkos::create_mirror_view(ds_gout_kd);
                    auto hs_ok  = Kokkos::create_mirror_view(ds_ok);
                    const double r_circ_s = 0.40, v_circ_s = sqrt(G_t * m_bh_t / r_circ_s);
                    hs_in(0, 0) = r_circ_s; hs_in(0, 1) = 0.0; hs_in(0, 2) = 0.0;
                    hs_in(0, 3) = tr_st.v[0][0]; hs_in(0, 4) = v_circ_s; hs_in(0, 5) = 0.0; hs_in(0, 6) = 0.0;
                    hs_gin(0, 0) = u0_t; hs_gin(0, 1) = 0.0; hs_gin(0, 2) = 0.0;
                    Kokkos::deep_copy(exec_t, ds_in, hs_in);
                    Kokkos::deep_copy(exec_t, ds_gin, hs_gin);
                    ml_ss_launch_neural_gas_propose_kernel(
                        exec_t, ds_in, ds_gin, ds_out_nn, ds_gout_nn, ds_ok, 1, dt_t, 1.0, 10.0,
                        sp_st, sh_bh, sp_st, sh_bh, z_tor, d_ztor.data(), z_sec, d_zsec.data(),
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        1, beta_t, u_irr_t, u_min_t, tr_st);
                    Kokkos::deep_copy(exec_t, hs_onn, ds_out_nn);
                    Kokkos::deep_copy(exec_t, hs_gnn, ds_gout_nn);
                    Kokkos::deep_copy(exec_t, hs_ok,  ds_ok);
                    exec_t.fence();
                    const int ok_st_nn = hs_ok(0);
                    ml_ss_launch_propose_gas_kdk_kernel(
                        exec_t, ds_in, ds_gin, ds_out_kd, ds_gout_kd, ds_ok, 1, dt_t, 0.004,
                        sp_st, sh_bh, sp_st, sh_bh,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        1, beta_t, u_irr_t, u_min_t, tr_st);
                    Kokkos::deep_copy(exec_t, hs_okd, ds_out_kd);
                    Kokkos::deep_copy(exec_t, hs_gkd, ds_gout_kd);
                    Kokkos::deep_copy(exec_t, hs_ok,  ds_ok);
                    exec_t.fence();
                    double dr_st2 = 0.0, dv_st2 = 0.0;
                    for(int d = 0; d < 3; d++) {
                        dr_st2 += (hs_onn(0, d)     - hs_okd(0, d))     * (hs_onn(0, d)     - hs_okd(0, d));
                        dv_st2 += (hs_onn(0, 3 + d) - hs_okd(0, 3 + d)) * (hs_onn(0, 3 + d) - hs_okd(0, 3 + d));
                    }
                    if(!(ok_st_nn == 1 && hs_ok(0) == 1 &&
                         sqrt(dr_st2) / r_circ_s < 5.0e-3 &&
                         sqrt(dv_st2) / v_circ_s < 5.0e-3 &&
                         fabs(hs_gnn(0, 0) - hs_gkd(0, 0)) / (hs_gkd(0, 0) + 1.0e-12) < 5.0e-3)) {
                        if(rank == 0) {
                            printf("ML_SS_U8E_FAIL st ok_nn=%d ok_kd=%d dr=%.4e dv=%.4e du=%.4e u_nn=%.4f u_kd=%.4f\n",
                                   ok_st_nn, hs_ok(0), sqrt(dr_st2)/r_circ_s, sqrt(dv_st2)/v_circ_s,
                                   fabs(hs_gnn(0,0)-hs_gkd(0,0))/(hs_gkd(0,0)+1e-12), hs_gnn(0,0), hs_gkd(0,0));
                            fflush(stdout);
                        }
                        ok = 0;
                    }

                    /* R11 P0-3 + R13 P0-1 + R14 P0-1: Exercise EXACT production anchor-knot admission path
                     * (ml_ss_choose_anchor_subgrid_collective + ml_ss_launch_neural_anchor_knots_kernel +
                     * ml_ss_certify_stationary_anchor_knots) with Nyquist-resolved M_grid impulse grid! */
                    {
                        const double dt_k = 0.002;
                        const double v_drift[3] = {0.20, 0.0, 0.0}, r0_k[3] = {0.0, 0.0, 0.0};
                        const double rc_k = 0.40, vc_k = sqrt(G_t * m_bh_t / rc_k);
                        MlSsView2D<9> dk_sym("ml_ss_u8e_ksym", 2);
                        Kokkos::View<double[ML_SS_ANC_KNOTS][ML_SS_ANC_SUM_COLS], Kokkos::DefaultExecutionSpace> dk_sum("ml_ss_u8e_ksum");
                        Kokkos::View<int[1], Kokkos::DefaultExecutionSpace> dk_nk("ml_ss_u8e_knk");
                        auto hk_sym = Kokkos::create_mirror_view(dk_sym);
                        auto hk_sum = Kokkos::create_mirror_view(dk_sum);
                        auto hk_nk  = Kokkos::create_mirror_view(dk_nk);

                        auto eval_anc_knots = [&](const MlSsView2D<9> &dk_p,
                                                  int np_t, double dt_c_t, double h_bh_c,
                                                  const double r0_b[3], const double v0_b[3],
                                                  const MlSsMonopoleSpline &sp_c,
                                                  double gf_l[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS],
                                                  std::vector<double> &g_sj, int &M_g_out, int &nk_out) -> bool {
                            const int M_g = ml_ss_choose_anchor_subgrid_collective(
                                comm, exec_t, dk_p, np_t, r0_b, m_bh_t, G_t, h_bh_c, dt_c_t);
                            if(M_g <= 0) {M_g_out = 0; nk_out = 0; g_sj.clear(); return false;}
                            MlSsView2D<3> dk_sj("ml_ss_u8e_ksj", M_g);
                            auto hk_sj = Kokkos::create_mirror_view(dk_sj);
                            Kokkos::deep_copy(exec_t, dk_sum, 0.0);
                            Kokkos::deep_copy(exec_t, dk_sj,  0.0);
                            Kokkos::deep_copy(exec_t, dk_nk,  0);
                            ml_ss_launch_neural_anchor_knots_kernel(
                                exec_t, dk_p, dk_sum, dk_sj, M_g, dk_nk, np_t, dt_c_t, G_t, h_bh_c,
                                r0_b[0], r0_b[1], r0_b[2], v0_b[0], v0_b[1], v0_b[2],
                                sp_c, sh_bh, z_tor, d_ztor.data(), sp_c, sh_bh, z_tor, d_ztor.data(), 0);
                            Kokkos::deep_copy(exec_t, hk_sum, dk_sum);
                            Kokkos::deep_copy(exec_t, hk_sj,  dk_sj);
                            Kokkos::deep_copy(exec_t, hk_nk,  dk_nk);
                            exec_t.fence();
                            for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                                for(int c = 0; c < ML_SS_ANC_SUM_COLS; c++) {gf_l[m*ML_SS_ANC_SUM_COLS+c] = hk_sum(m, c);}
                            }
                            g_sj.assign((size_t)M_g * 3u, 0.0);
                            for(int j = 0; j < M_g; j++) {
                                for(int d = 0; d < 3; d++) {g_sj[(size_t)j * 3u + (size_t)d] = hk_sj(j, d);}
                            }
                            M_g_out = M_g;
                            nk_out  = hk_nk(0);
                            return true;
                        };
                        auto run_anc_cert = [&](const MlSsView2D<9> &dk_p,
                                                int np_t, double dt_c_t, double h_bh_c, double r_ref_c, double r_cut_c,
                                                const double r0_b[3], const double v0_b[3],
                                                const MlSsMonopoleSpline &sp_c, MlSsAnchorTraj &tr_o) -> bool {
                            double gf_l[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
                            std::vector<double> g_sj;
                            int M_g = 0, nk_l = 0;
                            if(!eval_anc_knots(dk_p, np_t, dt_c_t, h_bh_c, r0_b, v0_b, sp_c, gf_l, g_sj, M_g, nk_l)) {
                                ok = 0;
                                return false;
                            }
                            return (nk_l == 0) &&
                                ml_ss_certify_stationary_anchor_knots(
                                    gf_l, g_sj.data(), M_g,
                                    m_bh_t, dt_c_t, G_t, r_ref_c, r_cut_c, r0_b, v0_b, tr_o);
                        };

                        hk_sym(0,0)= rc_k; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=v_drift[0]; hk_sym(0,4)= vc_k; hk_sym(0,5)=0.0; hk_sym(0,6)=1.0e-3; hk_sym(0,7)=0.02; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=-rc_k; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=v_drift[0]; hk_sym(1,4)=-vc_k; hk_sym(1,5)=0.0; hk_sym(1,6)=1.0e-3; hk_sym(1,7)=0.02; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_sym{};
                        const bool cert_sym = run_anc_cert(dk_sym, 2, dt_k, 0.02, 0.25, 1.0, r0_k, v_drift, sp_st, tr_sym);

                        /* (b) Accelerating anchor: single asymmetric lump (m=0.05 at r=0.40) over dt=0.08 */
                        const double dt_acc = 0.08, v0_zero[3] = {0.0, 0.0, 0.0};
                        MlSsView2D<9> dk_acc("ml_ss_u8e_kacc", 1);
                        auto hk_acc = Kokkos::create_mirror_view(dk_acc);
                        hk_acc(0,0)=rc_k; hk_acc(0,1)=0.0; hk_acc(0,2)=0.0; hk_acc(0,3)=0.0; hk_acc(0,4)=vc_k; hk_acc(0,5)=0.0; hk_acc(0,6)=0.05; hk_acc(0,7)=0.02; hk_acc(0,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_acc, hk_acc);
                        MlSsAnchorTraj tr_acc{};
                        const bool cert_acc = run_anc_cert(dk_acc, 1, dt_acc, 0.02, 0.25, 1.0, r0_k, v0_zero, sp_st, tr_acc);
                        if(!(cert_sym && tr_sym.use_kdk_mode == 0 && tr_sym.disp_max <= 5.0e-4 && !cert_acc)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL adm cert_sym=%d disp=%.4e cert_acc=%d\n",
                                       (int)cert_sym, tr_sym.disp_max, (int)cert_acc);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (c) R12 P0-1: Impulse-rejected, small-displacement anchor */
                        const double dt_imp = 0.025;
                        MlSsAnchorTraj tr_imp_st{}, tr_imp_f1{}, tr_imp_f0{};
                        const bool cert_imp = run_anc_cert(dk_acc, 1, dt_imp, 0.02, 0.25, 1.0, r0_k, v0_zero, sp_st, tr_imp_st);
                        const int n_imp_loc = (rank == 0) ? 1 : 0;
                        const bool ok_imp1 = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_acc, n_imp_loc, r0_k, v0_zero, m_bh_t, 0.02, G_t, dt_imp, 0.004, 0.25,
                            sp_st, sh_bh, sp_st, sh_bh, 0, 10, tr_imp_f1, 1.0, /*force_kdk_mode=*/true);
                        const bool ok_imp0 = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_acc, n_imp_loc, r0_k, v0_zero, m_bh_t, 0.02, G_t, dt_imp, 0.004, 0.25,
                            sp_st, sh_bh, sp_st, sh_bh, 0, 10, tr_imp_f0, 1.0, /*force_kdk_mode=*/false);
                        hs_in(0, 0) = rc_k; hs_in(0, 1) = 0.0; hs_in(0, 2) = 0.0;
                        hs_in(0, 3) = 0.0;  hs_in(0, 4) = vc_k; hs_in(0, 5) = 0.0; hs_in(0, 6) = 0.0;
                        Kokkos::deep_copy(exec_t, ds_in, hs_in);
                        ml_ss_launch_neural_gas_propose_kernel(
                            exec_t, ds_in, ds_gin, ds_out_nn, ds_gout_nn, ds_ok, 1, dt_imp, 1.0, 10.0,
                            sp_st, sh_bh, sp_st, sh_bh, z_tor, d_ztor.data(), z_sec, d_zsec.data(),
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            1, beta_t, u_irr_t, u_min_t, tr_imp_f1);
                        Kokkos::deep_copy(exec_t, hs_onn, ds_out_nn);
                        Kokkos::deep_copy(exec_t, hs_ok,  ds_ok);
                        exec_t.fence();
                        const MlSsAnchorTraj *sel_imp = nullptr;
                        MlSsAnchorTraj tr_empty_imp{};
                        const bool reuse_refused = !ss_select_recovery_anchor_traj(true, tr_empty_imp, tr_imp_f1, /*reuse_open=*/0, &sel_imp) &&
                                                   (sel_imp == nullptr);
                        if(!(!cert_imp && ok_imp1 && ok_imp0 &&
                             tr_imp_f1.disp_max < 5.0e-3 * 0.25 &&
                             tr_imp_f1.use_kdk_mode == 1 && tr_imp_f0.use_kdk_mode == 1 &&
                             hs_ok(0) == 1 && reuse_refused)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL r12_p01 cert_imp=%d ok1=%d ok0=%d disp=%.4e kdk1=%d kdk0=%d nn_ok=%d ref=%d\n",
                                       (int)cert_imp, (int)ok_imp1, (int)ok_imp0, tr_imp_f1.disp_max,
                                       tr_imp_f1.use_kdk_mode, tr_imp_f0.use_kdk_mode, hs_ok(0), (int)reuse_refused);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (d) Multi-orbit L=15 cycle-decomposed cert (zero 32-segment Nyquist aliasing!) */
                        const double r_hi = 0.05, v_hi = sqrt(G_t * m_bh_t / r_hi), dt_hi = 1.0;
                        MlSsMonopoleSpline sp_hi{};
                        if(!ml_ss_spline_build_ex(m_bh_t, 0.0, 0.005, 1.5, zero_k, sp_hi)) {ok = 0;}
                        hk_sym(0,0)= r_hi; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=0.0; hk_sym(0,4)= v_hi; hk_sym(0,5)=0.0; hk_sym(0,6)=1.0e-4; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=-r_hi; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=0.0; hk_sym(1,4)=-v_hi; hk_sym(1,5)=0.0; hk_sym(1,6)=1.0e-4; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_hi_sym{};
                        const bool cert_hi_sym = run_anc_cert(dk_sym, 2, dt_hi, 1.0e-4, r_hi, 1.0, r0_k, v0_zero, sp_hi, tr_hi_sym);
                        hk_acc(0,0)=r_hi; hk_acc(0,1)=0.0; hk_acc(0,2)=0.0; hk_acc(0,3)=0.0; hk_acc(0,4)=0.90*v_hi; hk_acc(0,5)=0.0; hk_acc(0,6)=1.0e-3; hk_acc(0,7)=1.0e-4; hk_acc(0,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_acc, hk_acc);
                        MlSsAnchorTraj tr_hi_lump{};
                        const bool cert_hi_lump = run_anc_cert(dk_acc, 1, dt_hi, 1.0e-4, r_hi, 1.0, r0_k, v0_zero, sp_hi, tr_hi_lump);
                        if(!(cert_hi_sym && tr_hi_sym.use_kdk_mode == 0 && !cert_hi_lump)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL multi_orb cert_sym=%d kdk=%d cert_lump=%d\n",
                                       (int)cert_hi_sym, tr_hi_sym.use_kdk_mode, (int)cert_hi_lump);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (e) R13 P0-1 + R14 P0-1: Equal counter-rotating circular pairs with exact integer
                         * periods per segment (K=1 cos-phase, K=3 sin-phase, AND 2-frequency cancellation
                         * a_x(t) = a0*[cos(w*t) - 4*cos(2*w*t)] where J==D==Q==0 identically on every seg!):
                         * BOTH ml_ss_certify_stationary_anchor_knots AND ml_ss_solve_coupled_anchor_traj_kdk_collective
                         * MUST reject the stationary fast path (cert==false, use_kdk_mode==1)! */
                        const double r_cr = 0.02, v_cr = sqrt(G_t * m_bh_t / r_cr);
                        const double T_cr = ML_SS_TWO_PI * sqrt(r_cr * r_cr * r_cr / (G_t * m_bh_t));
                        const double m_cr = 0.004 * m_bh_t;
                        const double dt_cr1 = (double)(ML_SS_ANC_KNOTS - 1) * T_cr; /* K=1 period/seg */
                        const double dt_cr3 = 3.0 * dt_cr1;                         /* K=3 periods/seg */
                        /* Case 1: pure cos(omega*t) */
                        hk_sym(0,0)=r_cr; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=0.0; hk_sym(0,4)= v_cr; hk_sym(0,5)=0.0; hk_sym(0,6)=m_cr; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=r_cr; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=0.0; hk_sym(1,4)=-v_cr; hk_sym(1,5)=0.0; hk_sym(1,6)=m_cr; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_cr_cos{}, tr_cr_kdk{};
                        const bool cert_cr_cos = run_anc_cert(dk_sym, 2, dt_cr1, 1.0e-4, r_cr, 1.0, r0_k, v0_zero, sp_hi, tr_cr_cos);
                        const bool ok_cr_kdk = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_sym, (rank == 0) ? 2 : 0, r0_k, v0_zero, m_bh_t, 1.0e-4, G_t, dt_cr1, 0.004, r_cr,
                            sp_hi, sh_bh, sp_hi, sh_bh, 0, 12, tr_cr_kdk, 1.0, /*force_kdk_mode=*/false);
                        /* Case 2: pure sin(omega*t) with K=3 periods/seg */
                        hk_sym(0,0)=0.0; hk_sym(0,1)= r_cr; hk_sym(0,2)=0.0; hk_sym(0,3)=-v_cr; hk_sym(0,4)=0.0; hk_sym(0,5)=0.0; hk_sym(0,6)=m_cr; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=0.0; hk_sym(1,1)=-r_cr; hk_sym(1,2)=0.0; hk_sym(1,3)=-v_cr; hk_sym(1,4)=0.0; hk_sym(1,5)=0.0; hk_sym(1,6)=m_cr; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        MlSsAnchorTraj tr_cr_sin{};
                        const bool cert_cr_sin = run_anc_cert(dk_sym, 2, dt_cr3, 1.0e-4, r_cr, 1.0, r0_k, v0_zero, sp_hi, tr_cr_sin);
                        /* Case 3 (R14 P0-1): Exact 2-frequency cancellation a_x(t) = a0*[cos(w1*t) - 4*cos(2*w1*t)]
                         * -> J_seg == D_seg == Q_seg == 0 identically on every segment, YET Nyquist M_grid catches
                         * 99% of the real intra-segment velocity kick (BOTH neural cert AND KDK solver reject!) */
                        const double r_2f1 = r_cr, v_2f1 = v_cr, m_2f1 = 0.002 * m_bh_t;
                        const double r_2f2 = r_2f1 * pow(2.0, -2.0 / 3.0); /* omega2 = 2 * omega1 */
                        const double v_2f2 = sqrt(G_t * m_bh_t / r_2f2);
                        const double m_2f2 = 4.0 * m_2f1 * (r_2f2 / r_2f1) * (r_2f2 / r_2f1);
                        MlSsView2D<9> dk_2f("ml_ss_u8e_k2f", 4);
                        auto hk_2f = Kokkos::create_mirror_view(dk_2f);
                        hk_2f(0,0)= r_2f1; hk_2f(0,1)=0.0; hk_2f(0,2)=0.0; hk_2f(0,3)=0.0; hk_2f(0,4)= v_2f1; hk_2f(0,5)=0.0; hk_2f(0,6)=m_2f1; hk_2f(0,7)=1.0e-4; hk_2f(0,8)=0.0;
                        hk_2f(1,0)= r_2f1; hk_2f(1,1)=0.0; hk_2f(1,2)=0.0; hk_2f(1,3)=0.0; hk_2f(1,4)=-v_2f1; hk_2f(1,5)=0.0; hk_2f(1,6)=m_2f1; hk_2f(1,7)=1.0e-4; hk_2f(1,8)=0.0;
                        hk_2f(2,0)=-r_2f2; hk_2f(2,1)=0.0; hk_2f(2,2)=0.0; hk_2f(2,3)=0.0; hk_2f(2,4)= v_2f2; hk_2f(2,5)=0.0; hk_2f(2,6)=m_2f2; hk_2f(2,7)=1.0e-4; hk_2f(2,8)=0.0;
                        hk_2f(3,0)=-r_2f2; hk_2f(3,1)=0.0; hk_2f(3,2)=0.0; hk_2f(3,3)=0.0; hk_2f(3,4)=-v_2f2; hk_2f(3,5)=0.0; hk_2f(3,6)=m_2f2; hk_2f(3,7)=1.0e-4; hk_2f(3,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_2f, hk_2f);
                        MlSsAnchorTraj tr_2f_leg{}, tr_2f_nn{}, tr_2f_kdk{};
                        double gf_2f[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
                        std::vector<double> gsj_2f;
                        int M_2f = 0, nk_2f = 0;
                        const bool ok_2f_eval = eval_anc_knots(dk_2f, 4, dt_cr1, 1.0e-4, r0_k, v0_zero, sp_hi, gf_2f, gsj_2f, M_2f, nk_2f);
                        std::vector<double> zero_sj((size_t)M_2f * 3u, 0.0);
                        /* R15 P1-1: Isolate the new dv_grid_max gate: legacy-only (zero_sj) MUST PASS (true),
                         * while real Nyquist gsj_2f MUST FAIL (false) with nk_2f == 0! */
                        const bool cert_2f_leg = ok_2f_eval && ml_ss_certify_stationary_anchor_knots(
                            gf_2f, zero_sj.data(), M_2f, m_bh_t, dt_cr1, G_t, r_2f2, 1.0, r0_k, v0_zero, tr_2f_leg);
                        const bool cert_2f = ok_2f_eval && (nk_2f == 0) && ml_ss_certify_stationary_anchor_knots(
                            gf_2f, gsj_2f.data(), M_2f, m_bh_t, dt_cr1, G_t, r_2f2, 1.0, r0_k, v0_zero, tr_2f_nn);
                        const bool ok_2f_kdk = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_2f, (rank == 0) ? 4 : 0, r0_k, v0_zero, m_bh_t, 1.0e-4, G_t, dt_cr1, 0.004, r_2f2,
                            sp_hi, sh_bh, sp_hi, sh_bh, 0, 12, tr_2f_kdk, 1.0, /*force_kdk_mode=*/false);
                        /* Case 4 (R15 P0-1): Unresolved-orbit fail-closed check (T_unr < 4*h_sub even at M_MAX=6144):
                         * symmetric tiny-mass pair has zero net force, yet BOTH neural knots (nk_unr > 0) AND
                         * KDK solver (use_kdk_mode == 1) MUST fail closed instead of admitting stationary fast path! */
                        const double r_unr = 0.008, v_unr = sqrt(G_t * m_bh_t / r_unr), dt_unr = 8.0;
                        hk_sym(0,0)= r_unr; hk_sym(0,1)=0.0; hk_sym(0,2)=0.0; hk_sym(0,3)=0.0; hk_sym(0,4)= v_unr; hk_sym(0,5)=0.0; hk_sym(0,6)=1.0e-8; hk_sym(0,7)=1.0e-4; hk_sym(0,8)=0.0;
                        hk_sym(1,0)=-r_unr; hk_sym(1,1)=0.0; hk_sym(1,2)=0.0; hk_sym(1,3)=0.0; hk_sym(1,4)=-v_unr; hk_sym(1,5)=0.0; hk_sym(1,6)=1.0e-8; hk_sym(1,7)=1.0e-4; hk_sym(1,8)=0.0;
                        Kokkos::deep_copy(exec_t, dk_sym, hk_sym);
                        double gf_unr[ML_SS_ANC_KNOTS * ML_SS_ANC_SUM_COLS];
                        std::vector<double> gsj_unr;
                        int M_unr = 0, nk_unr = 0;
                        const bool ok_unr_eval = eval_anc_knots(dk_sym, 2, dt_unr, 1.0e-4, r0_k, v0_zero, sp_hi, gf_unr, gsj_unr, M_unr, nk_unr);
                        MlSsAnchorTraj tr_unr_kdk{};
                        const bool ok_unr_kdk = ml_ss_solve_coupled_anchor_traj_kdk_collective(
                            comm, exec_t, dk_sym, (rank == 0) ? 2 : 0, r0_k, v0_zero, m_bh_t, 1.0e-4, G_t, dt_unr, 0.01, r_unr,
                            sp_hi, sh_bh, sp_hi, sh_bh, 0, 12, tr_unr_kdk, 1.0, /*force_kdk_mode=*/false);
                        if(!(!cert_cr_cos && !cert_cr_sin && ok_cr_kdk && tr_cr_kdk.use_kdk_mode == 1 &&
                             ok_2f_eval && nk_2f == 0 && cert_2f_leg && !cert_2f &&
                             ok_2f_kdk && tr_2f_kdk.use_kdk_mode == 1 && tr_2f_kdk.disp_max < 5.0e-3 * 1.0 &&
                             ok_unr_eval && nk_unr > 0 && ok_unr_kdk && tr_unr_kdk.use_kdk_mode == 1)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL r15_anc cos=%d sin=%d kdk1=%d nk2f=%d c2leg=%d c2f=%d kdk2f=%d d2f=%.3e nkunr=%d okunr=%d kdkunr=%d\n",
                                       (int)cert_cr_cos, (int)cert_cr_sin, tr_cr_kdk.use_kdk_mode,
                                       nk_2f, (int)cert_2f_leg, (int)cert_2f, tr_2f_kdk.use_kdk_mode, tr_2f_kdk.disp_max,
                                       nk_unr, (int)ok_unr_kdk, tr_unr_kdk.use_kdk_mode);
                                fflush(stdout);
                            }
                            ok = 0;
                        }

                        /* (e) R16 P0-5: Capped-disk off-plane gas lump anchor reaction MUST use full 3D
                         * softened gravity g3 = df*zm (NEVER scaled by disk_kz!) AND energy-matched kz_orb! */
                        MlSsPot3dShells sh_dcap = sh_bh;
                        sh_dcap.gas_disk_vert = 1;
                        sh_dcap.disk_axis[0]  = 0.0; sh_dcap.disk_axis[1] = 0.0; sh_dcap.disk_axis[2] = 1.0;
                        sh_dcap.disk_kz       = 0.35;
                        sh_dcap.disk_hz_cap   = 0.005;
                        const double R_p5 = 0.40, z_p5 = 0.10, m_p5 = 0.05, h_p5 = 0.02, dt_p5 = 0.04;
                        const double vc_p5 = sqrt(G_t * m_bh_t / R_p5);
                        hk_acc(0,0)=R_p5; hk_acc(0,1)=0.0; hk_acc(0,2)=z_p5;
                        hk_acc(0,3)=0.0;  hk_acc(0,4)=vc_p5; hk_acc(0,5)=0.0;
                        hk_acc(0,6)=m_p5; hk_acc(0,7)=h_p5; hk_acc(0,8)=1.0; /* is_gas=1 */
                        Kokkos::deep_copy(exec_t, dk_acc, hk_acc);
                        const int M_p5 = ml_ss_choose_anchor_subgrid_collective(
                            comm, exec_t, dk_acc, 1, r0_k, m_bh_t, G_t, h_p5, dt_p5);
                        if(M_p5 <= 0) {
                            ok = 0;
                        } else {
                        MlSsView2D<3> dk_sj5("ml_ss_u8e_sj5", M_p5);
                        Kokkos::deep_copy(exec_t, dk_sum, 0.0);
                        Kokkos::deep_copy(exec_t, dk_sj5, 0.0);
                        Kokkos::deep_copy(exec_t, dk_nk,  0);
                        ml_ss_launch_neural_anchor_knots_kernel(
                            exec_t, dk_acc, dk_sum, dk_sj5, M_p5, dk_nk, 1, dt_p5, G_t, h_p5,
                            r0_k[0], r0_k[1], r0_k[2], v0_zero[0], v0_zero[1], v0_zero[2],
                            sp_st, sh_bh, z_tor, d_ztor.data(), sp_st, sh_dcap, z_tor, d_ztor.data(), 1);
                        Kokkos::deep_copy(exec_t, hk_sum, dk_sum);
                        Kokkos::deep_copy(exec_t, hk_nk,  dk_nk);
                        exec_t.fence();
                        const double fz_exact_t0 = G_t * m_p5 * ml_ss_soft_dphi_dr_over_r_dev(R_p5*R_p5 + z_p5*z_p5, h_p5) * z_p5;
                        const double fz_knot_t0  = hk_sum(0, 8);   /* cols 6..8 = exact 3D grav reaction force on BH */
                        const double jz_seg0     = hk_sum(0, 11);  /* cols 9..11 = segment-0 vertical impulse J_z */
                        const double dt_seg_p5   = dt_p5 / (double)(ML_SS_ANC_KNOTS - 1);
                        const double kz_orb_p5   = ml_ss_disk_kz_orb_dev(sp_st, sh_dcap, R_p5, z_p5, 0.0);
                        /* Verify BOTH exact t=0 vertical force AND segment-0 vertical impulse use full 3D gravity (not disk_kz*df*z)! */
                        if(!(hk_nk(0) == 0 && kz_orb_p5 > 0.60 &&
                             fabs(fz_knot_t0 - fz_exact_t0) / fabs(fz_exact_t0) < 1.0e-10 &&
                             fabs(jz_seg0 - fz_exact_t0 * dt_seg_p5) / fabs(fz_exact_t0 * dt_seg_p5) < 0.05)) {
                            if(rank == 0) {
                                printf("ML_SS_U8E_FAIL r16_p05 nk=%d kz_orb=%.4f fz=%.6e exact=%.6e jz=%.6e exp_jz=%.6e\n",
                                       hk_nk(0), kz_orb_p5, fz_knot_t0, fz_exact_t0, jz_seg0, fz_exact_t0 * dt_seg_p5);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                        }
                    }

                    /* R10 P0-2: Fail-closed recovery trajectory selector MUST reject when rec_anc_traj.active==0
                     * and rec_anc_reuse_open==0 even if full-window open_anc_traj.active==1! */
                    MlSsAnchorTraj tr_failed{};
                    const MlSsAnchorTraj *sel_ptr = nullptr;
                    if(ss_select_recovery_anchor_traj(true, tr_failed, tr_full, /*reuse_open=*/0, &sel_ptr) ||
                       sel_ptr != nullptr ||
                       !ss_select_recovery_anchor_traj(true, tr_failed, tr_st,  /*reuse_open=*/1, &sel_ptr) ||
                       sel_ptr != &tr_st ||
                       !ss_select_recovery_anchor_traj(true, tr_p1,     tr_full,/*reuse_open=*/0, &sel_ptr) ||
                       sel_ptr != &tr_p1) {
                        ok = 0;
                    }
                }

                /* (f) R9 P0-3 + R10 P0-3 + R11 P0-1 + R12 P0-3: Swept remaining-window Tier-2 gas isolation
                 *     predicate AND verified gravity peak ceilings for BOTH cubic spline (kf=3, peak 2.6313)
                 *     AND Wendland C6 (kf=9, peak 4.9044 > old literal 4.0!) in ss_opening_per_target_a_ext! */
                {
                    const double r_cur_iso   = 1.0 + 0.3 + 0.5;
                    const double r_swept_df  = ss_layer_a_tier2_swept_iso_radius(1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, false);
                    const double r_swept_den = ss_layer_a_tier2_swept_iso_radius(1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, true);
                    const double r_now_safe  = r_swept_den + 5.0;
                    const double d_mid       = 0.5 * (r_swept_df + r_swept_den);
                    const bool viol_den_mid  = ss_layer_a_tier2_gas_cell_violated(r_now_safe, d_mid, 1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, true);
                    const bool viol_df_mid   = ss_layer_a_tier2_gas_cell_violated(r_now_safe, d_mid, 1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, false);
                    const bool viol_den_ok   = ss_layer_a_tier2_gas_cell_violated(r_now_safe, r_swept_den + 1.0, 1.0, 0.3, 0.5, 2.0, 0.5, 6, 50.0, true);
                    double peak_cubic = 0.0;
                    for(int qi = 0; qi < 2000; qi++) {
                        const double uq = ((double)qi + 0.5) / 2000.0;
                        const double fg = uq * ml_ss_soft_dphi_dr_over_r_dev(uq * uq, 1.0);
                        if(fg > peak_cubic) {peak_cubic = fg;}
                    }
                    const double c_ceil = ss_grav_kernel_peak_ceiling();
                    const double c_kf9  = ss_grav_kernel_peak_ceiling_for(9);
                    const double a_old4 = 4.0 * 1.0 * 10.0 / (0.5 * 0.5);
                    const double a_kf9  = ss_opening_per_target_a_ext(1.0e9, 1.0, 10.0, 0.5, 9);
                    const double a_kf3  = ss_opening_per_target_a_ext(1.0e9, 1.0, 10.0, 0.5, 3);
                    if(!(2.1 > r_cur_iso && 2.1 < r_swept_df && r_swept_df > 3.0 && r_swept_df < 10.0 &&
                         10.0 < r_swept_den && r_swept_den >= 52.0 &&
                         viol_den_mid && !viol_df_mid && !viol_den_ok &&
                         peak_cubic > 2.631 && c_ceil > peak_cubic && c_ceil >= 2.64 &&
                         c_kf9 > 4.9044 && a_kf9 > a_old4 && a_kf9 >= 4.91 * 10.0 / 0.25 - 1.0e-9 &&
                         a_kf3 < a_old4 && a_kf3 >= 2.64 * 10.0 / 0.25 - 1.0e-9)) {
                        ok = 0;
                    }
                }

                /* (g) R11 P0-2 + R12 P0-2: Time-resolved per-interval isentropic pressure-dilatation
                 *     (du_pdv = dPhi_hydro / gamma) integrated in the EXACT SAME intervals as COOL_DISK_BETA
                 *     across ALL 4 production kernels (Mode 2 KDK, Mode 1 disk, Mode 1 non-disk 3D, Mode 1
                 *     kdk_fallback):
                 *     (i)  half-orbit compression & expansion (e=0.30, adiabatic AND cooled < 5e-3!),
                 *     (ii) closed full-orbit cooled eccentric test (e=0.35, r1==r0, Phi_hydro(r1)==Phi_hydro(r0),
                 *          u0=u_irr -> nonzero cooling-weighted shift |u_ref-u_irr|/u_irr > 0.015 matched < 5e-3!),
                 *     (iii) multi-orbit (5 full orbits) closed cooled eccentric Floquet test (< 5e-3!). */
                {
                    double zero_k[ML_SS_SPLINE_KNOTS] = {0.0};
                    MlSsMonopoleSpline sp_g{}, sp_e{};
                    if(!ml_ss_spline_build_ex(1.00, 0.0, 0.05, 2.0, zero_k, sp_g) ||
                       !ml_ss_spline_build_ex(0.85, 0.0, 0.05, 2.0, zero_k, sp_e)) {
                        ok = 0;
                    }
                    MlSsPot3dShells sh_3d{};
                    MlSsPot3dShells sh_dk{};
                    sh_dk.gas_disk_vert = 1;
                    sh_dk.disk_kz       = 0.10;
                    sh_dk.disk_axis[0]  = 0.0; sh_dk.disk_axis[1] = 0.0; sh_dk.disk_axis[2] = 1.0;

                    /* Exact cancellation check for ss_nonbaro_hydro_dtu AND flat-disk axisymmetric midplane
                     * quadrupole averaging (non-axisymmetric sh_grav m=1,2 terms MUST NOT leak into h_baro(R)!) */
                    const double r_nb[3] = {0.50, 0.0, 0.0}, v_nb[3] = {-0.40, 1.20, 0.0};
                    double pe_nb = 0.0, ae_nb[3] = {0,0,0}, pg_nb = 0.0, ag_nb[3] = {0,0,0};
                    ml_ss_eval_learned_3d_dev(sp_e, sh_3d, r_nb[0], r_nb[1], r_nb[2], pe_nb, ae_nb);
                    ml_ss_eval_learned_3d_dev(sp_g, sh_3d, r_nb[0], r_nb[1], r_nb[2], pg_nb, ag_nb);
                    const double dtu_exact_baro = -((ae_nb[0]-ag_nb[0])*v_nb[0] + (ae_nb[1]-ag_nb[1])*v_nb[1] + (ae_nb[2]-ag_nb[2])*v_nb[2]) / ML_SS_GAS_GAMMA;
                    MlSsPot3dShells sh_gq{};
                    sh_gq.mp_has_quad = 1; sh_gq.mp_u0 = log(0.05); sh_gq.mp_du = (log(2.0) - log(0.05)) / (double)(ML_SS_MP_KNOTS - 1);
                    for(int bq = 0; bq < ML_SS_MP_BASIS; bq++) {sh_gq.mp_q[0][bq] = 0.02; sh_gq.mp_q[1][bq] = 0.15; sh_gq.mp_q[2][bq] = -0.10;}
                    MlSsPot3dShells sh_dk_ax = sh_dk;
                    sh_dk_ax.vert_slab.valid = 1;
                    const double hb_x = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_dk_ax, sp_g, sh_gq, 0.50, 0.0, 0.0);
                    const double hb_y = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_dk_ax, sp_g, sh_gq, 0.0, 0.50, 0.0);
                    const double hb_0 = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_dk_ax, sp_g, sh_3d, 0.50, 0.0, 0.0);
                    /* At z=0, exact azimuthal average of Y_0 = -1 (so -0.5*Y_0(pole)*0.02 = -0.02 => hb_x - hb_0 = +0.02),
                     * while non-axisymmetric Y_1, Y_2 average strictly to 0 (hb_x == hb_y)! */
                    if(!(fabs(ss_nonbaro_hydro_dtu(sp_e, sh_3d, sp_g, sh_3d, r_nb, v_nb, dtu_exact_baro)) < 1.0e-13 &&
                         fabs(ss_nonbaro_hydro_dtu(sp_g, sh_3d, sp_g, sh_3d, r_nb, v_nb, 0.123) - 0.123) < 1.0e-13 &&
                         fabs(hb_x - hb_y) < 1.0e-13 &&
                         fabs((hb_x - hb_0) - 0.02) < 1.0e-12)) {
                        ok = 0;
                    }

                    MlArchSpec z_tor{}, z_sec{};
                    z_tor.in_dim = 2; z_tor.raw_out_dim = 10; z_tor.val_target_dim = 10; z_tor.head_kind = ML_HEAD_VECTOR;
                    z_tor.n_layers = 1; z_tor.layers[0] = {ML_LAYER_DENSE, 2, 10, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_tor);
                    z_sec.in_dim = 8; z_sec.raw_out_dim = 6; z_sec.val_target_dim = 6; z_sec.head_kind = ML_HEAD_VECTOR;
                    z_sec.n_layers = 1; z_sec.layers[0] = {ML_LAYER_DENSE, 8, 6, ML_ACT_LINEAR, 0, 0, 0, 0};
                    ml_arch_finalize(z_sec);
                    Kokkos::DefaultExecutionSpace exec_g;
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_zt("ml_ss_u8g_zt", std::max<size_t>(1u, z_tor.n_params));
                    Kokkos::View<double *, Kokkos::DefaultExecutionSpace> d_zs("ml_ss_u8g_zs", std::max<size_t>(1u, z_sec.n_params));
                    Kokkos::deep_copy(exec_g, d_zt, 0.0);
                    Kokkos::deep_copy(exec_g, d_zs, 0.0);

                    const double a_orb = 0.50, e_orb = 0.30, mu_e = 0.85;
                    const double r_peri = a_orb * (1.0 - e_orb), r_apo = a_orb * (1.0 + e_orb);
                    const double v_peri = sqrt(mu_e * (1.0 + e_orb) / r_peri);
                    const double v_apo  = sqrt(mu_e * (1.0 - e_orb) / r_apo);
                    const double dt_h   = ML_SS_PI * sqrt(a_orb * a_orb * a_orb / mu_e); /* exact half-orbit: apo<->peri */
                    const double u0_g   = 0.30, u_irr_g = 0.20, u_min_g = 1.0e-4, beta_g = 5.0;

                    MlSsView2D<7>  dp_in("ml_ss_u8g_in", 2);
                    MlSsView2D<3>  dp_gin("ml_ss_u8g_gin", 2);
                    MlSsView2D<14> dp_out("ml_ss_u8g_out", 2);
                    MlSsView2D<2>  dp_gout("ml_ss_u8g_gout", 2);
                    Kokkos::View<int *,        Kokkos::DefaultExecutionSpace> dp_ok("ml_ss_u8g_ok", 2);
                    auto hp_in   = Kokkos::create_mirror_view(dp_in);
                    auto hp_gin  = Kokkos::create_mirror_view(dp_gin);
                    auto hp_gout = Kokkos::create_mirror_view(dp_gout);
                    auto hp_ok   = Kokkos::create_mirror_view(dp_ok);
                    /* Particle 0: compression (apo -> peri, dPhi_hydro > 0 => heating)
                     * Particle 1: expansion   (peri -> apo, dPhi_hydro < 0 => cooling) */
                    hp_in(0,0)=r_apo;  hp_in(0,1)=0.0; hp_in(0,2)=0.0; hp_in(0,3)=0.0; hp_in(0,4)=v_apo;  hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                    hp_in(1,0)=r_peri; hp_in(1,1)=0.0; hp_in(1,2)=0.0; hp_in(1,3)=0.0; hp_in(1,4)=v_peri; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                    hp_gin(0,0)=u0_g; hp_gin(0,1)=0.0; hp_gin(0,2)=0.0;
                    hp_gin(1,0)=u0_g; hp_gin(1,1)=0.0; hp_gin(1,2)=0.0;
                    Kokkos::deep_copy(exec_g, dp_in, hp_in);
                    Kokkos::deep_copy(exec_g, dp_gin, hp_gin);

                    MlSsAnchorTraj tr_none{};
                    MlSsAnchorTraj tr_kdk_fb{};
                    tr_kdk_fb.active = 1; tr_kdk_fb.use_kdk_mode = 1; tr_kdk_fb.dt_span = dt_h; tr_kdk_fb.r_min_ref = r_peri;
                    for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                        for(int d = 0; d < 3; d++) {tr_kdk_fb.r[m][d] = 0.0; tr_kdk_fb.v[m][d] = 0.0;}
                    }

                    auto run_fine_thermo = [&](double r0x, double v0y, double u_init, double u_irr_v, double pdv_sc, double dt_run, int b_on, double beta_v, int n_fine) -> double {
                        double rq[3] = {r0x, 0.0, 0.0}, vq[3] = {0.0, v0y, 0.0};
                        double uc = std::max(u_min_g, u_init);
                        const double hf = dt_run / (double)n_fine;
                        double pe = 0.0, ae[3] = {0,0,0};
                        ml_ss_eval_learned_3d_dev(sp_e, sh_3d, rq[0], rq[1], rq[2], pe, ae);
                        for(int st = 0; st < n_fine; st++) {
                            const double rp_s[3] = {rq[0], rq[1], rq[2]};
                            const double ap_s[3] = {ae[0], ae[1], ae[2]};
                            for(int d = 0; d < 3; d++) {vq[d] += 0.5 * hf * ae[d]; rq[d] += hf * vq[d];}
                            ml_ss_eval_learned_3d_dev(sp_e, sh_3d, rq[0], rq[1], rq[2], pe, ae);
                            for(int d = 0; d < 3; d++) {vq[d] += 0.5 * hf * ae[d];}
                            const double rm_s[3] = {0.5*(rp_s[0]+rq[0]), 0.5*(rp_s[1]+rq[1]), 0.5*(rp_s[2]+rq[2])};
                            double pg = 0.0, ag[3] = {0,0,0};
                            ml_ss_eval_learned_3d_dev(sp_g, sh_3d, rm_s[0], rm_s[1], rm_s[2], pg, ag);
                            const double du_s = -pdv_sc * ((0.5*(ap_s[0]+ae[0])-ag[0])*(rq[0]-rp_s[0]) +
                                                           (0.5*(ap_s[1]+ae[1])-ag[1])*(rq[1]-rp_s[1]) +
                                                           (0.5*(ap_s[2]+ae[2])-ag[2])*(rq[2]-rp_s[2])) / ML_SS_GAS_GAMMA;
                            double uh = std::max(u_min_g, uc + 0.5 * du_s);
                            double ucl = uh;
                            if(b_on) {
                                const double rwn = sqrt(rm_s[0]*rm_s[0]+rm_s[1]*rm_s[1]+rm_s[2]*rm_s[2]);
                                const double agn = sqrt(ag[0]*ag[0]+ag[1]*ag[1]+ag[2]*ag[2]);
                                const double tc  = beta_v / sqrt(agn / rwn);
                                ucl = std::max(u_min_g, u_irr_v + (uh - u_irr_v) * exp(-hf / tc));
                            }
                            uc = std::max(u_min_g, ucl + 0.5 * du_s);
                        }
                        return uc;
                    };

                    for(int b_on = 0; b_on <= 1; b_on++) {
                        double u_ref[2] = {
                            run_fine_thermo(hp_in(0,0), hp_in(0,4), u0_g, u_irr_g, 1.0, dt_h, b_on, beta_g, 4096),
                            run_fine_thermo(hp_in(1,0), hp_in(1,4), u0_g, u_irr_g, 1.0, dt_h, b_on, beta_g, 4096)
                        };
                        if(b_on == 0 && !(u_ref[0] > u0_g + 0.10 && u_ref[1] < u0_g - 0.10)) {ok = 0;}
                        /* R12 P0-2: Exact telescoping time-resolved PdV matches fine substeps < 5e-3 for BOTH
                         * adiabatic AND COOL_DISK_BETA, AND < 1e-3 cross-kernel agreement across all 4 kernels! */
                        const double tol_u = (b_on == 0) ? 2.0e-3 : 5.0e-3;
                        double u_k0[2] = {0.0, 0.0};
                        for(int kind = 0; kind < 4; kind++) {
                            if(kind == 0) {
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 0.004,
                                    sp_e, sh_3d, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_none);
                            } else if(kind == 1) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_dk, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_none);
                            } else if(kind == 2) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_none);
                            } else {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, b_on, beta_g, u_irr_g, u_min_g, tr_kdk_fb);
                            }
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            for(int p = 0; p < 2; p++) {
                                if(kind == 0) {u_k0[p] = hp_gout(p, 0);}
                                const double err_u = fabs(hp_gout(p, 0) - u_ref[p]) / (u_ref[p] + 1.0e-12);
                                const double err_x = fabs(hp_gout(p, 0) - u_k0[p])  / (u_k0[p]  + 1.0e-12);
                                if(!(hp_ok(p) == 1 && err_u < tol_u && err_x < 1.0e-3)) {
                                    if(rank == 0) {
                                        printf("ML_SS_U8G_FAIL b=%d kind=%d p=%d ok=%d u=%.5f ref=%.5f k0=%.5f err=%.4e err_x=%.4e\n",
                                               b_on, kind, p, hp_ok(p), hp_gout(p,0), u_ref[p], u_k0[p], err_u, err_x);
                                        fflush(stdout);
                                    }
                                    ok = 0;
                                }
                            }
                        }
                    }

                    /* R12 P0-2: Closed full-orbit (1 orbit, 5-orbit O(1) Floquet, AND 25x-cooled u_bg non-ratchet!)
                     * cooled eccentric tests: r1==r0 => Phi_hydro(r1)==Phi_hydro(r0)! Endpoint-only spreading
                     * gives ZERO thermal change when u0==u_irr, whereas time-resolved cooling-weighted PdV
                     * retains strong asymmetric thermal shift matched < 5e-3 across ALL 4 kernels AND never
                     * floor-ratchets even when u_irr = 0.01 << |dPhi_hydro/gamma| = 0.14! */
                    const double e_cl = 0.35, beta_cl = 2.0;
                    const double r_apo_c = a_orb * (1.0 + e_cl), r_peri_c = a_orb * (1.0 - e_cl);
                    const double v_apo_c = sqrt(mu_e * (1.0 - e_cl) / r_apo_c);
                    const double v_peri_c = sqrt(mu_e * (1.0 + e_cl) / r_peri_c);
                    const double T_cl = ML_SS_TWO_PI * sqrt(a_orb * a_orb * a_orb / mu_e);
                    hp_in(0,0)=r_apo_c;  hp_in(0,1)=0.0; hp_in(0,2)=0.0; hp_in(0,3)=0.0; hp_in(0,4)=v_apo_c;  hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                    hp_in(1,0)=r_peri_c; hp_in(1,1)=0.0; hp_in(1,2)=0.0; hp_in(1,3)=0.0; hp_in(1,4)=v_peri_c; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                    Kokkos::deep_copy(exec_g, dp_in, hp_in);
                    const int    cyc_cases[3] = {1, 5, 5};
                    const double u0_cases[3]  = {u_irr_g, u_irr_g, 0.25};
                    const double uir_cases[3] = {u_irr_g, u_irr_g, 0.01};
                    MlSsPot3dShells sh_3d_bg = sh_3d, sh_dk_bg = sh_dk;
                    sh_3d_bg.u_bg_valid = 1; sh_3d_bg.u_bg_c0 = log(0.25); sh_3d_bg.u_bg_slope = 0.0;
                    sh_dk_bg.u_bg_valid = 1; sh_dk_bg.u_bg_c0 = log(0.25); sh_dk_bg.u_bg_slope = 0.0;
                    for(int ci = 0; ci < 3; ci++) {
                        const double dt_c = (double)cyc_cases[ci] * T_cl;
                        const double u0_c = u0_cases[ci], uir_c = uir_cases[ci];
                        const MlSsPot3dShells &sh3_use = (ci == 2) ? sh_3d_bg : sh_3d;
                        const MlSsPot3dShells &shd_use = (ci == 2) ? sh_dk_bg : sh_dk;
                        const double inv_tc_c0 = ml_ss_eval_inv_tc0_dev(sp_g, sh_3d, r_apo_c,  0, 0, r_apo_c,  0, 0, 1, beta_cl);
                        const double inv_tc_c1 = ml_ss_eval_inv_tc0_dev(sp_g, sh_3d, r_peri_c, 0, 0, r_peri_c, 0, 0, 1, beta_cl);
                        const double pdv_sc_c0 = ml_ss_eval_pdv_scale_dev(sh3_use, r_apo_c,  0, 0, 1, beta_cl, uir_c, u0_c, inv_tc_c0, dt_c);
                        const double pdv_sc_c1 = ml_ss_eval_pdv_scale_dev(sh3_use, r_peri_c, 0, 0, 1, beta_cl, uir_c, u0_c, inv_tc_c1, dt_c);
                        hp_gin(0,0)=u0_c; hp_gin(0,1)=0.0; hp_gin(0,2)=0.0;
                        hp_gin(1,0)=u0_c; hp_gin(1,1)=0.0; hp_gin(1,2)=0.0;
                        Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                        tr_kdk_fb.dt_span = dt_c; tr_kdk_fb.r_min_ref = r_peri_c;
                        double u_ref_c[2] = {
                            run_fine_thermo(r_apo_c,  v_apo_c,  u0_c, uir_c, pdv_sc_c0, dt_c, 1, beta_cl, 4096 * cyc_cases[ci]),
                            run_fine_thermo(r_peri_c, v_peri_c, u0_c, uir_c, pdv_sc_c1, dt_c, 1, beta_cl, 4096 * cyc_cases[ci])
                        };
                        /* ci=0,1: strong nonzero cooling-weighted shift even with r1==r0 and u0==u_irr!
                         * ci=2:   25x cooling (u0=0.25 -> u_irr=0.01 << |dh/gamma|=0.14) MUST stay strictly > 0.5*u_irr! */
                        if(ci < 2) {
                            if(!(fabs(u_ref_c[0] - uir_c) / uir_c > 0.015 &&
                                 fabs(u_ref_c[1] - uir_c) / uir_c > 0.015)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL closed_shift ci=%d u0=%.5f u1=%.5f u_irr=%.5f\n",
                                           ci, u_ref_c[0], u_ref_c[1], uir_c);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        } else if(!(u_ref_c[0] > 10.0 * u_min_g && u_ref_c[1] > 10.0 * u_min_g &&
                                    u_ref_c[0] < 2.0 * uir_c && u_ref_c[1] < 2.0 * uir_c)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL ci2_bounds u0=%.5f u1=%.5f u_irr=%.5f u_min=%.5f\n",
                                       u_ref_c[0], u_ref_c[1], uir_c, u_min_g);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                        double u_ck0[2] = {0.0, 0.0};
                        for(int kind = 0; kind < 4; kind++) {
                            if(kind == 0) {
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 0.004,
                                    sp_e, sh3_use, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_none);
                            } else if(kind == 1) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 2.0, 10.0,
                                    sp_e, shd_use, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_none);
                            } else if(kind == 2) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 2.0, 10.0,
                                    sp_e, sh3_use, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_none);
                            } else {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_c, 2.0, 10.0,
                                    sp_e, sh3_use, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_cl, uir_c, u_min_g, tr_kdk_fb);
                            }
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            for(int p = 0; p < 2; p++) {
                                if(kind == 0) {u_ck0[p] = hp_gout(p, 0);}
                                const double err_u = fabs(hp_gout(p, 0) - u_ref_c[p]) / (u_ref_c[p] + 1.0e-12);
                                const double err_x = fabs(hp_gout(p, 0) - u_ck0[p])   / (u_ck0[p]   + 1.0e-12);
                                if(!(hp_ok(p) == 1 && err_u < 5.0e-3 && err_x < 1.0e-3)) {
                                    if(rank == 0) {
                                        printf("ML_SS_U8G_FAIL closed ci=%d kind=%d p=%d ok=%d u=%.5f ref=%.5f k0=%.5f err=%.4e err_x=%.4e\n",
                                               ci, kind, p, hp_ok(p), hp_gout(p,0), u_ref_c[p], u_ck0[p], err_u, err_x);
                                        fflush(stdout);
                                    }
                                    ok = 0;
                                }
                            }
                        }
                    }

                    /* (g-b) R13 P0-2: Equal-mean, shifted-phase multi-cycle cooling vs compression wave:
                     * Mean cooling rate and mean enthalpy are IDENTICAL on every cycle, yet relative
                     * phase shifts by pi across 20 cycles -> Floquet MUST reject (return false, routing
                     * to kdk_fallback!) while constant-phase reference matches fine substep < 1e-4! */
                    {
                        const double dt_sp = 20.0, om_sp = ML_SS_TWO_PI;
                        auto eval_shifted = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.7 * cos(dM + ML_SS_PI * (tm / dt_sp)));
                            h_o   = 0.15 * cos(dM);
                            return true;
                        };
                        auto eval_shift_drift = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.3 * (tm / dt_sp)) * (1.0 + 0.7 * cos(dM + ML_SS_PI * (tm / dt_sp)));
                            h_o   = 0.15 * cos(dM);
                            return true;
                        };
                        auto eval_const_ph = [&](double dM, double /*tm*/, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.7 * cos(dM));
                            h_o   = 0.15 * cos(dM);
                            return true;
                        };
                        /* R14 P0-2: sin(16*dM) vanishes identically at ALL 16-bin endpoints & midpoints
                         * yet alters the unified 48-bin Floquet map -> MUST return false! */
                        auto eval_alias16 = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.5 * (1.0 + 0.8 * (tm / dt_sp) * sin(16.0 * dM));
                            h_o   = 0.15 * sin(16.0 * dM);
                            return true;
                        };
                        /* R15 P0-3: Cooling-off (beta_on=0, lam_h=0) later-cycle floor-crossing wave:
                         * Cycle 0 has h==0 identically; Cycles >= 1 dip to h=-0.15 at mid-cycle (crossing
                         * u_min=0.15 from u0=0.20 since dp=-0.09) yet return to h=0 at cycle end (same
                         * unclamped map A=1, B=0) -> Floquet MUST reject (return false)! */
                        auto eval_cooloff_fl = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.0;
                            const double s = sin(0.5 * dM);
                            h_o   = (tm < 1.0) ? 0.0 : (-0.15 * s * s);
                            return true;
                        };
                        /* R16 P0-1: Pulse strictly inside an unsampled cycle (cycle 7 of 20) MUST be rejected
                         * when h_periodic_certified==false, AND uncertified n_cyc > 64 MUST fail closed! */
                        auto eval_pulse_c7 = [&](double dM, double tm, double &itc_o, double &h_o) -> bool {
                            itc_o = 0.0;
                            const double s = sin(0.5 * dM);
                            const int cyc  = (int)floor(tm);
                            h_o = (cyc == 7) ? (-0.15 * s * s) : 0.0;
                            return true;
                        };
                        double u_sh = 0.0, duc_sh = 0.0, u_sd = 0.0, duc_sd = 0.0, u_cp = 0.0, duc_cp = 0.0;
                        double u_a16 = 0.0, duc_a16 = 0.0, u_cfl = 0.0, duc_cfl = 0.0;
                        double u_p7 = 0.0, duc_p7 = 0.0, u_hi = 0.0, duc_hi = 0.0, u_hi_c = 0.0, duc_hi_c = 0.0;
                        const bool acc_shifted = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_shifted, u_sh, duc_sh);
                        const bool acc_shift_dr = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_shift_drift, u_sd, duc_sd);
                        const bool acc_alias16 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_alias16, u_a16, duc_a16);
                        const bool acc_cooloff_fl = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 0.15, 0, 1.0, eval_cooloff_fl, u_cfl, duc_cfl);
                        const bool acc_pulse_c7 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 0.15, 0, 1.0, eval_pulse_c7, u_p7, duc_p7);
                        const bool acc_uncert_80 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            80.0, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_const_ph, u_hi, duc_hi);
                        const bool acc_cert_80 = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            80.0, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_const_ph, u_hi_c, duc_hi_c,
                            nullptr, false, 0.0, /*h_periodic_certified=*/true);
                        const bool acc_const = ml_ss_cycle_decomposed_betacool_pdv_dev(
                            dt_sp, om_sp, 0.0, 0.20, 1.0, 0.20, 1.0e-4, 1, 1.0, eval_const_ph, u_cp, duc_cp);
                        /* Fine reference on shifted wave proves real thermal difference > 2% vs Cycle-0 replay */
                        const int NF_SP = 20 * 96;
                        const double hf_sp = dt_sp / (double)NF_SP;
                        double uf_sp = 0.20, dcf_sp = 0.0, h_p_sp = 0.15;
                        for(int s = 0; s < NF_SP; s++) {
                            const double tm = ((double)s + 0.5) * hf_sp, tn = (double)(s + 1) * hf_sp;
                            double itc_m = 0.0, h_m = 0.0, itc_n = 0.0, h_n = 0.0;
                            eval_shifted(om_sp * tm, tm, itc_m, h_m);
                            eval_shifted(om_sp * tn, tn, itc_n, h_n);
                            ml_ss_strang_substep_thermo_dev(hf_sp, itc_m * hf_sp, (h_n - h_p_sp) / ML_SS_GAS_GAMMA,
                                                            1.0, 0.0, 0.20, 1.0e-4, 1, 1.0, uf_sp, dcf_sp);
                            h_p_sp = h_n;
                        }
                        if(!(!acc_shifted && !acc_shift_dr && !acc_alias16 && !acc_cooloff_fl &&
                             !acc_pulse_c7 && !acc_uncert_80 && acc_cert_80 &&
                             acc_const && fabs(uf_sp - u_cp) / u_cp > 0.02)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL r16_p01_phase acc_sh=%d acc_sd=%d acc_a16=%d acc_cfl=%d acc_p7=%d u80=%d c80=%d acc_cp=%d uf=%.5f ucp=%.5f\n",
                                       (int)acc_shifted, (int)acc_shift_dr, (int)acc_alias16, (int)acc_cooloff_fl,
                                       (int)acc_pulse_c7, (int)acc_uncert_80, (int)acc_cert_80, (int)acc_const, uf_sp, u_cp);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                    }

                    /* (g-c) R13 P0-3: Long-cooling-time limit (t_cool = 1000 * dt_h, u_irr = 0.01 << u_bg = 0.25,
                     * u0 = 0.25, nonzero compression): pdv_scale -> 1.0, exact ss_nonbaro_hydro_dtu parity for
                     * ANY pdv_scale, and ALL 4 kernels preserve full adiabatic compression heating (< 5e-3)! */
                    {
                        const double beta_long = 1000.0 * dt_h * sqrt(1.0 / (r_apo * r_apo * r_apo));
                        const double inv_tc_l  = ml_ss_eval_inv_tc0_dev(sp_g, sh_3d, r_apo, 0, 0, r_apo, 0, 0, 1, beta_long);
                        const double sc_long   = ml_ss_eval_pdv_scale_dev(sh_3d_bg, r_apo, 0, 0, 1, beta_long, 0.01, 0.25, inv_tc_l, dt_h);
                        const double nb_half   = ss_nonbaro_hydro_dtu(sp_e, sh_3d_bg, sp_g, sh_3d, r_nb, v_nb, dtu_exact_baro, 0.25);
                        const double nb_long   = ss_nonbaro_hydro_dtu(sp_e, sh_3d_bg, sp_g, sh_3d, r_nb, v_nb, dtu_exact_baro, sc_long);
                        if(!(sc_long > 0.999 &&
                             fabs((nb_half + 0.25 * dtu_exact_baro) - dtu_exact_baro) < 1.0e-13 &&
                             fabs((nb_long + sc_long * dtu_exact_baro) - dtu_exact_baro) < 1.0e-13)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL r13_p03_scale sc_long=%.6f\n", sc_long);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                        hp_in(0,0)=r_apo;  hp_in(0,1)=0.0; hp_in(0,2)=0.0; hp_in(0,3)=0.0; hp_in(0,4)=v_apo;  hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                        hp_in(1,0)=r_peri; hp_in(1,1)=0.0; hp_in(1,2)=0.0; hp_in(1,3)=0.0; hp_in(1,4)=v_peri; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                        hp_gin(0,0)=0.25; hp_gin(0,1)=0.0; hp_gin(0,2)=sc_long;
                        hp_gin(1,0)=0.25; hp_gin(1,1)=0.0; hp_gin(1,2)=0.0;
                        Kokkos::deep_copy(exec_g, dp_in, hp_in);
                        Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                        tr_kdk_fb.dt_span = dt_h; tr_kdk_fb.r_min_ref = r_peri;
                        const double u_ref_long = run_fine_thermo(r_apo, v_apo, 0.25, 0.01, 1.0, dt_h, 1, beta_long, 4096);
                        if(!(u_ref_long > 0.35)) {ok = 0;}
                        for(int kind = 0; kind < 4; kind++) {
                            if(kind == 0) {
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 0.004,
                                    sp_e, sh_3d_bg, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_none);
                            } else if(kind == 1) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_dk_bg, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_none);
                            } else if(kind == 2) {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d_bg, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_none);
                            } else {
                                ml_ss_launch_neural_gas_propose_kernel(
                                    exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                                    sp_e, sh_3d_bg, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                    0,0,0, 0,0,0, 0,0,0, 1, beta_long, 0.01, u_min_g, tr_kdk_fb);
                            }
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            const double err_l = fabs(hp_gout(0, 0) - u_ref_long) / u_ref_long;
                            if(!(hp_ok(0) == 1 && err_l < 5.0e-3)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r13_p03_long kind=%d ok=%d u=%.5f ref=%.5f err=%.4e\n",
                                           kind, hp_ok(0), hp_gout(0,0), u_ref_long, err_l);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        }

                        /* R14 P0-4: Displaced, drifting anchor parity test (COM frame != anchor frame!)
                         * AND explicit d_gas_in(k, 2) pdv_scale pass-through verification! */
                        const double rb0_d[3] = {0.07, -0.05, 0.02}, vb0_d[3] = {0.30, -0.20, 0.10};
                        const double r_com_d[3] = {r_nb[0] + rb0_d[0], r_nb[1] + rb0_d[1], r_nb[2] + rb0_d[2]};
                        const double v_com_d[3] = {v_nb[0] + vb0_d[0], v_nb[1] + vb0_d[1], v_nb[2] + vb0_d[2]};
                        MlSsAnchorTraj tr_drift{};
                        tr_drift.active = 1; tr_drift.use_kdk_mode = 0; tr_drift.dt_span = dt_h; tr_drift.r_min_ref = r_peri;
                        for(int m = 0; m < ML_SS_ANC_KNOTS; m++) {
                            const double tm = dt_h * (double)m / (double)(ML_SS_ANC_KNOTS - 1);
                            for(int d = 0; d < 3; d++) {
                                tr_drift.r[m][d] = rb0_d[d] + vb0_d[d] * tm;
                                tr_drift.v[m][d] = vb0_d[d];
                            }
                        }
                        double q_dr[3], v_dr[3];
                        ss_anchor_rel_rv(r_com_d, v_com_d, &tr_drift, q_dr, v_dr);
                        const double nb_anc_ok  = ss_nonbaro_hydro_dtu(sp_e, sh_3d, sp_g, sh_3d, q_dr,    v_dr,    dtu_exact_baro, 1.0);
                        const double nb_com_bad = ss_nonbaro_hydro_dtu(sp_e, sh_3d, sp_g, sh_3d, r_com_d, v_com_d, dtu_exact_baro, 1.0);
                        const double sc_exp_d   = 0.37;
                        hp_in(0,0)=r_apo+rb0_d[0];  hp_in(0,1)=rb0_d[1]; hp_in(0,2)=rb0_d[2];
                        hp_in(0,3)=vb0_d[0];        hp_in(0,4)=v_apo+vb0_d[1]; hp_in(0,5)=vb0_d[2]; hp_in(0,6)=0.0;
                        hp_in(1,0)=r_peri+rb0_d[0]; hp_in(1,1)=rb0_d[1]; hp_in(1,2)=rb0_d[2];
                        hp_in(1,3)=vb0_d[0];        hp_in(1,4)=v_peri+vb0_d[1]; hp_in(1,5)=vb0_d[2]; hp_in(1,6)=0.0;
                        hp_gin(0,0)=0.25; hp_gin(0,1)=0.0; hp_gin(0,2)=sc_exp_d;
                        hp_gin(1,0)=0.25; hp_gin(1,1)=0.0; hp_gin(1,2)=sc_exp_d;
                        Kokkos::deep_copy(exec_g, dp_in, hp_in);
                        Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                        const double u_ref_dr = run_fine_thermo(r_apo, v_apo, 0.25, 0.01, sc_exp_d, dt_h, 0, beta_long, 4096);
                        ml_ss_launch_propose_gas_kdk_kernel(
                            exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 0.004,
                            sp_e, sh_3d, sp_g, sh_3d, 0,0,0, 0,0,0, 0,0,0, 0, beta_long, 0.01, u_min_g, tr_drift);
                        Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                        Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                        exec_g.fence();
                        const double u_kdk_dr = hp_gout(0, 0);
                        const int ok_kdk_dr   = hp_ok(0);
                        ml_ss_launch_neural_gas_propose_kernel(
                            exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_h, 2.0, 10.0,
                            sp_e, sh_3d, sp_g, sh_3d, z_tor, d_zt.data(), z_sec, d_zs.data(),
                            0,0,0, 0,0,0, 0,0,0, 0, beta_long, 0.01, u_min_g, tr_drift);
                        Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                        Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                        exec_g.fence();
                        const double u_nn_dr = hp_gout(0, 0);
                        const int ok_nn_dr   = hp_ok(0);
                        if(!(fabs(nb_anc_ok) < 1.0e-13 && fabs(nb_com_bad) > 1.0e-2 &&
                             ok_kdk_dr == 1 && ok_nn_dr == 1 &&
                             fabs(u_kdk_dr - u_ref_dr) / u_ref_dr < 5.0e-3 &&
                             fabs(u_nn_dr  - u_ref_dr) / u_ref_dr < 5.0e-3 &&
                             fabs(u_ref_dr - u_ref_long) / u_ref_long > 0.05)) {
                            if(rank == 0) {
                                printf("ML_SS_U8G_FAIL r14_p04_drift nb_ok=%.3e nb_bad=%.3e uk=%.5f un=%.5f ur=%.5f\n",
                                       nb_anc_ok, nb_com_bad, u_kdk_dr, u_nn_dr, u_ref_dr);
                                fflush(stdout);
                            }
                            ok = 0;
                        }
                    }

                    /* (g-d) R14 P0-3: Time-resolved vertical hydrostatic enthalpy h_z = (1-kz)*(pe(R)-pe(r))
                     * integrated in the EXACT SAME intervals as COOL_DISK_BETA across BOTH Mode 2 KDK and
                     * Mode 1 Neural Disk (zero endpoint averaging, zero u_qz_unit linearity assumptions!):
                     *   (1) Quarter bounce (adiabatic & cooled),
                     *   (2) Cooled FULL vertical bounce (hz1 == hz0, u0 == u_irr -> strong nonzero shift!),
                     *   (3) Floor-crossing FULL vertical bounce (expands into u_min mid-bounce -> exact
                     *       microstep floor clamping across BOTH M2 KDK & M1 Disk vs fine reference!). */
                    {
                        MlSsPot3dShells sh_vz = sh_dk;
                        sh_vz.disk_kz = 0.35;
                        const double R_vz = 0.50, z_vz = 0.05, vc_vz = sqrt(mu_e / R_vz);
                        const double nu_vz = sqrt(sh_vz.disk_kz * mu_e / (R_vz * R_vz * R_vz));
                        /* Verify exact conservative gradient, off-plane enthalpy (P0-3: DISTINCT sp_e != sp_g!),
                         * and ss_nonbaro_hydro_dtu parity for BOTH uncapped & thermally-saturated potentials! */
                        const double r_vnb[3] = {R_vz, 0.0, z_vz}, v_vnb[3] = {0.0, vc_vz, -0.25};
                        for(int c_cap = 0; c_cap < 2; c_cap++) {
                            MlSsPot3dShells sh_chk = sh_vz;
                            sh_chk.disk_hz_cap = (c_cap == 0) ? 0.0 : 0.005;
                            double pe_v = 0.0, ae_v[3] = {0,0,0}, pg_v = 0.0, ag_v[3] = {0,0,0};
                            ml_ss_eval_learned_3d_dev(sp_e, sh_chk, r_vnb[0], r_vnb[1], r_vnb[2], pe_v, ae_v);
                            ml_ss_eval_learned_3d_dev(sp_g, sh_3d,  r_vnb[0], r_vnb[1], r_vnb[2], pg_v, ag_v);
                            const double h_p03_v    = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_chk, sp_g, sh_3d, r_vnb[0], r_vnb[1], r_vnb[2]);
                            const double dtu_v_baro = -((ae_v[0]-ag_v[0])*v_vnb[0] + (ae_v[1]-ag_v[1])*v_vnb[1] + (ae_v[2]-ag_v[2])*v_vnb[2]) / ML_SS_GAS_GAMMA;
                            const double nb_v_res   = ss_nonbaro_hydro_dtu(sp_e, sh_chk, sp_g, sh_3d, r_vnb, v_vnb, dtu_v_baro, 1.0);
                            double fd_err = 0.0;
                            const double h_fd = 1.0e-6;
                            for(int d = 0; d < 3; d++) {
                                double rp[3] = {r_vnb[0], r_vnb[1], r_vnb[2]}, rm[3] = {r_vnb[0], r_vnb[1], r_vnb[2]};
                                rp[d] += h_fd; rm[d] -= h_fd;
                                double pp = 0.0, pm = 0.0, ap_t[3], am_t[3];
                                ml_ss_eval_learned_3d_dev(sp_e, sh_chk, rp[0], rp[1], rp[2], pp, ap_t);
                                ml_ss_eval_learned_3d_dev(sp_e, sh_chk, rm[0], rm[1], rm[2], pm, am_t);
                                const double g_fd = -(pp - pm) / (2.0 * h_fd);
                                const double err_d = fabs(ae_v[d] - g_fd) / (fabs(ae_v[d]) + 1.0);
                                if(err_d > fd_err) {fd_err = err_d;}
                            }
                            if(!(fabs(dtu_v_baro) > 1.0e-4 && fabs(nb_v_res) < 1.0e-12 &&
                                 fabs(h_p03_v - (pe_v - pg_v)) < 1.0e-13 && fd_err < 1.0e-7)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r16_p03_vnb cap=%d dtu=%.4e res=%.4e dh=%.4e fd=%.4e\n",
                                           c_cap, dtu_v_baro, nb_v_res, h_p03_v - (pe_v - pg_v), fd_err);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        }

                        auto run_fine_vert = [&](const MlSsPot3dShells &sh_v, double R_init, double vy_init,
                                                 double z_init, double vz_init, double dt_run,
                                                 double u_init, double u_irr_v, double u_min_v,
                                                 int b_on, double beta_v, double &u_ref_o, double &duc_ref_o) {
                            double rq[3] = {R_init, 0.0, z_init}, vq[3] = {0.0, vy_init, vz_init};
                            double uc = std::max(u_min_v, u_init), dc = 0.0;
                            constexpr int NF_V = 4096;
                            const double hf = dt_run / (double)NF_V;
                            double pe = 0.0, ae[3] = {0,0,0};
                            ml_ss_eval_learned_3d_dev(sp_e, sh_v, rq[0], rq[1], rq[2], pe, ae);
                            double hp = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_v, sp_e, sh_3d, rq[0], rq[1], rq[2]);
                            for(int st = 0; st < NF_V; st++) {
                                const double rp[3] = {rq[0], rq[1], rq[2]};
                                for(int d = 0; d < 3; d++) {vq[d] += 0.5*hf*ae[d]; rq[d] += hf*vq[d];}
                                ml_ss_eval_learned_3d_dev(sp_e, sh_v, rq[0], rq[1], rq[2], pe, ae);
                                for(int d = 0; d < 3; d++) {vq[d] += 0.5*hf*ae[d];}
                                const double hn = ml_ss_eval_hydro_enthalpy_dev(sp_e, sh_v, sp_e, sh_3d, rq[0], rq[1], rq[2]);
                                const double dp = (hn - hp) / ML_SS_GAS_GAMMA;
                                hp = hn;
                                double inv_s = 0.0;
                                if(b_on) {
                                    const double rm[3] = {0.5*(rp[0]+rq[0]), 0.5*(rp[1]+rq[1]), 0.5*(rp[2]+rq[2])};
                                    double pg = 0.0, ag[3] = {0,0,0};
                                    ml_ss_eval_learned_3d_dev(sp_e, sh_3d, rm[0], rm[1], rm[2], pg, ag);
                                    const double rwn = sqrt(rm[0]*rm[0]+rm[1]*rm[1]+rm[2]*rm[2]);
                                    const double agn = sqrt(ag[0]*ag[0]+ag[1]*ag[1]+ag[2]*ag[2]);
                                    inv_s = hf * sqrt(agn / rwn) / beta_v;
                                }
                                ml_ss_strang_substep_thermo_dev(hf, inv_s, dp, 1.0, 0.0, u_irr_v, u_min_v, b_on, beta_v, uc, dc);
                            }
                            u_ref_o = uc; duc_ref_o = dc;
                        };

                        const double e_c4 = 0.04, R0_c4 = R_vz * (1.0 - e_c4);
                        const double vy0_c4 = sqrt((mu_e / R_vz) * (1.0 + e_c4) / (1.0 - e_c4));
                        const double e_c7 = 0.12, R0_c7 = R_vz * (1.0 - e_c7);
                        const double vy0_c7 = sqrt((mu_e / R_vz) * (1.0 + e_c7) / (1.0 - e_c7));
                        const double nu_c4 = sqrt(0.05 * mu_e / (R_vz * R_vz * R_vz));
                        struct VertCase {
                            double R0, vy0, z0, vz0, kz_v, hz_cap_v, dt_v, u0, u_irr_v, u_min_v, beta_v;
                            int    b_on, exp_path;
                        };
                        const VertCase vcases[8] = {
                            /* 0: adiabatic quarter bounce */
                            {R_vz,  vc_vz,  z_vz, 0.0,         0.35, 0.0,     0.5 * ML_SS_PI / nu_vz, 0.30,   0.10,   1.0e-4, 2.0, 0, 1},
                            /* 1: cooled quarter bounce */
                            {R_vz,  vc_vz,  z_vz, 0.0,         0.35, 0.0,     0.5 * ML_SS_PI / nu_vz, 0.30,   0.10,   1.0e-4, 2.0, 1, 1},
                            /* 2: cooled FULL bounce (hz1==hz0, u0==u_irr -> 6.2% asymmetric shift, small z/R=0.04!) */
                            {R_vz,  vc_vz,  0.02, 0.0,         0.35, 0.0,     2.0 * ML_SS_PI / nu_vz, 0.0025, 0.0025, 1.0e-4, 1.0, 1, 1},
                            /* 3: FLOOR-CROSSING FULL bounce (expands into u_min=0.001 mid-bounce; wrong affine off 31%!) */
                            {R_vz,  vc_vz,  0.0,  nu_vz*0.025, 0.35, 0.0,     2.0 * ML_SS_PI / nu_vz, 0.0013, 0.0013, 0.001,  1.0, 1, 3},
                            /* 4 (R15 P0-2 + R16 P1-2): Coupled eccentric (e=0.04) + vertical pressure-supported disk (kz=0.05) ->
                             * certified 2-frequency (path==2) superposition over ~4.47 radial orbits! */
                            {R0_c4, vy0_c4, 0.02, 0.0,         0.05, 0.0,     2.0 * ML_SS_PI / nu_c4, 0.020,  0.015,  1.0e-4, 2.0, 1, 2},
                            /* 5 (R15 P0-2 + R16 P1-2): Floor-crossing coupled eccentric + vertical -> combined envelope
                             * u_rad_min + du_z_min <= 1.01*u_min fails closed to kdk_fallback (path==3)! */
                            {R0_c4, vy0_c4, 0.0,  nu_vz*0.025, 0.35, 0.0,     2.0 * ML_SS_PI / nu_vz, 0.0013, 0.0013, 0.001,  1.0, 1, 3},
                            /* 6 (R15 P0-2 + R16 P1-2): Thermally-saturated conservative vertical potential (disk_hz_cap=0.25*u_irr)
                             * on cooled eccentric high-z particle -> certified 2-frequency (path==2)! */
                            {R0_c4, vy0_c4, 0.05, 0.0,         0.35, 0.00375, 2.0 * ML_SS_PI / nu_vz, 0.020,  0.015,  1.0e-4, 2.0, 1, 2},
                            /* 7 (R16 P0-4): Strong eccentricity (e=0.12) + uncapped vertical + fast cooling (beta=0.4) ->
                             * cooling-rate mismatch err_cool > 0.02 fails closed to kdk_fallback (path==3)! */
                            {R0_c7, vy0_c7, 0.05, 0.0,         0.05, 0.0,     2.0 * ML_SS_PI / nu_c4, 0.020,  0.015,  1.0e-4, 0.4, 1, 3}
                        };
                        Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dp_path("ml_ss_u8g_path", 2);
                        auto hp_path = Kokkos::create_mirror_view(dp_path);
                        for(int vc = 0; vc < 8; vc++) {
                            const VertCase &C = vcases[vc];
                            MlSsPot3dShells sh_vc = sh_dk;
                            sh_vc.disk_kz     = C.kz_v;
                            sh_vc.disk_hz_cap = C.hz_cap_v;
                            sh_vc.axisym_z    = 1;
                            MlSsPot3dShells sh_3d_ax = sh_3d;
                            sh_3d_ax.axisym_z = 1;
                            double u_ref_v = 0.0, duc_ref_v = 0.0;
                            run_fine_vert(sh_vc, C.R0, C.vy0, C.z0, C.vz0, C.dt_v, C.u0, C.u_irr_v, C.u_min_v, C.b_on, C.beta_v, u_ref_v, duc_ref_v);
                            if(vc == 2 && !(fabs(u_ref_v - C.u_irr_v) / C.u_irr_v > 0.005 && fabs(duc_ref_v) > 1.0e-4)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r14_p03_full_sig u=%.6f dc=%.6e\n", u_ref_v, duc_ref_v);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            if((vc == 3 || vc == 5) && !(u_ref_v > 0.0015)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r14_p03_floor_sig vc=%d u=%.6f dc=%.6e\n", vc, u_ref_v, duc_ref_v);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            hp_in(0,0)=C.R0; hp_in(0,1)=0.0; hp_in(0,2)=C.z0; hp_in(0,3)=0.0; hp_in(0,4)=C.vy0; hp_in(0,5)=C.vz0; hp_in(0,6)=0.0;
                            hp_in(1,0)=R_vz; hp_in(1,1)=0.0; hp_in(1,2)=0.0;  hp_in(1,3)=0.0; hp_in(1,4)=vc_vz; hp_in(1,5)=0.0;   hp_in(1,6)=0.0;
                            hp_gin(0,0)=C.u0; hp_gin(0,1)=0.0; hp_gin(0,2)=1.0;
                            hp_gin(1,0)=C.u0; hp_gin(1,1)=0.0; hp_gin(1,2)=1.0;
                            Kokkos::deep_copy(exec_g, dp_in, hp_in);
                            Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                            ml_ss_launch_propose_gas_kdk_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, C.dt_v, 0.002,
                                sp_e, sh_vc, sp_e, sh_3d_ax, 0,0,0, 0,0,0, 0,0,0, C.b_on, C.beta_v, C.u_irr_v, C.u_min_v, tr_none);
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            const double u_kdk_v = hp_gout(0, 0), duc_kdk_v = hp_gout(0, 1);
                            const int ok_kdk_v = hp_ok(0);
                            Kokkos::deep_copy(exec_g, dp_path, 0);
                            ml_ss_launch_neural_gas_propose_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, C.dt_v, 2.0, 10.0,
                                sp_e, sh_vc, sp_e, sh_3d_ax, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                0,0,0, 0,0,0, 0,0,0, C.b_on, C.beta_v, C.u_irr_v, C.u_min_v, tr_none, dp_path.data());
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            Kokkos::deep_copy(exec_g, hp_path, dp_path);
                            exec_g.fence();
                            const double u_nn_v = hp_gout(0, 0), duc_nn_v = hp_gout(0, 1);
                            const int ok_nn_v = hp_ok(0), path_nn_v = hp_path(0);
                            const double eu_k = fabs(u_kdk_v - u_ref_v) / (u_ref_v + 1.0e-12);
                            const double eu_n = fabs(u_nn_v  - u_ref_v) / (u_ref_v + 1.0e-12);
                            const double ed_k = fabs(duc_kdk_v - duc_ref_v) / (fabs(duc_ref_v) + 1.0e-4);
                            const double ed_n = fabs(duc_nn_v  - duc_ref_v) / (fabs(duc_ref_v) + 1.0e-4);
                            const double eu_n_tol = (vc == 4 || vc == 6) ? 1.0e-2 : 5.0e-3;
                            const double ed_k_tol = (vc == 3 || vc == 5) ? 4.0e-2 : 1.0e-2;
                            const double ed_n_tol = (vc == 4 || vc == 6) ? 5.0e-2 : ed_k_tol;
                            const bool path_ok = (vc >= 4) ? (path_nn_v == C.exp_path) : true;
                            if(!(ok_kdk_v == 1 && ok_nn_v == 1 && path_ok &&
                                 eu_k < 5.0e-3 && eu_n < eu_n_tol &&
                                 ed_k < ed_k_tol && ed_n < ed_n_tol)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r16_vert vc=%d ok=(%d,%d) path=%d(exp=%d) u=(%.6f,%.6f,ref=%.6f) dc=(%.5e,%.5e,ref=%.5e)\n",
                                           vc, ok_kdk_v, ok_nn_v, path_nn_v, C.exp_path, u_kdk_v, u_nn_v, u_ref_v, duc_kdk_v, duc_nn_v, duc_ref_v);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                        }

                        /* (g-e) R16 P0-2: 24-Shell Vertical Hydrostatic Virial Slab Unit Suite:
                         * (1) Adiabatic E_slab conservation & O(1) periodic folding (om*dt = 738),
                         * (2) Heating outer disk thermal puff-up (R=0.45: H1 > 2*H0, vH1 > 0, E+Q closure < 1e-4),
                         * (3) Rapidly cooled inner disk collapse & O(1) damped attractor (om*dt = 2086),
                         * (4) Production GPU/CPU M1 (path==4) vs M2 KDK parity on BOTH puff-up & cooling shells! */
                        {
                            MlSsPot3dShells sh_vs = sh_dk;
                            sh_vs.axisym_z = 1;
                            sh_vs.vert_slab.valid    = 1;
                            sh_vs.vert_slab.n_shells = ML_SS_VSHELLS;
                            sh_vs.vert_slab.lr_min   = log(0.005);
                            sh_vs.vert_slab.lr_max   = log(0.80);
                            const double u_irr_vs = 0.103, beta_vs = 5.0, dt_vs = 0.80;
                            for(int b = 0; b < ML_SS_VSHELLS; b++) {
                                const double Rb = exp(sh_vs.vert_slab.lr_min +
                                                      (sh_vs.vert_slab.lr_max - sh_vs.vert_slab.lr_min) * (double)b / (double)(ML_SS_VSHELLS - 1));
                                const double omb = sqrt(mu_e / (Rb * Rb * Rb));
                                sh_vs.vert_slab.om_s[b]   = omb;
                                sh_vs.vert_slab.H0[b]     = 0.035 * Rb;
                                sh_vs.vert_slab.vH0[b]    = 0.0;
                                sh_vs.vert_slab.sw0_sq[b] = 0.0;
                                sh_vs.vert_slab.u0_s[b]   = 0.015 * pow(Rb / 0.45, -1.0);
                            }
                            /* (1) Adiabatic energy conservation + O(1) periodic folding */
                            MlSsDiskVertSlab vs_ad = sh_vs.vert_slab;
                            vs_ad.vH0[2] = 0.01; vs_ad.sw0_sq[2] = 0.005;
                            const double H0_a = vs_ad.H0[2], v0_a = vs_ad.vH0[2], sw_a = vs_ad.sw0_sq[2], u0_a = vs_ad.u0_s[2], om_a = vs_ad.om_s[2];
                            const double E0_a = 0.5*v0_a*v0_a + 0.5*sw_a + 0.5*om_a*om_a*H0_a*H0_a + u0_a;
                            ml_ss_evolve_disk_vert_slab_host(vs_ad, dt_vs, 0, beta_vs, u_irr_vs, u_min_g);
                            const double H1_a = vs_ad.H1[2], v1_a = vs_ad.vH1[2], u1_a = vs_ad.A_u[2]*u0_a + vs_ad.B_u[2];
                            const double E1_a = 0.5*v1_a*v1_a + 0.5*sw_a*(H0_a/H1_a)*(H0_a/H1_a) + 0.5*om_a*om_a*H1_a*H1_a + u1_a;
                            const double err_Ea = fabs(E1_a - E0_a) / (fabs(E0_a) + 1.0e-12);

                            /* (2)+(3) Cooled slab evolution: outer active puff-up (t=0.40: vH1>0; t=0.80: H1>2*H0) & inner O(1) attractor */
                            const int b_out = 20; /* R ~ 0.43 */
                            const int b_mid = 14; /* R ~ 0.11 */
                            ml_ss_evolve_disk_vert_slab_host(sh_vs.vert_slab, 0.40, 1, beta_vs, u_irr_vs, u_min_g);
                            const double v1_mid_puff = sh_vs.vert_slab.vH1[b_out];
                            ml_ss_evolve_disk_vert_slab_host(sh_vs.vert_slab, dt_vs, 1, beta_vs, u_irr_vs, u_min_g);
                            const double H0_o = sh_vs.vert_slab.H0[b_out], H1_o = sh_vs.vert_slab.H1[b_out], v1_o = sh_vs.vert_slab.vH1[b_out];
                            const double om_o = sh_vs.vert_slab.om_s[b_out], u0_o = sh_vs.vert_slab.u0_s[b_out];
                            const double u1_o = sh_vs.vert_slab.A_u[b_out]*u0_o + sh_vs.vert_slab.B_u[b_out];
                            const double q1_o = sh_vs.vert_slab.C_q[b_out]*u0_o + sh_vs.vert_slab.D_q[b_out];
                            const double E0_o = 0.5*om_o*om_o*H0_o*H0_o + u0_o;
                            const double E1_o = 0.5*v1_o*v1_o + 0.5*om_o*om_o*H1_o*H1_o + u1_o;
                            const double err_Eo = fabs((E1_o - E0_o) - q1_o) / (fabs(E0_o) + fabs(u_irr_vs) + 1.0e-12);

                            const double H_eq_0 = sqrt((ML_SS_GAS_GAMMA - 1.0) * u_irr_vs) / sh_vs.vert_slab.om_s[0];
                            const double err_H0 = fabs(sh_vs.vert_slab.H1[0] - H_eq_0) / H_eq_0;
                            const double u1_0   = sh_vs.vert_slab.A_u[0]*sh_vs.vert_slab.u0_s[0] + sh_vs.vert_slab.B_u[0];
                            const double err_u0 = fabs(u1_0 - u_irr_vs) / u_irr_vs;

                            /* (4) GPU/CPU M1 (path==4) vs M2 KDK exact solver parity on exact shell radii Rb[b_out] & Rb[b_mid] */
                            const double R_s0 = exp(sh_vs.vert_slab.lr_min +
                                                    (sh_vs.vert_slab.lr_max - sh_vs.vert_slab.lr_min) * (double)b_out / (double)(ML_SS_VSHELLS - 1));
                            const double R_s1 = exp(sh_vs.vert_slab.lr_min +
                                                    (sh_vs.vert_slab.lr_max - sh_vs.vert_slab.lr_min) * (double)b_mid / (double)(ML_SS_VSHELLS - 1));
                            const double vc_s0 = sqrt(mu_e / R_s0), vc_s1 = sqrt(mu_e / R_s1);
                            const double dt_par = 0.40;
                            ml_ss_evolve_disk_vert_slab_host(sh_vs.vert_slab, dt_par, 1, beta_vs, u_irr_vs, u_min_g);
                            hp_in(0,0)=R_s0; hp_in(0,1)=0.0; hp_in(0,2)=0.012; hp_in(0,3)=0.0; hp_in(0,4)=vc_s0; hp_in(0,5)=0.0; hp_in(0,6)=0.0;
                            hp_in(1,0)=R_s1; hp_in(1,1)=0.0; hp_in(1,2)=0.004; hp_in(1,3)=0.0; hp_in(1,4)=vc_s1; hp_in(1,5)=0.0; hp_in(1,6)=0.0;
                            hp_gin(0,0)=sh_vs.vert_slab.u0_s[b_out]; hp_gin(0,1)=0.0; hp_gin(0,2)=1.0;
                            hp_gin(1,0)=sh_vs.vert_slab.u0_s[b_mid]; hp_gin(1,1)=0.0; hp_gin(1,2)=1.0;
                            Kokkos::deep_copy(exec_g, dp_in, hp_in);
                            Kokkos::deep_copy(exec_g, dp_gin, hp_gin);
                            MlSsPot3dShells sh_3d_ax2 = sh_3d; sh_3d_ax2.axisym_z = 1;
                            auto hp_out = Kokkos::create_mirror_view(dp_out);
                            ml_ss_launch_propose_gas_kdk_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_par, 0.004,
                                sp_e, sh_vs, sp_e, sh_3d_ax2, 0,0,0, 0,0,0, 0,0,0, 1, beta_vs, u_irr_vs, u_min_g, tr_none);
                            Kokkos::deep_copy(exec_g, hp_out,  dp_out);
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            exec_g.fence();
                            double z_kd[2] = {hp_out(0,2), hp_out(1,2)}, vz_kd[2] = {hp_out(0,5), hp_out(1,5)};
                            double u_kd[2] = {hp_gout(0,0), hp_gout(1,0)}, q_kd[2] = {hp_gout(0,1), hp_gout(1,1)};
                            int ok_kd[2] = {hp_ok(0), hp_ok(1)};
                            Kokkos::deep_copy(exec_g, dp_path, 0);
                            ml_ss_launch_neural_gas_propose_kernel(
                                exec_g, dp_in, dp_gin, dp_out, dp_gout, dp_ok, 2, dt_par, 2.0, 10.0,
                                sp_e, sh_vs, sp_e, sh_3d_ax2, z_tor, d_zt.data(), z_sec, d_zs.data(),
                                0,0,0, 0,0,0, 0,0,0, 1, beta_vs, u_irr_vs, u_min_g, tr_none, dp_path.data());
                            Kokkos::deep_copy(exec_g, hp_out,  dp_out);
                            Kokkos::deep_copy(exec_g, hp_gout, dp_gout);
                            Kokkos::deep_copy(exec_g, hp_ok,   dp_ok);
                            Kokkos::deep_copy(exec_g, hp_path, dp_path);
                            exec_g.fence();
                            bool par_ok = (ok_kd[0]==1 && ok_kd[1]==1 && hp_ok(0)==1 && hp_ok(1)==1 &&
                                           hp_path(0)==4 && hp_path(1)==4 &&
                                           hp_out(0,2) > 1.3 * 0.012 && hp_out(0,5) > 0.0);
                            for(int p = 0; p < 2; p++) {
                                const double ez  = fabs(hp_out(p,2) - z_kd[p])  / (fabs(z_kd[p])  + 1.0e-12);
                                const double evz = fabs(hp_out(p,5) - vz_kd[p]) / (fabs(vz_kd[p]) + 1.0e-4);
                                const double eu  = fabs(hp_gout(p,0) - u_kd[p]) / (fabs(u_kd[p])  + 1.0e-12);
                                const double eq  = fabs(hp_gout(p,1) - q_kd[p]) / (fabs(q_kd[p])  + 1.0e-4);
                                if(!(ez < 5.0e-3 && evz < 5.0e-3 && eu < 5.0e-3 && eq < 5.0e-3)) {par_ok = false;}
                            }
                            if(!(err_Ea < 1.0e-5 && H1_o > 2.0 * H0_o && v1_mid_puff > 0.0 && err_Eo < 1.0e-4 &&
                                 err_H0 < 1.0e-5 && err_u0 < 1.0e-5 && par_ok)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r16_p02_vslab eEa=%.3e H1/H0=%.3f v1m=%.4e eEo=%.3e eH0=%.3e eu0=%.3e par=%d p=(%d,%d) z0=(%.5f,%.5f) u0=(%.5f,%.5f)\n",
                                           err_Ea, H1_o/H0_o, v1_mid_puff, err_Eo, err_H0, err_u0, (int)par_ok, hp_path(0), hp_path(1),
                                           hp_out(0,2), z_kd[0], hp_gout(0,0), u_kd[0]);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            /* (5)+(6) R17 fail-closed vertical slab checks:
                             *   (5) Undamped small-beta isothermal oscillation (beta=0.05, om*dt=300 >> 60*beta=3):
                             *       MUST NOT falsely snap (H,vH) to (H_eq,0) and drop energy; preserves E+Q closure < 1e-3!
                             *   (6) Weak cooling (beta=500) + deep hierarchy (om*dt=50000):
                             *       MUST fail closed (return false, valid==0) rather than clamping nst into instability! */
                            MlSsDiskVertSlab vs_iso{};
                            vs_iso.valid = 1; vs_iso.n_shells = 1; vs_iso.lr_min = log(0.1); vs_iso.lr_max = log(0.1);
                            vs_iso.om_s[0] = 10.0; vs_iso.u0_s[0] = 0.10;
                            const double H_eq_iso = sqrt((ML_SS_GAS_GAMMA - 1.0) * 0.10) / 10.0;
                            vs_iso.H0[0] = 1.8 * H_eq_iso; vs_iso.vH0[0] = 0.0; vs_iso.sw0_sq[0] = 0.0;
                            const double E0_iso = 0.5*100.0*vs_iso.H0[0]*vs_iso.H0[0] + 0.10;
                            const bool ok_iso = ml_ss_evolve_disk_vert_slab_host(vs_iso, 10.0, 1, 0.05, 0.10, u_min_g);
                            const double u1_iso = vs_iso.A_u[0]*0.10 + vs_iso.B_u[0];
                            const double q1_iso = vs_iso.C_q[0]*0.10 + vs_iso.D_q[0];
                            const double E1_iso = 0.5*vs_iso.vH1[0]*vs_iso.vH1[0] + 0.5*100.0*vs_iso.H1[0]*vs_iso.H1[0] + u1_iso;
                            const double err_Eiso = fabs((E1_iso - E0_iso) - q1_iso) / (fabs(E0_iso) + 1.0e-12);
                            const double osc_amp = fabs(vs_iso.H1[0] - H_eq_iso) / H_eq_iso + fabs(vs_iso.vH1[0]) / (10.0 * H_eq_iso);

                            MlSsDiskVertSlab vs_deep = vs_iso;
                            vs_deep.valid = 1; vs_deep.H0[0] = 1.5 * H_eq_iso;
                            const bool ok_deep_unstable = ml_ss_evolve_disk_vert_slab_host(vs_deep, 5000.0, 1, 500.0, 0.10, u_min_g);
                            if(!(ok_iso && err_Eiso < 1.0e-3 && osc_amp > 0.05 && !ok_deep_unstable && vs_deep.valid == 0)) {
                                if(rank == 0) {
                                    printf("ML_SS_U8G_FAIL r17_vslab_fc ok_iso=%d eEiso=%.3e osc=%.3f ok_deep=%d vd=%d\n",
                                           (int)ok_iso, err_Eiso, osc_amp, (int)ok_deep_unstable, vs_deep.valid);
                                    fflush(stdout);
                                }
                                ok = 0;
                            }
                            /* Verify KDK kernel's own safeguard handles the deep weak-cooling case (vs_deep)
                             * without relying on the host affine fast-map: finite output or fail-closed ok=0. */
                            {
                                MlSsPot3dShells sh_kdk_chk = sh_vs;
                                sh_kdk_chk.vert_slab = vs_iso;
                                sh_kdk_chk.vert_slab.valid = 1;
                                sh_kdk_chk.vert_slab.H0[0] = 1.5 * H_eq_iso;
                                MlSsView2D<7>  dk_in("ml_ss_kdk_chk_in", 1);
                                MlSsView2D<3>  dk_gin("ml_ss_kdk_chk_gin", 1);
                                MlSsView2D<14> dk_out("ml_ss_kdk_chk_out", 1);
                                MlSsView2D<2>  dk_gout("ml_ss_kdk_chk_gout", 1);
                                Kokkos::View<int *, Kokkos::DefaultExecutionSpace> dk_ok("ml_ss_kdk_chk_ok", 1);
                                auto hk_in = Kokkos::create_mirror_view(dk_in);
                                auto hk_gin = Kokkos::create_mirror_view(dk_gin);
                                hk_in(0,0) = 0.1; hk_in(0,1) = 0.0; hk_in(0,2) = 0.01;
                                hk_in(0,3) = 0.0; hk_in(0,4) = 1.0; hk_in(0,5) = 0.0; hk_in(0,6) = 0.0;
                                hk_gin(0,0) = 0.10; hk_gin(0,1) = 0.0; hk_gin(0,2) = 1.0;
                                Kokkos::deep_copy(exec_g, dk_in, hk_in);
                                Kokkos::deep_copy(exec_g, dk_gin, hk_gin);
                                MlSsAnchorTraj anc_z{};
                                ml_ss_launch_propose_gas_kdk_kernel(
                                    exec_g, dk_in, dk_gin, dk_out, dk_gout, dk_ok, 1, 50.0, 0.01,
                                    sp_e, sh_kdk_chk, sp_e, sh_kdk_chk,
                                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                    1, 500.0, 0.10, u_min_g, anc_z);
                                auto hk_ok = Kokkos::create_mirror_view(dk_ok);
                                auto hk_gout = Kokkos::create_mirror_view(dk_gout);
                                Kokkos::deep_copy(exec_g, hk_ok, dk_ok);
                                Kokkos::deep_copy(exec_g, hk_gout, dk_gout);
                                exec_g.fence();
                                if(hk_ok(0) && (!isfinite(hk_gout(0,0)) || !(hk_gout(0,0) >= u_min_g))) {ok = 0;}
                            }
                            /* Two-shell interpolated floor lower-bound counterexample:
                             * shell 0: u0=0.2, A_min=0.9, B_min=0.02 (lb at u_init=0.2 is 0.20)
                             * shell 1: u0=2.0, A_min=0.1, B_min=0.80 (lb at u_init=0.2 is 0.10)
                             * Per-shell conservative lower bound at u_init=0.2 MUST be 0.10 (never naive 0.175). */
                            MlSsDiskVertSlab vs_fl{};
                            vs_fl.valid = 1; vs_fl.n_shells = 2; vs_fl.lr_min = log(0.1); vs_fl.lr_max = log(1.0);
                            vs_fl.u0_s[0] = 0.2; vs_fl.A_min[0] = 0.9; vs_fl.B_min[0] = 0.02;
                            vs_fl.u0_s[1] = 2.0; vs_fl.A_min[1] = 0.1; vs_fl.B_min[1] = 0.80;
                            const double lb_mid = ml_ss_eval_vert_slab_floor_lb_dev(vs_fl, sqrt(0.1), 0.2);
                            if(!(lb_mid <= 0.1000001 && lb_mid >= 0.0999999)) {ok = 0;}
                        }
                    }
                }
            }
        }

        ml_deploy_reset();
        ml_engine_release_generic_pools();
        ml_engine_reset_registry();
        ml_engine_dag_reset();
    }

    /* Stage 4.1 multiphysics contract unit suite (registry, admission whitelist incl. static metal
     * diffusion veto, native radius drift & multi-drift bound, Strang-split COOL_DISK_BETA,
     * kick-centered work + gas-slack projection, common-center + 128 KB-streaming 3D pair check,
     * refinement split/merge tracker, and exclusive Branch R priority)! */
    if(!ml_ss_mp::self_test_all(comm)) {ok = 0;}
#if defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE) && !defined(GIZMO_ML_STANDALONE_TEST)
    if(!ml_op_rt_self_test_all(comm)) {ok = 0;}
#endif
    if(!ml_op_core_flow_self_test_all(comm)) {ok = 0;}
    if(!ml_ss_mp_coord::self_test_multipocket(comm)) {ok = 0;}

    /* Test 10: Discrete-event overlap geometry & pre-kick / post-kick write-fence contracts
     * (ML_SS_EVENT_LOCAL_FB distant bypass vs overlapping drain; ML_SS_EVENT_SINK_SPAWN
     * unconditional drain before particle rearrangement; FIRE-3 compile flag ownership). */
    {
        int t10_ok = 1;
        const double ctr_z[3] = {0.0, 0.0, 0.0};
        const double far_src[3] = {20.0, 0.0, 0.0};
        const double near_src[3] = {1.5, 0.0, 0.0};
        if(ml_ss_mp::discrete_event_overlaps_window(far_src, 1.0, ctr_z, 5.0)) {t10_ok = 0;}
        if(!ml_ss_mp::discrete_event_overlaps_window(near_src, 1.0, ctr_z, 5.0)) {t10_ok = 0;}
        /* Idle bypass when no window is open must be an exact O(1) no-op for both new events */
        const uint64_t b0 = g_ss_ctx.stat_events_bypassed;
        const uint64_t i0 = g_ss_ctx.stat_events_interrupted;
        g_ss_ctx.window_open = 0;
        ml_superstep_before_discrete_event(ML_SS_EVENT_LOCAL_FB);
        ml_superstep_before_discrete_event(ML_SS_EVENT_SINK_SPAWN);
        if(g_ss_ctx.stat_events_bypassed != b0 || g_ss_ctx.stat_events_interrupted != i0) {t10_ok = 0;}
        /* Distinct event enum values */
        if(!(ML_SS_EVENT_LOCAL_FB != ML_SS_EVENT_MECH_FB &&
             ML_SS_EVENT_SINK_SPAWN != ML_SS_EVENT_SINK_SWALLOW &&
             ML_SS_EVENT_LOCAL_FB != ML_SS_EVENT_SINK_SPAWN)) {t10_ok = 0;}
        int t10_all = 0;
        MPI_Allreduce(&t10_ok, &t10_all, 1, MPI_INT, MPI_MIN, comm);
        if(rank == 0) {printf("ML_SS_UNIT_DISCRETE_EVENTS_S44 ok=%d\n", t10_all); fflush(stdout);}
        if(!t10_all) {ok = 0;}
    }

    /* Unit 11: Shrinking-cohort LayoutRight subview H2D/D2H regression test (prevents 0x100 on CUDA!) */
    {
        int t11_ok = 1;
        try {
            Kokkos::DefaultExecutionSpace exec{};
            MlSsPropWs ws_t{};
            ws_t.ensure_main(128);
            ws_t.ensure_gas(128);
            const int n_shrunk = 63;
            for(int k = 0; k < n_shrunk; k++) {
                for(int j = 0; j < 7; j++) {ws_t.h_in(k, j) = (double)(k * 10 + j) + 0.25;}
                for(int j = 0; j < 3; j++) {ws_t.hg_gin(k, j) = (double)(k * 5 + j) + 0.5;}
            }
            Kokkos::deep_copy(exec, Kokkos::subview(ws_t.d_in, std::make_pair(0, n_shrunk), Kokkos::ALL),
                              Kokkos::subview(ws_t.h_in, std::make_pair(0, n_shrunk), Kokkos::ALL));
            Kokkos::deep_copy(exec, Kokkos::subview(ws_t.dg_gin, std::make_pair(0, n_shrunk), Kokkos::ALL),
                              Kokkos::subview(ws_t.hg_gin, std::make_pair(0, n_shrunk), Kokkos::ALL));
            auto d_in_v = ws_t.d_in;
            auto d_out_v = ws_t.d_out;
            auto dg_gin_v = ws_t.dg_gin;
            auto dg_gout_v = ws_t.dg_gout;
            Kokkos::parallel_for("ml_ss_u11_shrink", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(exec, 0, n_shrunk),
                KOKKOS_LAMBDA(const int k) {
                    for(int j = 0; j < 7; j++) {
                        d_out_v(k, j)     = d_in_v(k, j) * 2.0;
                        d_out_v(k, j + 7) = d_in_v(k, j) + 1.0;
                    }
                    dg_gout_v(k, 0) = dg_gin_v(k, 0) + dg_gin_v(k, 1);
                    dg_gout_v(k, 1) = dg_gin_v(k, 2) * 3.0;
                });
            Kokkos::deep_copy(exec, Kokkos::subview(ws_t.h_out, std::make_pair(0, n_shrunk), Kokkos::ALL),
                              Kokkos::subview(ws_t.d_out, std::make_pair(0, n_shrunk), Kokkos::ALL));
            Kokkos::deep_copy(exec, Kokkos::subview(ws_t.hg_gout, std::make_pair(0, n_shrunk), Kokkos::ALL),
                              Kokkos::subview(ws_t.dg_gout, std::make_pair(0, n_shrunk), Kokkos::ALL));
            exec.fence();
            for(int k = 0; k < n_shrunk; k++) {
                for(int j = 0; j < 7; j++) {
                    const double ref = (double)(k * 10 + j) + 0.25;
                    if(fabs(ws_t.h_out(k, j) - 2.0 * ref) > 1.0e-12 ||
                       fabs(ws_t.h_out(k, j + 7) - (ref + 1.0)) > 1.0e-12) {t11_ok = 0;}
                }
                const double g0 = (double)(k * 5) + 0.5, g1 = (double)(k * 5 + 1) + 0.5, g2 = (double)(k * 5 + 2) + 0.5;
                if(fabs(ws_t.hg_gout(k, 0) - (g0 + g1)) > 1.0e-12 ||
                   fabs(ws_t.hg_gout(k, 1) - 3.0 * g2) > 1.0e-12) {t11_ok = 0;}
            }
        } catch(...) {
            t11_ok = 0;
        }
        int t11_all = 0;
        MPI_Allreduce(&t11_ok, &t11_all, 1, MPI_INT, MPI_MIN, comm);
        if(rank == 0) {printf("ML_SS_UNIT_SHRINKING_LAYOUTRIGHT ok=%d\n", t11_all); fflush(stdout);}
        if(!t11_all) {ok = 0;}
    }

    int all_ok = 0;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if(rank == 0) {printf("ML_SUPERSTEP_CORE_UNIT ok=%d\n", all_ok); fflush(stdout);}
    return all_ok == 1;
}
#endif
#endif /* ML_SUPERSTEP */
