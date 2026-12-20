// Unit tests for pairwise-antisymmetric DGCL swept-volume flux and cross-bin transfer.
#include "test_harness.h"
#include <cmath>
#include <limits>

// 1. Default (MFV / neither MFM flag defined)
#undef HYDRO_MESHLESS_FINITE_MASS
#undef HYDRO_DUAL_MOMENT_CLOSURE
#undef HYDRO_MFM_NO_SM_SWEPT_VOL
#include "../../src/hydro/swept_volume_flux.h"
static constexpr bool kSmDefaultMfv = HYDRO_SWEPT_VOLUME_INCLUDE_MFM_SM;

// 2. Unclosed MFM + HYDRO_EXPLICIT_SWEPT_VOLUME (no HYDRO_DUAL_MOMENT_CLOSURE)
#define HYDRO_MESHLESS_FINITE_MASS 1
#undef HYDRO_DUAL_MOMENT_CLOSURE
#undef HYDRO_MFM_NO_SM_SWEPT_VOL
#include "../../src/hydro/swept_volume_flux.h"
static constexpr bool kSmUnclosedMfm = HYDRO_SWEPT_VOLUME_INCLUDE_MFM_SM;

// 3. Closed MFM + HYDRO_DUAL_MOMENT_CLOSURE
#define HYDRO_DUAL_MOMENT_CLOSURE 1
#include "../../src/hydro/swept_volume_flux.h"
static constexpr bool kSmClosedMfm = HYDRO_SWEPT_VOLUME_INCLUDE_MFM_SM;

// 4. MFM with diagnostic ablation flag HYDRO_MFM_NO_SM_SWEPT_VOL
#define HYDRO_MFM_NO_SM_SWEPT_VOL 1
#include "../../src/hydro/swept_volume_flux.h"
static constexpr bool kSmAblatedMfm = HYDRO_SWEPT_VOLUME_INCLUDE_MFM_SM;

#undef HYDRO_MESHLESS_FINITE_MASS
#undef HYDRO_DUAL_MOMENT_CLOSURE
#undef HYDRO_MFM_NO_SM_SWEPT_VOL

static constexpr double EPS = 1e-14;

namespace {

struct Vec3d {
    double x, y, z;
};

static inline double dot3(const Vec3d &a, const Vec3d &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline double norm3(const Vec3d &a) {
    return std::sqrt(dot3(a, a));
}

struct EdgeSpec {
    int i, j;
    Vec3d A_ij;    // Face_Area_Vec seen by i (points j -> i); j sees -A_ij
    double P_M;    // symmetric Riemann contact pressure
    double S_M_ij; // contact speed along n_unit(i,j); j sees -S_M_ij
    double vsig;   // physical pair signal velocity
};

// Build a 4-cell 3D meshless graph whose pairwise faces satisfy A_ji = -A_ij strictly,
// while shock/contact orientation & magnitude guards leave non-zero per-cell closure
// residuals sum_j A_ij != 0 (as behind strong shocks such as 3D Sedov).
static std::vector<EdgeSpec> make_capped_unclosed_graph() {
    return {
        {0, 1, { 0.42, -0.11,  0.07}, 3.5,  0.28, 2.4},
        {0, 2, {-0.19,  0.33, -0.15}, 2.1, -0.14, 2.1},
        {0, 3, { 0.08,  0.05,  0.29}, 1.8,  0.09, 1.9},
        {1, 2, { 0.27,  0.24, -0.06}, 4.2, -0.31, 2.8},
        {1, 3, {-0.13,  0.18,  0.22}, 2.9,  0.17, 2.3},
        {2, 3, { 0.35, -0.21,  0.12}, 1.4, -0.06, 1.7},
    };
}

static hydro_swept_volume_pair_in make_directed_pair(
    const EdgeSpec &e,
    bool forward,
    const Vec3d *vel_code,
    const Vec3d *pvel_code,
    const double *dt,
    const double *vol,
    const double *vol_target,
    double cf_atime,
    double dgcl_alpha,
    bool include_sm,
    bool use_pvel_frame)
{
    const int i = forward ? e.i : e.j;
    const int j = forward ? e.j : e.i;
    const Vec3d A = forward ? e.A_ij : Vec3d{-e.A_ij.x, -e.A_ij.y, -e.A_ij.z};
    const double A_norm = norm3(A);
    const Vec3d n_unit = {A.x / A_norm, A.y / A_norm, A.z / A_norm};

    const Vec3d &vi = vel_code[i];
    const Vec3d &vj = vel_code[j];
    const Vec3d v_frame_code = use_pvel_frame
        ? Vec3d{0.5 * (pvel_code[i].x + pvel_code[j].x),
                0.5 * (pvel_code[i].y + pvel_code[j].y),
                0.5 * (pvel_code[i].z + pvel_code[j].z)}
        : Vec3d{0.5 * (vi.x + vj.x),
                0.5 * (vi.y + vj.y),
                0.5 * (vi.z + vj.z)};

    hydro_swept_volume_pair_in in{};
    in.Face_Area_Norm    = A_norm;
    in.face_area_dot_vel = dot3(v_frame_code, n_unit) / cf_atime;
    in.face_vel_i        = dot3(vi, n_unit) / cf_atime;
    in.face_vel_j        = dot3(vj, n_unit) / cf_atime;
    in.riemann_P_M       = e.P_M;
    in.riemann_S_M       = forward ? e.S_M_ij : -e.S_M_ij;
    in.kernel_vsig       = e.vsig;
    in.cf_atime          = cf_atime;
    in.cf_a3inv          = 1.0 / (cf_atime * cf_atime * cf_atime);
    in.dt_hydrostep_i    = dt[i];
    in.dt_hydrostep_j    = dt[j];
    in.V_i               = vol[i];
    in.V_j               = vol[j];
    in.Volume_Target_i   = vol_target[i];
    in.Volume_Target_j   = vol_target[j];
    in.dgcl_reg_alpha    = dgcl_alpha;
    in.include_mfm_sm    = include_sm;
    return in;
}

} // namespace

TEST_CASE("swept_volume_flux: MFM S_M preprocessor guard active with and without closure") {
    CHECK(!kSmDefaultMfv);
    CHECK(kSmUnclosedMfm);
    CHECK(kSmClosedMfm);
    CHECK(!kSmAblatedMfm);
}

TEST_CASE("swept_volume_flux: exact pairwise antisymmetry & volume conservation on unclosed/capped faces (same-bin)") {
    const auto edges = make_capped_unclosed_graph();

    // Verify the test graph genuinely has unclosed cells (sum_j A_ij != 0), as when guards fire.
    Vec3d cell_residual[4] = {};
    for (const auto &e : edges) {
        cell_residual[e.i].x += e.A_ij.x;
        cell_residual[e.i].y += e.A_ij.y;
        cell_residual[e.i].z += e.A_ij.z;
        cell_residual[e.j].x -= e.A_ij.x;
        cell_residual[e.j].y -= e.A_ij.y;
        cell_residual[e.j].z -= e.A_ij.z;
    }
    CHECK(norm3(cell_residual[0]) > 0.1);

    const Vec3d boost = {14.0, -9.5, 6.25};
    Vec3d vel[4] = {
        { 1.2 + boost.x, -0.7 + boost.y,  0.4 + boost.z},
        {-0.9 + boost.x,  1.5 + boost.y, -0.3 + boost.z},
        { 0.5 + boost.x,  0.2 + boost.y,  1.1 + boost.z},
        {-0.4 + boost.x, -1.3 + boost.y, -0.8 + boost.z},
    };
    Vec3d pvel[4] = {
        { 1.0 + boost.x, -0.5 + boost.y,  0.3 + boost.z},
        {-0.7 + boost.x,  1.3 + boost.y, -0.2 + boost.z},
        { 0.4 + boost.x,  0.3 + boost.y,  0.9 + boost.z},
        {-0.3 + boost.x, -1.1 + boost.y, -0.6 + boost.z},
    };
    const double dt[4]  = {0.02, 0.02, 0.02, 0.02};
    const double vol[4] = {0.92, 1.15, 0.87, 1.06};
    const double vt[4]  = {1.00, 1.00, 1.00, 1.00};

    for (bool is_mfm : {false, true}) {
        double dvol_cell[4]  = {0.0, 0.0, 0.0, 0.0};
        double dtvol_cell[4] = {0.0, 0.0, 0.0, 0.0};
        for (const auto &e : edges) {
            const auto in_ij = make_directed_pair(
                e, true, vel, pvel, dt, vol, vt, 0.8, 0.02, is_mfm, !is_mfm);
            const auto in_ji = make_directed_pair(
                e, false, vel, pvel, dt, vol, vt, 0.8, 0.02, is_mfm, !is_mfm);

            const auto out_ij = hydro_compute_swept_volume_pair(in_ij);
            const auto out_ji = hydro_compute_swept_volume_pair(in_ji);

            // Equal timesteps: cross-bin j atomic write must be identically zero (no double-counting).
            CHECK_CLOSE(out_ij.dvolume_j_crossbin, 0.0, EPS);
            CHECK_CLOSE(out_ji.dvolume_j_crossbin, 0.0, EPS);

            // Pairwise antisymmetry must hold edge-by-edge even though sum_j A_ij != 0.
            CHECK_CLOSE(out_ij.dt_volume_rate_i + out_ji.dt_volume_rate_i, 0.0, EPS);
            CHECK_CLOSE(out_ij.dvolume_i + out_ji.dvolume_i, 0.0, EPS);

            dvol_cell[e.i]  += out_ij.dvolume_i;
            dvol_cell[e.j]  += out_ji.dvolume_i;
            dtvol_cell[e.i] += out_ij.dt_volume_rate_i;
            dtvol_cell[e.j] += out_ji.dt_volume_rate_i;
        }
        const double total_dvol  = dvol_cell[0] + dvol_cell[1] + dvol_cell[2] + dvol_cell[3];
        const double total_dtvol = dtvol_cell[0] + dtvol_cell[1] + dtvol_cell[2] + dtvol_cell[3];
        CHECK_CLOSE(total_dvol, 0.0, EPS);
        CHECK_CLOSE(total_dtvol, 0.0, EPS);
    }
}

TEST_CASE("swept_volume_flux: hierarchical multi-bin conservation (sub-step and sync-step)") {
    const auto edges = make_capped_unclosed_graph();
    const Vec3d vel[4] = {
        { 3.1, -2.4,  1.7},
        {-1.8,  4.2, -0.9},
        { 2.5,  0.6, -3.3},
        {-2.0, -1.5,  2.8},
    };
    const double dt[4]  = {0.005, 0.010, 0.020, 0.040};
    const double vol[4] = {0.85, 1.20, 0.95, 1.00};
    const double vt[4]  = {0.98, 1.02, 1.00, 1.00};

    // Case A: Sub-step where cells 0 and 1 are active, cells 2 and 3 are inactive.
    // Case B: Sync-step where all 4 cells are active simultaneously with unequal dt.
    for (int active_max_idx : {1, 3}) {
        double dvol_cell[4] = {0.0, 0.0, 0.0, 0.0};
        for (const auto &e : edges) {
            // Forward evaluation if e.i is active
            if (e.i <= active_max_idx) {
                const auto in_ij = make_directed_pair(
                    e, true, vel, vel, dt, vol, vt, 0.65, 0.02, true, false);
                const auto out_ij = hydro_compute_swept_volume_pair(in_ij);
                dvol_cell[e.i] += out_ij.dvolume_i;
                dvol_cell[e.j] += out_ij.dvolume_j_crossbin;
                // dt[e.i] < dt[e.j] for every edge (i < j): i and j increments must cancel exactly.
                CHECK(std::fabs(out_ij.dvolume_i) > 1e-6);
                CHECK_CLOSE(out_ij.dvolume_i + out_ij.dvolume_j_crossbin, 0.0, EPS);
            }
            // Reverse evaluation if e.j is also active (sync-step: dt[e.j] > dt[e.i], so slower j must add 0!)
            if (e.j <= active_max_idx) {
                const auto in_ji = make_directed_pair(
                    e, false, vel, vel, dt, vol, vt, 0.65, 0.02, true, false);
                const auto out_ji = hydro_compute_swept_volume_pair(in_ji);
                CHECK_CLOSE(out_ji.dvolume_i, 0.0, EPS);
                CHECK_CLOSE(out_ji.dvolume_j_crossbin, 0.0, EPS);
                dvol_cell[e.j] += out_ji.dvolume_i;
                dvol_cell[e.i] += out_ji.dvolume_j_crossbin;
            }
        }
        const double total_dvol = dvol_cell[0] + dvol_cell[1] + dvol_cell[2] + dvol_cell[3];
        CHECK_CLOSE(total_dvol, 0.0, EPS);
    }
}

TEST_CASE("swept_volume_flux: cosmological cf_atime & cf_a3inv scaling of physical S_M and kernel_vsig") {
    // Riemann_solver (reimann.h:168) and effective_soundspeed / MaxSignalVel (timestep.cc:103)
    // already return S_M and kernel_vsig in PHYSICAL velocity units, while Face_Area_Norm is in
    // physical area units (a^2 * A_com) and Volume_ExplicitInt is comoving volume (V_phys * a^-3).
    const double a      = 0.4;
    const double a3inv  = 1.0 / (a * a * a); // 15.625
    const double A_com  = 1.25;
    const double A_phys = a * a * A_com;     // 0.20
    const double v_frame_phys = 1.50;
    const double S_M_phys     = 0.85;
    const double vsig_phys    = 3.20;
    const double dt_phys      = 0.05;

    hydro_swept_volume_pair_in in{};
    in.Face_Area_Norm    = A_phys;
    in.face_area_dot_vel = v_frame_phys;
    in.face_vel_i        = 2.30; // nonzero particle velocity: must NOT pollute pairwise dV/dt
    in.face_vel_j        = -0.70;
    in.riemann_P_M       = 2.5;
    in.riemann_S_M       = S_M_phys;
    in.kernel_vsig       = vsig_phys;
    in.cf_atime          = a;
    in.cf_a3inv          = a3inv;
    in.dt_hydrostep_i    = dt_phys;
    in.dt_hydrostep_j    = 2.0 * dt_phys;
    in.V_i               = 0.80;
    in.V_j               = 1.20;
    in.Volume_Target_i   = 1.00;
    in.Volume_Target_j   = 1.00;
    in.dgcl_reg_alpha    = 0.0;
    in.include_mfm_sm    = true;

    // 1. Pure MFM physical PdV consistency: dE_int,i = +P_M * A_phys * (v_frame_phys + S_M_phys) == -P_M * dV_phys/dt
    const auto out_no_reg = hydro_compute_swept_volume_pair(in);
    const double expected_rate_phys = -A_phys * (v_frame_phys + S_M_phys);
    const double expected_dvol_com  = expected_rate_phys * dt_phys * a3inv;
    CHECK_CLOSE(out_no_reg.dt_volume_rate_i, expected_rate_phys, EPS);
    CHECK_CLOSE(out_no_reg.dvolume_i, expected_dvol_com, EPS);
    CHECK_CLOSE(out_no_reg.dvolume_j_crossbin, -expected_dvol_com, EPS);

    // 2. Unclosed MFM must include S_M via kSmUnclosedMfm
    in.include_mfm_sm = kSmUnclosedMfm;
    const auto out_unclosed_mfm = hydro_compute_swept_volume_pair(in);
    CHECK_CLOSE(out_unclosed_mfm.dt_volume_rate_i, expected_rate_phys, EPS);

    // 3. With DGCL volume regularization active: kernel_vsig is already physical (0.5 * vsig_phys, no / cf_atime)
    in.dgcl_reg_alpha = 0.04;
    const auto out_reg = hydro_compute_swept_volume_pair(in);
    const double dv_err = (1.00 - 0.80) - (1.00 - 1.20); // +0.40
    const double expected_reg_rate = expected_rate_phys + 0.04 * A_phys * (0.5 * vsig_phys) * (dv_err / 2.00);
    CHECK_CLOSE(out_reg.dt_volume_rate_i, expected_reg_rate, EPS);
    CHECK_CLOSE(out_reg.dvolume_i, expected_reg_rate * dt_phys * a3inv, EPS);
}

TEST_CASE("swept_volume_flux: Riemann validity guards and Volume_Target fallbacks") {
    hydro_swept_volume_pair_in base{};
    base.Face_Area_Norm    = 0.5;
    base.face_area_dot_vel = 1.2;
    base.face_vel_i        = -0.4;
    base.face_vel_j        = 0.7;
    base.riemann_P_M       = 1.0;
    base.riemann_S_M       = 0.6;
    base.kernel_vsig       = 2.0;
    base.cf_atime          = 1.0;
    base.cf_a3inv          = 1.0;
    base.dt_hydrostep_i    = 0.1;
    base.dt_hydrostep_j    = 0.1;
    base.V_i               = 0.75;
    base.V_j               = 1.25;
    base.Volume_Target_i   = 0.0;
    base.Volume_Target_j   = 0.0;
    base.dgcl_reg_alpha    = 0.0;
    base.include_mfm_sm    = true;

    const double frame_only = -0.5 * 1.2;

    // P_M == 0, P_M < 0, NaN P_M, and Inf/NaN S_M must all omit the S_M contact term cleanly.
    {
        auto in = base; in.riemann_P_M = 0.0;
        CHECK_CLOSE(hydro_compute_swept_volume_pair(in).dt_volume_rate_i, frame_only, EPS);
    }
    {
        auto in = base; in.riemann_P_M = -1.0;
        CHECK_CLOSE(hydro_compute_swept_volume_pair(in).dt_volume_rate_i, frame_only, EPS);
    }
    {
        auto in = base; in.riemann_P_M = std::numeric_limits<double>::quiet_NaN();
        CHECK_CLOSE(hydro_compute_swept_volume_pair(in).dt_volume_rate_i, frame_only, EPS);
    }
    {
        auto in = base; in.riemann_S_M = std::numeric_limits<double>::infinity();
        CHECK_CLOSE(hydro_compute_swept_volume_pair(in).dt_volume_rate_i, frame_only, EPS);
    }

    // Volume_Target fallback: when Volume_Target <= 0, V1 falls back to V_i / V_j (giving dv_err == 0).
    {
        auto in = base;
        in.include_mfm_sm = false;
        in.dgcl_reg_alpha = 0.05;
        in.Volume_Target_i = 0.0; // falls back to V_i = 0.75
        in.Volume_Target_j = 0.0; // falls back to V_j = 1.25 -> dv_err = 0
        CHECK_CLOSE(hydro_compute_swept_volume_pair(in).dt_volume_rate_i, frame_only, EPS);

        // One side with positive target, other side falling back to V_j:
        in.Volume_Target_i = 1.15; // V1_i - V_i = +0.40, V1_j - V_j = 0, denom = 2.40
        const double expected_one = frame_only + 0.05 * 0.5 * 1.0 * (0.40 / 2.40);
        CHECK_CLOSE(hydro_compute_swept_volume_pair(in).dt_volume_rate_i, expected_one, EPS);

        // Degenerate zero-volume guard (denom_v == 0 must not produce NaN):
        in.V_i = 0.0; in.V_j = 0.0; in.Volume_Target_i = 0.0; in.Volume_Target_j = 0.0;
        CHECK_CLOSE(hydro_compute_swept_volume_pair(in).dt_volume_rate_i, frame_only, EPS);
    }
}

TEST_MAIN()
