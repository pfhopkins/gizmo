/* Standalone end-to-end GIZMO <-> librumi.a coupling test harness.
 * Compiles and links the unmodified src/gravity/rumi/{rumi_coupling.cc,rumi_params.cc},
 * src/galaxy_sf/{single_star_mergers.cc,single_star_record.cc}, and Makefile.rumi against
 * an installed librumi.a + Kokkos 5.0, exercising all 8 host-library bridge invariants.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "declarations/allvars.h"
#include "core/proto.h"
#include "galaxy_sf/single_star_record.h"
#include "galaxy_sf/single_star_mergers.h"
#include "galaxy_sf/stellar_evolution_tables.h"
#include "gravity/rumi/rumi_proto.h"
#include "rumi_lib.h"

/* ---- Global definitions for GIZMO stubs ---- */
int ThisTask = 0;
int NTask = 1;
int NumPart = 0;
int RestartFlag = 0;
int TreeMomentsStaleFlag = 0;
int TreeReconstructFlag = 0;
struct global_data_all_processes All;
struct particle_data *P = nullptr;
std::vector<int> ActiveParticleList;
char TimeBinActive[TIMEBINS];
int TimeBinCount[TIMEBINS];
int FirstInTimeBin[TIMEBINS];
int LastInTimeBin[TIMEBINS];
int NextInTimeBin[128];
int PrevInTimeBin[128];

/* Analytic Stella table accessors exercising the exact host-accessor ABI of stellar_evolution_tables.h */
double single_star_age_yr(int i) { return (All.Time - P[i].StellarAge) * UNIT_TIME_IN_GYR * 1.0e9; }
double stellar_lifetime(double logM, double) { return 1.0e10 * std::pow(10.0, -2.0 * logM); }
double stellar_t_PMS(double, double) { return 1.0e5; }
double stellar_t_MS_start(double, double) { return 0.0; }
double stellar_t_MS_end(double logM, double logZ) { return 0.9 * stellar_lifetime(logM, logZ); }
double stellar_log_R_cm(double logM, double, double log_age) {
    const double R_cm = 6.957e10 * std::pow(10.0, 0.7 * logM) * (1.0 + 0.05 * (log_age - 2.0));
    return std::log10(R_cm);
}
double single_star_wind_cumulative(double logM, double, double log_age) {
    return 0.01 * std::pow(10.0, logM) * std::max(0.0, log_age - 2.0);
}

int g_endrun_last = 0;
void endrun(int code) {
    g_endrun_last = code;
    std::fprintf(stderr, "FATAL: endrun(%d) called in harness\n", code);
    std::exit(2);
}

namespace {

int g_checks = 0;
int g_fails = 0;

void check(const char *label, bool ok, double got = 0.0, double bound = 0.0) {
    g_checks++;
    if (!ok) {
        g_fails++;
        std::printf("  FAIL %-64s (got %.6e, ref/bound %.6e)\n", label, got, bound);
    } else {
        std::printf("  ok   %-64s (%.3e)\n", label, got);
    }
}

void reset_timebins() {
    for (int b = 0; b < TIMEBINS; b++) {
        TimeBinActive[b] = 0;
        TimeBinCount[b] = 0;
        FirstInTimeBin[b] = -1;
        LastInTimeBin[b] = -1;
    }
    for (int i = 0; i < 128; i++) {
        NextInTimeBin[i] = -1;
        PrevInTimeBin[i] = -1;
    }
}

void insert_in_bin(int i, int bin) {
    P[i].TimeBin = bin;
    P[i].dt_step = GET_INTEGERTIME_FROM_TIMEBIN(bin);
    PrevInTimeBin[i] = -1;
    NextInTimeBin[i] = FirstInTimeBin[bin];
    if (FirstInTimeBin[bin] >= 0) PrevInTimeBin[FirstInTimeBin[bin]] = i;
    FirstInTimeBin[bin] = i;
    if (LastInTimeBin[bin] < 0) LastInTimeBin[bin] = i;
    TimeBinCount[bin]++;
}

void attach_star_record(int i, double M_msun, double Z, uint8_t event_bits = 0) {
    struct single_star_record r;
    std::memset(&r, 0, sizeof(r));
    r.M_drawn = M_msun;
    r.M_birth = M_msun;
    r.Z_birth = Z;
    r.event_bits = event_bits;
    P[i].StarIdx = single_star_record_new(&r);
}

void step_kdk_bridge(int bin_active) {
    const integertime ti_step = GET_INTEGERTIME_FROM_TIMEBIN(bin_active);
    for (int b = 0; b < TIMEBINS; b++) TimeBinActive[b] = (b <= bin_active) ? 1 : 0;
    ActiveParticleList.clear();
    for (int i = 0; i < NumPart; i++) {
        if (P[i].Mass > 0 && TimeBinActive[P[i].TimeBin]) {
            P[i].Ti_begstep = All.Ti_Current;
            P[i].Ti_current = All.Ti_Current;
            ActiveParticleList.push_back(i);
        }
    }
    rumi_limit_timesteps();
    const integertime actual_step = GET_INTEGERTIME_FROM_TIMEBIN(P[ActiveParticleList[0]].TimeBin);
    rumi_integrate();
    /* GIZMO drift along the chord velocity set by rumi_integrate */
    const double dt_drift = actual_step * All.Timebase_interval;
    for (int i = 0; i < NumPart; i++) {
        if (P[i].Type == 4 && P[i].RumiIntegrated) {
            for (int k = 0; k < 3; k++) P[i].Pos[k] += P[i].Vel[k] * dt_drift;
            P[i].Ti_current += actual_step;
        }
    }
    All.Ti_Current += actual_step;
    All.Time = All.Ti_Current * All.Timebase_interval;
    for (int b = 0; b < TIMEBINS; b++) TimeBinActive[b] = 1;
    rumi_finish_drift();
    (void)ti_step;
}

}  // namespace

int main(int argc, char **argv) {
    const std::string work_dir = (argc > 1) ? argv[1] : "/tmp/gku-rumi-test/run";
    std::string cmd = "rm -rf " + work_dir + " && mkdir -p " + work_dir;
    (void)std::system(cmd.c_str());

    std::printf("=== GIZMO STARS_INTEGRATED_BY_RUMI <-> librumi.a Bridge Verification ===\n");

    /* 1. Parameter registration & defaults */
    {
        char tags[32][50] = {};
        void *addrs[32] = {};
        int ids[32] = {};
        std::memset(&All, 0, sizeof(All));
        const int nt = rumi_register_params(tags, addrs, ids, 0, 32, 1, 2, 3);
        check("rumi_register_params registers 10 tags", nt == 10, nt, 10);
        for (int k = 0; k < nt; k++) rumi_param_default(tags[k], addrs[k]);
        check("default RumiNumRanks == 1", All.RumiNumRanks == 1, All.RumiNumRanks, 1);
        check("default RumiPrintInterval == 64", All.RumiPrintInterval == 64, All.RumiPrintInterval, 64);
    }

    /* Write RUMI++ cluster config */
    const std::string cfg_path = work_dir + "/rumi_config.txt";
    {
        std::ofstream f(cfg_path);
        f << "COLLISIONAL = true\n"
          << "INTEGRATOR = hhs\n"
          << "ETA_RESTART = 0\n"
          << "SSE_ENABLED = false\n"
          << "TIDAL_FIELD = none\n"
          << "SOFTENING_PC = 0\n"
          << "PN_ORDER = 7\n"
          << "M_PN = 5.0\n"
          << "PN_BH_ONLY = true\n"
          << "R_NGB = 0.05\n"
          << "R_NGB_MAX = 0.2\n"
          << "ETA_GBS = 1e-11\n"
          << "R_ESCAPE_RH = 0\n"
          << "R_ESCAPE_RJ = 0\n"
          << "PROFILING = off\n";
    }

    /* Code units: 1 pc, 1 Msun, 1 km/s -> All.G = 4.300917270036279e-3 */
    All.ComovingIntegrationOn = 0;
    All.G = 4.300917270036279e-3;
    All.Timebase_interval = 1.0e-7;   /* code time per integer tick */
    All.Ti_Current = 0;
    All.Time = 0.0;
    All.Ti_nextoutput = -1;
    All.TimeBetSnapshot = 0.0;
    All.OutputListOn = 0;
    All.IMFSampleStellarMassCut = 0.08;
    std::snprintf(All.RumiConfigFile, sizeof(All.RumiConfigFile), "%s", cfg_path.c_str());
    std::snprintf(All.OutputDir, sizeof(All.OutputDir), "%s/out", work_dir.c_str());
    All.RumiNumRanks = 1;
    All.RumiNumThreads = 1;
    All.RumiDeviceId = -1;
    All.RumiPrintInterval = 1;
    All.RumiReplayDump = 0;
    All.RumiStarMaxTimestep = 0.0;

    static struct particle_data pbuf[32];
    std::memset(pbuf, 0, sizeof(pbuf));
    P = pbuf;
    reset_timebins();

    /* 2. rumi_init & build_id match against Makefile.rumi */
    rumi_init();
    check("Makefile.rumi RUMI_LIB_ID_MK matches rumi_lib::build_id()",
          std::strcmp(rumi_lib_id_string(), rumi_lib::build_id()) == 0);

    /* Set up hierarchical triple: 4 Msun + 2 Msun inner binary (a = 1e-3 pc, e = 0.5) + 1 Msun tertiary (a_out = 2e-2 pc) */
    NumPart = 3;
    const double G = All.G;
    const double a_in = 1.0e-3, e_in = 0.5, m1 = 4.0, m2 = 2.0, m12 = m1 + m2;
    const double r_apo = a_in * (1.0 + e_in);
    const double v_apo = std::sqrt(G * m12 * (1.0 - e_in) / (a_in * (1.0 + e_in)));
    P[0].ID = 101; P[0].Type = 4; P[0].Mass = m1;
    P[0].Pos[0] = -m2 / m12 * r_apo; P[0].Vel[1] = -m2 / m12 * v_apo;
    P[1].ID = 102; P[1].Type = 4; P[1].Mass = m2;
    P[1].Pos[0] = +m1 / m12 * r_apo; P[1].Vel[1] = +m1 / m12 * v_apo;
    const double a_out = 2.0e-2, m3 = 1.0, mtot = m12 + m3;
    const double v_out = std::sqrt(G * mtot / a_out);
    for (int i = 0; i < 2; i++) { P[i].Pos[0] -= m3 / mtot * a_out; P[i].Vel[1] -= m3 / mtot * v_out; }
    P[2].ID = 103; P[2].Type = 4; P[2].Mass = m3;
    P[2].Pos[0] = m12 / mtot * a_out; P[2].Vel[1] = m12 / mtot * v_out;

    const int bin = 10;   /* dt_ticks = 1024 -> dt = 1.024e-4 code TU */
    for (int i = 0; i < 3; i++) {
        P[i].StellarAge = -1.0e-3;   /* ~1 Myr old */
        for (int k = 0; k < NUM_METAL_SPECIES; k++) P[i].Metallicity[k] = 0.014;
        attach_star_record(i, P[i].Mass, 0.014);
        insert_in_bin(i, bin);
        TimeBinActive[bin] = 1;
        ActiveParticleList.push_back(i);
    }

    /* Before first RUMI++ step, rumi_direct_gravity_needed() must be 1; simulate opening direct kick to verify stripping */
    check("rumi_direct_gravity_needed() == 1 before membership", rumi_direct_gravity_needed() == 1, 1, 1);
    const double fake_acc[3] = {12.5, -7.25, 3.0};
    const double dtk_half = 0.5 * GET_INTEGERTIME_FROM_TIMEBIN(bin) * All.Timebase_interval;
    double v0_init[3][3];
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
            v0_init[i][k] = P[i].Vel[k];
            double dv = fake_acc[k] * All.G * dtk_half;
            P[i].Vel[k] += dv;
            P[i].dp[k] += P[i].Mass * dv;
            SingleStars.rumi[single_star_slot(P[i].StarIdx)].direct_acc[k] = fake_acc[k];
        }
    }

    /* Advance 3 KDK bridge steps: direct_acc is stripped on step 1, chord drift lands on target_pos, momentum conserved */
    for (int s = 0; s < 3; s++) step_kdk_bridge(bin);

    ActiveParticleList = {0, 1, 2};
    check("rumi_direct_gravity_needed() == 0 once all stars are members", rumi_direct_gravity_needed() == 0, 0, 0);

    double p_tot[3] = {0, 0, 0}, dp_err = 0.0;
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
            p_tot[k] += P[i].Mass * P[i].Vel[k];
            dp_err = std::max(dp_err, std::fabs(P[i].dp[k] - P[i].Mass * (P[i].Vel[k] - v0_init[i][k])));
        }
    }
    const double p_norm = std::sqrt(p_tot[0]*p_tot[0] + p_tot[1]*p_tot[1] + p_tot[2]*p_tot[2]);
    check("3-step KDK bridge: direct_acc stripped & total |P| <= 1e-13", p_norm <= 1e-13, p_norm, 1e-13);
    check("3-step KDK bridge: P[i].dp tracks M * dVel to <= 1e-14", dp_err <= 1e-14, dp_err, 1e-14);

    /* 3. Mid-step output split + rumi_swap_output_state bit-exact round-trip */
    {
        const integertime ti_step = GET_INTEGERTIME_FROM_TIMEBIN(bin);
        All.Ti_nextoutput = All.Ti_Current + ti_step / 2;
        for (int b = 0; b < TIMEBINS; b++) TimeBinActive[b] = 1;
        ActiveParticleList = {0, 1, 2};
        for (int i = 0; i < 3; i++) { P[i].Ti_begstep = All.Ti_Current; P[i].Ti_current = All.Ti_Current; }
        rumi_integrate();
        /* Drift half-way to All.Ti_nextoutput */
        const double dt_half = (ti_step / 2) * All.Timebase_interval;
        double chord_pos[3][3], chord_vel[3][3];
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) {
                P[i].Pos[k] += P[i].Vel[k] * dt_half;
                chord_pos[i][k] = P[i].Pos[k];
                chord_vel[i][k] = P[i].Vel[k];
            }
            P[i].Ti_current += ti_step / 2;
        }
        rumi_swap_output_state();   /* swap in mid_pos / mid_vel */
        double mid_diff = 0.0;
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 3; k++) mid_diff += std::fabs(P[i].Vel[k] - chord_vel[i][k]);
        check("mid-step split: rumi_swap_output_state installs true mid-step state", mid_diff > 1e-6, mid_diff, 1e-6);
        rumi_swap_output_state();   /* swap back */
        bool bit_exact = (std::memcmp(chord_pos[0], P[0].Pos, 3 * sizeof(double)) == 0) &&
                         (std::memcmp(chord_vel[0], P[0].Vel, 3 * sizeof(double)) == 0);
        check("mid-step split: second rumi_swap_output_state restores chord bit-for-bit", bit_exact);
        /* Finish remaining half-drift */
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) P[i].Pos[k] += P[i].Vel[k] * dt_half;
            P[i].Ti_current += ti_step - ti_step / 2;
        }
        All.Ti_Current += ti_step;
        All.Time = All.Ti_Current * All.Timebase_interval;
        All.Ti_nextoutput = -1;
        rumi_finish_drift();
    }

    /* 4. External GIZMO velocity kick (W_kick) + Stella wind mass loss & aging (set_mass -> E_sse) */
    {
        const double dv_ext[3] = {0.35, -0.20, 0.15};
        const double v_old[3] = {P[2].Vel[0], P[2].Vel[1], P[2].Vel[2]};
        const double dK_expected = 0.5 * P[2].Mass * (
            std::pow(v_old[0] + dv_ext[0], 2) + std::pow(v_old[1] + dv_ext[1], 2) + std::pow(v_old[2] + dv_ext[2], 2)
            - (v_old[0]*v_old[0] + v_old[1]*v_old[1] + v_old[2]*v_old[2]));
        for (int k = 0; k < 3; k++) P[2].Vel[k] += dv_ext[k];
        /* Also apply 0.05 Msun Stella wind mass loss on star 0 and age its radius */
        P[0].Mass -= 0.05;
        P[0].StellarAge -= 5.0e-3;
        step_kdk_bridge(bin);

        const auto &L = rumi_lib::ledger();
        check("external host kick booked in Ledger::W_kick to <= 1e-14",
              std::fabs(L.W_kick - dK_expected) <= 1e-14, std::fabs(L.W_kick - dK_expected), 1e-14);
        check("Stella wind mass loss triggered rumi_lib::set_mass (n_set_mass >= 1)",
              rumi_lib::timers().n_set_mass >= 1, (double)rumi_lib::timers().n_set_mass, 1.0);
    }

    /* 5. Spawn new star (#3) + remove star (#2 via PISN Mass -> 0): verifies E_set ledger conservation */
    {
        P[2].Mass = 0.0;   /* star 2 died in PISN */
        NumPart = 4;
        P[3].ID = 104; P[3].Type = 4; P[3].Mass = 1.5;
        P[3].Pos[0] = 0.03; P[3].Pos[1] = -0.01; P[3].Pos[2] = 0.005;
        P[3].Vel[0] = -0.2; P[3].Vel[1] = 0.4; P[3].Vel[2] = -0.1;
        P[3].StellarAge = -2.0e-3;
        attach_star_record(3, 1.5, 0.014);
        insert_in_bin(3, bin);
        step_kdk_bridge(bin);

        /* Parse rumi.txt last row and check ledger_residual / |E_ref| (column 6, 0-indexed col 5) */
        std::ifstream rf(std::string(All.OutputDir) + "/rumi.txt");
        std::string line, last_data;
        while (std::getline(rf, line)) {
            if (!line.empty() && line[0] != '#') last_data = line;
        }
        double step_col = 0, t_col = 0, E_col = 0, Eb_col = 0, resid_rel = 1.0;
        int n_col = 0;
        std::istringstream ss(last_data);
        ss >> step_col >> t_col >> n_col >> E_col >> Eb_col >> resid_rel;
        check("after kick + wind + PISN removal + star spawn: active N == 3", n_col == 3, n_col, 3);
        check("rumi.txt ledger_residual/|E_ref| conserved <= 1e-8 across all events",
              std::fabs(resid_rel) <= 1e-8, std::fabs(resid_rel), 1e-8);
    }

    /* 6. Head-on stellar collision -> RUMI++ merger_events -> star_mergers_apply (Hurley+2002 rejuvenation & metals) */
    {
        /* Replace stars with a head-on colliding MS pair: 10 Msun (Z=0.01) + 5 Msun (Z=0.04) separated by 2e-8 pc (~0.9 Rsun) */
        for (int i = 0; i < NumPart; i++) P[i].Mass = 0.0;
        reset_timebins();
        NumPart = 6;
        P[4].ID = 201; P[4].Type = 4; P[4].Mass = 10.0;
        P[4].Pos[0] = -1.0e-8; P[4].Vel[0] = +5.0; P[4].StellarAge = -1.0e-3;
        for (int k = 0; k < NUM_METAL_SPECIES; k++) P[4].Metallicity[k] = 0.01;
        attach_star_record(4, 10.0, 0.01);
        insert_in_bin(4, bin);

        P[5].ID = 202; P[5].Type = 4; P[5].Mass = 5.0;
        P[5].Pos[0] = +1.0e-8; P[5].Vel[0] = -10.0; P[5].StellarAge = -1.0e-3;
        for (int k = 0; k < NUM_METAL_SPECIES; k++) P[5].Metallicity[k] = 0.04;
        attach_star_record(5, 5.0, 0.04);
        insert_in_bin(5, bin);

        const long long rebuilds_before = rumi_lib::timers().n_rebuild;
        step_kdk_bridge(bin);   /* rebuilds to {201, 202} and collides them */

        int surv = (P[4].Mass > 0) ? 4 : 5;
        int vict = (surv == 4) ? 5 : 4;
        check("stellar collision: victim P[vict].Mass == 0", P[vict].Mass == 0.0, P[vict].Mass, 0.0);
        check("stellar collision: survivor Mass == 15.0 Msun",
              std::fabs(P[surv].Mass - 15.0) <= 1e-12, P[surv].Mass, 15.0);
        const double z_expect = (10.0 * 0.01 + 5.0 * 0.04) / 15.0;   /* 0.02 */
        check("stellar collision: survivor Metallicity mass-weighted == 0.02",
              std::fabs(P[surv].Metallicity[0] - z_expect) <= 1e-14, P[surv].Metallicity[0], z_expect);
        const int s_slot = single_star_slot(P[surv].StarIdx);
        check("stellar collision: SingleStars.M_drawn rejuvenated to 15.0 Msun",
              std::fabs(SingleStars.M_drawn[s_slot] - 15.0) <= 1e-12, SingleStars.M_drawn[s_slot], 15.0);
        check("stellar collision: SingleStars.Z_birth updated to 0.02",
              std::fabs(SingleStars.Z_birth[s_slot] - z_expect) <= 1e-14, SingleStars.Z_birth[s_slot], z_expect);

        /* Next step must NOT trigger a redundant set_particles rebuild for RUMI++'s own merged victim */
        const long long rebuilds_after_merge = rumi_lib::timers().n_rebuild;
        step_kdk_bridge(bin);
        check("post-merger step does not redundantly rebuild RUMI++ slots",
              rumi_lib::timers().n_rebuild == rebuilds_after_merge,
              (double)(rumi_lib::timers().n_rebuild - rebuilds_before), 1.0);
    }

    /* 7. Compact remnants (BH, NS, WD with SingleStars.event_bits != 0 while age < table lifetime):
     *    must pass r_rsun == 0 and Hurley compact-remnant kw (14=BH, 13=NS, 11=WD) to RUMI++! */
    {
        for (int i = 0; i < NumPart; i++) P[i].Mass = 0.0;
        reset_timebins();
        NumPart = 9;
        /* BH remnant: 15 Msun, SINGLE_STAR_EVENT_SN_DONE, young StellarAge so age_tab < lifetime */
        P[6].ID = 301; P[6].Type = 4; P[6].Mass = 15.0; P[6].Pos[0] = -0.1; P[6].StellarAge = 0.0;
        attach_star_record(6, 25.0, 0.014, SINGLE_STAR_EVENT_SN_DONE);
        insert_in_bin(6, bin);
        /* NS remnant: 1.4 Msun, SINGLE_STAR_EVENT_SN_DONE */
        P[7].ID = 302; P[7].Type = 4; P[7].Mass = 1.4; P[7].Pos[0] = 0.0; P[7].StellarAge = 0.0;
        attach_star_record(7, 12.0, 0.014, SINGLE_STAR_EVENT_SN_DONE);
        insert_in_bin(7, bin);
        /* WD remnant: 0.6 Msun, SINGLE_STAR_EVENT_AGB_DONE */
        P[8].ID = 303; P[8].Type = 4; P[8].Mass = 0.6; P[8].Pos[0] = +0.1; P[8].StellarAge = 0.0;
        attach_star_record(8, 2.0, 0.014, SINGLE_STAR_EVENT_AGB_DONE);
        insert_in_bin(8, bin);

        All.RumiReplayDump = 1;
        step_kdk_bridge(bin);

        const std::string dump_path = std::string(All.OutputDir) + "/rumi_replay_ic.txt";
        std::ifstream df(dump_path);
        std::string line;
        struct Row { double m, r; int kw; };
        std::vector<Row> rows;
        while (std::getline(df, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            double m, x, y, z, vx, vy, vz, r;
            int kw;
            if (ss >> m >> x >> y >> z >> vx >> vy >> vz >> kw >> r) rows.push_back({m, r, kw});
        }
        check("remnant dump_ic wrote 3 compact remnants", rows.size() == 3, (double)rows.size(), 3.0);
        if (rows.size() == 3) {
            /* Sort by mass descending: BH (15), NS (1.4), WD (0.6) */
            std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.m > b.m; });
            check("dead BH remnant (event_bits=SN_DONE) has r_rsun == 0", rows[0].r == 0.0, rows[0].r, 0.0);
            check("dead NS remnant (event_bits=SN_DONE) has r_rsun == 0", rows[1].r == 0.0, rows[1].r, 0.0);
            check("dead WD remnant (event_bits=AGB_DONE) has r_rsun == 0", rows[2].r == 0.0, rows[2].r, 0.0);
            check("dead BH remnant gets Hurley kw == 14 (BH)", rows[0].kw == 14, rows[0].kw, 14);
            check("dead NS remnant gets Hurley kw == 13 (NS)", rows[1].kw == 13, rows[1].kw, 13);
            check("dead WD remnant gets Hurley kw == 11 (WD)", rows[2].kw == 11, rows[2].kw, 11);
        }
    }

    rumi_finalize();
    std::printf("\nResult: %d/%d checks passed (%d failed)\n", g_checks - g_fails, g_checks, g_fails);
    return g_fails ? 1 : 0;
}
