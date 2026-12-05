/* KETJU: the KETJU C interface used by ketju_coupling.cc, mapped onto the C++/Kokkos MSTAR library mstar::mstar
 * (ketju-integrator, a separate install at KETJU_PATH, Steinwandel 2026; physics and options of the C library, Rantala+ 2020, Mannerkoski+ 2023). */
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <set>
#include <string>
#include <vector>

#include "../../declarations/allvars.h"
#include "ketju_mstar_kokkos.h"

#if defined(KETJU_REGULARIZATION)
#include <mstar/mstar.hpp>

#ifndef KETJU_KOKKOS_DEVICE_MIN_N
#define KETJU_KOKKOS_DEVICE_MIN_N 32 /* GPU builds: smaller regions run on the host execution space (launch latency) */
#endif
#ifndef KETJU_MSTAR_MPI_MIN_N
#define KETJU_MSTAR_MPI_MIN_N 128 /* regions from this size are integrated by all their compute tasks together */
#endif
#ifndef KETJU_TEAM_ROWS_MAX_N_HOST
#define KETJU_TEAM_ROWS_MAX_N_HOST 32 /* host CPU engine: staged beats team_rows from N >= 24..32 */
#endif
#ifndef KETJU_TEAM_ROWS_MAX_N_DEVICE
#define KETJU_TEAM_ROWS_MAX_N_DEVICE 96 /* GPU device engine: team_rows crossover */
#endif

namespace {

int kj_sdar_enabled()
{
    const char *env = std::getenv("KETJU_SDAR");
    if(env && *env != '\0') return std::atoi(env) != 0 ? 1 : 0;
    return All.KetjuEnableSDAR != 0 ? 1 : 0;
}

#ifdef KETJU_MSTAR_MPI
/* whether MSTAR shares a region on this engine: the device engine too when the install says so
   (MSTAR_MPI_DEVICE_SHARING); an older install shares host engines only (on the device every task would integrate the
   whole region) */
bool kj_mstar_shares_on(bool host_engine)
{
#ifdef MSTAR_MPI_DEVICE_SHARING
    (void)host_engine; return true;
#else
    return host_engine;
#endif
}
#endif

struct KjMstarSide {           /* kept in ketju_system::internal_state */
    MPI_Comm comm;
    mstar::System *sys;        /* rank 0 of comm (shared regions: every task that integrates), reused across calls */
};
std::set<KjMstarSide *> &kj_live = *new std::set<KjMstarSide *>;   /* systems to destroy before Kokkos::finalize; never destroyed */
bool kj_kokkos_owned = false;

/* an integration that cannot go on: report it and request the controlled stop; the caller skips the rest of its work
   on this region but still takes part in the state broadcast, so every rank reaches the all-task check */
void kj_fail(const char *msg, int code)
{
    fprintf(stderr, "KETJU MSTAR: %s\n", msg); fflush(stderr);
    endrun(code);
}

void kj_kokkos_finalize()
{
    for(KjMstarSide *s : kj_live) {delete s->sys; s->sys = nullptr;}
    if(kj_kokkos_owned && mstar::is_initialized()) mstar::finalize();
    kj_kokkos_owned = false;
}

/* on first use: start Kokkos unless the run already has (GIZMO's own Kokkos builds start it in main; GPU builds map
   devices by MPI rank, Kokkos warnings on world rank 0 only), then report the MSTAR install and check it, once per run */
void kj_kokkos_initialize()
{
    static bool checked = false;
    if(checked) return;
    checked = true;
    int wrank = 0; MPI_Comm_rank(MPI_COMM_WORLD, &wrank);
    if(!mstar::is_initialized()) {
        static char a0[] = "gizmo", a1[] = "--kokkos-map-device-id-by=mpi_rank", a2[] = "--kokkos-disable-warnings", a3[] = "--kokkos-num-threads=1";
        char *argv[5]; int argc = 0; argv[argc++] = a0;
        const bool on_device = (strcmp(mstar::execution_space_name(), mstar::host_execution_space_name()) != 0);
        if(on_device) argv[argc++] = a1;
#ifndef OPENMP
        {const char *omp_env = std::getenv("OMP_NUM_THREADS");
         if(!omp_env || *omp_env == '\0') argv[argc++] = a3;}
#endif
        if(wrank != 0) argv[argc++] = a2;
        argv[argc] = nullptr;
        mstar::initialize(argc, argv);
        kj_kokkos_owned = true;
        std::atexit(kj_kokkos_finalize);
    }
#ifndef KETJU_MSTAR_COMMIT
#define KETJU_MSTAR_COMMIT "unknown"
#endif
    if(wrank == 0) printf("KETJU: MSTAR commit %s on Kokkos %s (host %s), regions below %d bodies on the host engine\n",
                          KETJU_MSTAR_COMMIT, mstar::execution_space_name(), mstar::host_execution_space_name(), KETJU_KOKKOS_DEVICE_MIN_N);
#ifdef KETJU_MSTAR_MPI
    if(!mstar::mpi_enabled()) kj_fail("the MSTAR install at KETJU_PATH has no MPI sharing: rerun scripts/get_stella_deps.sh --update, or build with KETJU_MSTAR_SINGLE_TASK", 7813);
    const bool on_host = (strcmp(mstar::execution_space_name(), mstar::host_execution_space_name()) == 0);
    if(wrank == 0 && kj_mstar_shares_on(on_host)) printf("KETJU: regions of %d or more bodies are integrated by all their compute tasks (MSTAR MPI sharing)\n", KETJU_MSTAR_MPI_MIN_N);
    if(wrank == 0 && !kj_mstar_shares_on(on_host)) printf("KETJU: the MSTAR install shares host engines only (rerun scripts/get_stella_deps.sh --update): each region stays on one task\n");
#endif
}

KjMstarSide *kj_side(struct ketju_system *R) {return reinterpret_cast<KjMstarSide *>(R->internal_state);}

#ifdef TEST_KETJU_MSTAR_TIMING
/* FNV-1a over the bytes of the MSTAR state (time, masses, positions, velocities, spins) and the call interval: equal hashes
   of two calls' inputs mean bitwise equal inputs, so their output hashes must be equal too */
unsigned long long kj_state_hash(const mstar::System &S, double time_interval)
{
    unsigned long long h = 1469598103934665603ULL;
    auto add = [&h](const double *x, size_t n) {
        const unsigned char *b = reinterpret_cast<const unsigned char *>(x);
        for(size_t i = 0; i < n * sizeof(double); i++) {h ^= b[i]; h *= 1099511628211ULL;}
    };
    add(&S.time, 1); add(&time_interval, 1);
    add(S.mass.data(), S.num_particles); add(S.pos.data(), 3 * (size_t)S.num_particles); add(S.vel.data(), 3 * (size_t)S.num_particles);
    add(S.spin.data(), 3 * (size_t)S.num_pn_particles);
    return h;
}
#endif

/* the C state after a call, from rank 0 of comm to the others */
void kj_bcast_state(struct ketju_system *R, int n0, MPI_Comm comm)
{
    int hdr[3] = {R->num_particles, R->num_pn_particles, R->num_mergers}, rank;
    MPI_Comm_rank(comm, &rank);
    MPI_Bcast(hdr, 3, MPI_INT, 0, comm);
    if(rank != 0) {
        R->num_particles = hdr[0]; R->num_pn_particles = hdr[1];
        if(hdr[2] > R->num_mergers) R->merger_infos = (struct ketju_bh_merger_info *)realloc(R->merger_infos, sizeof(struct ketju_bh_merger_info) * hdr[2]);
        R->num_mergers = hdr[2];
    }
    struct ketju_system_physical_state *ps = R->physical_state;
    MPI_Bcast(&ps->time, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->mass, n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->pos, 3 * n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->vel, 3 * n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->spin, 3 * n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(R->perf, sizeof(struct ketju_performance_counters), MPI_BYTE, 0, comm);
    if(R->num_mergers > 0) MPI_Bcast(R->merger_infos, (int)(sizeof(struct ketju_bh_merger_info) * R->num_mergers), MPI_BYTE, 0, comm);
    if(R->particle_extra_data) MPI_Bcast(R->particle_extra_data, (int)(R->particle_extra_data_elem_size * n0), MPI_BYTE, 0, comm);
    if(R->collision_radius) MPI_Bcast(R->collision_radius, n0, MPI_DOUBLE, 0, comm);
}

#ifdef KETJU_MSTAR_MPI
/* the input of a call from rank 0 of comm to the others: every task integrates the same system */
void kj_bcast_input(struct ketju_system *R, int n0, MPI_Comm comm, std::vector<double> &crad, int &sdar_on, double sdar_cfg[2], int &team_max_n)
{
    int rank, has_crad = R->collision_radius ? 1 : 0;
    MPI_Comm_rank(comm, &rank);
    int hdr[3] = {has_crad, sdar_on, team_max_n};
    MPI_Bcast(hdr, 3, MPI_INT, 0, comm);
    has_crad = hdr[0]; sdar_on = hdr[1]; team_max_n = hdr[2];
    MPI_Bcast(sdar_cfg, 2, MPI_DOUBLE, 0, comm);
    struct ketju_system_physical_state *ps = R->physical_state;
    MPI_Bcast(&ps->time, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->mass, n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->pos, 3 * n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->vel, 3 * n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(ps->spin, 3 * n0, MPI_DOUBLE, 0, comm);
    MPI_Bcast(R->options, sizeof(struct ketju_integration_options), MPI_BYTE, 0, comm);
    MPI_Bcast(R->constants, sizeof(struct ketju_natural_constants), MPI_BYTE, 0, comm);
    crad.clear();
    if(has_crad) {
        crad.resize(n0);
        if(rank == 0) crad.assign(R->collision_radius, R->collision_radius + n0);
        MPI_Bcast(crad.data(), n0, MPI_DOUBLE, 0, comm);
    }
}
#endif

} // namespace

void kj_mstar_create_system(struct ketju_system *R, int num_pn_particles, int num_other_particles, MPI_Comm comm)
{
    kj_kokkos_initialize();
    const int n = num_pn_particles + num_other_particles, na = n > 0 ? n : 1;
    memset(R, 0, sizeof(*R));
    R->num_particles = n; R->num_pn_particles = num_pn_particles;
    R->physical_state = (struct ketju_system_physical_state *)calloc(1, sizeof(struct ketju_system_physical_state));
    R->physical_state->mass = (double *)calloc(na, sizeof(double));
    R->physical_state->pos = (double (*)[3])calloc(na, sizeof(double[3]));
    R->physical_state->vel = (double (*)[3])calloc(na, sizeof(double[3]));
    R->physical_state->spin = (double (*)[3])calloc(na, sizeof(double[3]));
    R->perf = (struct ketju_performance_counters *)calloc(1, sizeof(struct ketju_performance_counters));
    R->options = (struct ketju_integration_options *)malloc(sizeof(struct ketju_integration_options));
    *R->options = ketju_default_integration_options;
    R->constants = (struct ketju_natural_constants *)malloc(sizeof(struct ketju_natural_constants));
    *R->constants = ketju_default_natural_constants;
    KjMstarSide *s = new KjMstarSide{comm, nullptr};
    kj_live.insert(s);
    R->internal_state = reinterpret_cast<struct ketju_system_internal_state *>(s);
}

void kj_mstar_free_system(struct ketju_system *R)
{
    KjMstarSide *s = kj_side(R);
    if(s) {kj_live.erase(s); delete s->sys; delete s;}
    if(R->physical_state) {
        free(R->physical_state->mass); free(R->physical_state->pos); free(R->physical_state->vel); free(R->physical_state->spin);
        free(R->physical_state);
    }
    free(R->perf); free(R->options); free(R->constants); free(R->merger_infos);
    memset(R, 0, sizeof(*R));
}

/* the MSTAR systems hold Kokkos views: destroy them while Kokkos is still up.  Called from gizmo_kokkos_finalize; the
   regions themselves (host data, communicators) go later, and freeing them then finds no system left to delete */
void kj_mstar_release_device_state(void)
{
    for(KjMstarSide *s : kj_live) {delete s->sys; s->sys = nullptr;}
}

void kj_mstar_run_integrator(struct ketju_system *R, double time_interval)
{
    KjMstarSide *side = kj_side(R);
    int rank = 0, size = 1;
    if(side->comm != MPI_COMM_NULL) {MPI_Comm_rank(side->comm, &rank); MPI_Comm_size(side->comm, &size);}
    const int n0 = R->num_particles, npn0 = R->num_pn_particles;
    bool shared = false; /* all tasks of comm integrate together (MSTAR MPI sharing); else rank 0 alone */
    int sdar_on = kj_sdar_enabled();
    double sdar_cfg[2] = {All.KetjuSDARKref > 0 ? All.KetjuSDARKref : 1e-3, All.KetjuSDARC > 0 ? All.KetjuSDARC : 0.2};
    int team_max_n = All.KetjuTeamRowsMaxN;
    std::vector<double> crad_in;
    if(rank == 0 && R->collision_radius) crad_in.assign(R->collision_radius, R->collision_radius + n0);
#ifdef KETJU_MSTAR_MPI
    if(size > 1 && n0 >= KETJU_MSTAR_MPI_MIN_N && mstar::mpi_enabled()
       && kj_mstar_shares_on(n0 < KETJU_KOKKOS_DEVICE_MIN_N || strcmp(mstar::execution_space_name(), mstar::host_execution_space_name()) == 0))
        {shared = true; kj_bcast_input(R, n0, side->comm, crad_in, sdar_on, sdar_cfg, team_max_n);}
#endif
#ifdef TEST_KETJU_MSTAR_TIMING
    const double tw0 = MPI_Wtime();
#endif
    double t_start = 0;
    bool integrated = false; /* this task has a finished integration in side->sys */
    if(rank == 0 || shared) do {
        if(R->options->mst_algorithm != KETJU_MST_PRIM) {kj_fail("only mst_algorithm = KETJU_MST_PRIM is ported", 7811); break;}
        if(!side->sys) side->sys = new mstar::System(npn0, n0 - npn0); else side->sys->reset(npn0, n0 - npn0);
        mstar::System &S = *side->sys;
        S.constants.G = R->constants->G; S.constants.c = R->constants->c;
        const struct ketju_integration_options *o = R->options; mstar::Options &q = S.options;
        q.gbs_kmax = o->gbs_kmax;
        q.gbs_relative_tolerance = o->gbs_relative_tolerance;
        q.gbs_absolute_tolerance = o->gbs_absolute_tolerance;
        q.output_time_relative_tolerance = o->output_time_relative_tolerance;
        q.output_time_absolute_tolerance = o->output_time_absolute_tolerance;
        q.PN_flags = o->PN_flags; /* same bit values as enum ketju_PN_flags */
        q.steps_between_mst_reconstruction = o->steps_between_mst_reconstruction;
        q.max_tree_distance = o->max_tree_distance;
        q.max_step_count = o->max_step_count;
        q.star_star_softening = o->star_star_softening;
        q.softening_kink_landing = o->softening_kink_landing;
        q.softening_kink_eta = o->softening_kink_eta;
        q.softening_kink_error_ratio = o->softening_kink_error_ratio;
        q.no_star_star_gravity = o->no_star_star_gravity;
        q.enable_bh_mergers = o->enable_bh_mergers;
        q.bh_merger_distance_in_Rs = o->bh_merger_distance_in_Rs;
        q.enable_bh_merger_kicks = o->enable_bh_merger_kicks;
        q.enable_external_tide = o->enable_external_tide;
        for(int k = 0; k < 6; k++) q.external_tidal_tensor[k] = o->external_tidal_tensor[k];
        q.host_engine = (n0 < KETJU_KOKKOS_DEVICE_MIN_N);
        q.tree_sweep = true; /* vertex coordinates by a parents-first sweep: 0-ulp bitwise identical to path sums, O(N) on one thread */
        q.team_rows_max_n = (team_max_n > 0) ? team_max_n : KETJU_TEAM_ROWS_MAX_N_HOST;
        q.team_rows_max_n_device = (team_max_n > 0) ? team_max_n : KETJU_TEAM_ROWS_MAX_N_DEVICE;
        q.enable_sdar = (sdar_on != 0);
        q.sdar_kref = sdar_cfg[0];
        q.sdar_c = sdar_cfg[1];
        struct ketju_system_physical_state *ps = R->physical_state;
        t_start = ps->time;
        S.time = t_start;
        for(int i = 0; i < n0; i++) {
            S.mass[i] = ps->mass[i];
            for(int k = 0; k < 3; k++) {S.pos[3*i+k] = ps->pos[i][k]; S.vel[3*i+k] = ps->vel[i][k];}
        }
        for(int i = 0; i < npn0; i++) for(int k = 0; k < 3; k++) S.spin[3*i+k] = ps->spin[i][k];
        if(!crad_in.empty()) S.collision_radius = crad_in;
#ifdef KETJU_MSTAR_MPI
        if(shared) {S.set_mpi_fcomm((int)MPI_Comm_c2f(side->comm)); q.mpi_min_n = KETJU_MSTAR_MPI_MIN_N;} else {S.clear_mpi_comm();}
#endif
#ifdef TEST_KETJU_MSTAR_TIMING
        const unsigned long long hash_in = kj_state_hash(S, time_interval);
#endif
        bool ok = false; std::string why = "Exceeded options->max_step_count steps!";
        try {ok = S.run(time_interval);} catch(const std::exception &e) {why = e.what();}
        if(!ok) {kj_fail(why.c_str(), 7812); break;}
        integrated = true;
#ifdef TEST_KETJU_MSTAR_TIMING
        if(rank == 0 && n0 >= (TEST_KETJU_MSTAR_TIMING + 0)) { /* one line per call of a region with at least that many bodies */
            double tf = -1, tc = -1; int nt = 1;
#ifdef KETJU_MSTAR_MPI
            tf = S.perf.t_force; tc = S.perf.t_comm; nt = S.perf.mpi_tasks;
#endif
            /* stderr: tests parse stdout, and lines of several tasks interleave there */
            const bool dev = !q.host_engine && strcmp(mstar::execution_space_name(), mstar::host_execution_space_name()) != 0;
            fprintf(stderr, "KETJU MSTAR TIMING: n %d comm %d sharing %d steps %ld + %ld failed wall %.3f s force %.3f s messages %.3f s dE/E %.3e engine %s in %016llx out %016llx\n",
                    n0, size, nt, S.perf.successful_steps, S.perf.failed_steps, MPI_Wtime() - tw0, tf, tc, S.perf.relative_energy_error, dev ? "device" : "host",
                    hash_in, kj_state_hash(S, time_interval));
        }
#endif
    } while(0);
    if(rank == 0 && integrated) {
        mstar::System &S = *side->sys;
        struct ketju_system_physical_state *ps = R->physical_state;
        /* state back; the tail slots of merged-away particles keep stale values as in the C library */
        const int n = S.num_particles, npn = S.num_pn_particles;
        R->num_particles = n; R->num_pn_particles = npn; ps->time = S.time;
        for(int i = 0; i < n; i++) {
            ps->mass[i] = S.mass[i];
            for(int k = 0; k < 3; k++) {ps->pos[i][k] = S.pos[3*i+k]; ps->vel[i][k] = S.vel[3*i+k];}
        }
        for(int i = 0; i < npn; i++) for(int k = 0; k < 3; k++) ps->spin[i][k] = S.spin[3*i+k];
        if(R->collision_radius) for(int i = 0; i < n; i++) R->collision_radius[i] = S.collision_radius[i];
        /* extra data permuted as S.extra_index (merged-away at the end); merger slots are positions in that array */
        std::vector<int> pos_of(n0);
        for(int s = 0; s < n0; s++) pos_of[S.extra_index[s]] = s;
        if(R->particle_extra_data && n < n0) {
            const size_t es = R->particle_extra_data_elem_size; char *ed = (char *)R->particle_extra_data;
            std::vector<char> tmp(ed, ed + es * n0);
            for(int s = 0; s < n0; s++) memcpy(ed + es * s, tmp.data() + es * S.extra_index[s], es);
        }
        for(int m = 0; m < R->num_mergers; m++) {
            int &e1 = R->merger_infos[m].extra_index1;
            if(e1 >= 0 && e1 < n0) e1 = pos_of[e1];
        }
        const int n_new = (int)S.mergers.size();
        if(n_new > 0) {
            R->merger_infos = (struct ketju_bh_merger_info *)realloc(R->merger_infos, sizeof(struct ketju_bh_merger_info) * (R->num_mergers + n_new));
            for(int m = 0; m < n_new; m++) {
                const mstar::MergerInfo &mi = S.mergers[m]; struct ketju_bh_merger_info &c = R->merger_infos[R->num_mergers + m];
                memset(&c, 0, sizeof(c));
                c.t_merger = mi.t_merger - t_start; /* C: time since the start of the call */
                c.m1 = mi.m1; c.m2 = mi.m2; c.m_remnant = mi.m_remnant;
                c.chi1 = mi.chi1; c.chi2 = mi.chi2; c.chi_remnant = mi.chi_remnant; c.v_kick = mi.v_kick;
                c.extra_index1 = pos_of[mi.extra_index1]; c.extra_index2 = pos_of[mi.extra_index2];
                c.is_collision = mi.is_collision; c.dE_collision = mi.dE_collision;
            }
            R->num_mergers += n_new;
        }
        /* counters accumulate over calls as in the C library */
        R->perf->successful_steps += (int)S.perf.successful_steps;
        R->perf->failed_steps += (int)S.perf.failed_steps;
        R->perf->kink_landings += (int)S.perf.kink_landings;
        R->perf->total_work += S.perf.total_work;
        R->perf->relative_energy_error = S.perf.relative_energy_error;
        R->perf->time_mst += S.perf.t_mst;
        R->perf->time_total += S.perf.t_total;
    }
    if(size > 1) kj_bcast_state(R, n0, side->comm);
}

#endif
