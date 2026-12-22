/* Copyright (c) 2026 Ulrich Steinwandel
   Author: Ulrich Steinwandel (uli@mpa-garching.mpg.de) */
/* KETJU: what lies between the particles and the MSTAR interface */
#include <mpi.h>
#include <stdio.h>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"
#include "../gravity_box_distance.h"
#include "../forcetree.h"
#include "../../mesh/kernel.h"
#include "../gravtree_force_kernel.h" /* the walk's pair kernel, which the negative half-kicks take out */
#include "../../mesh/gpu_neighbor_list.h" /* gizmo_motion_bound_raise */
#include "ketju_mstar_kokkos.h"

#ifdef KETJU_REGULARIZATION

/* MSTAR works in pc, Msun and km/s, where the numbers of a stellar system are of order one; spin: mass x length x velocity */
#define KETJU_TIME_UNIT (UNIT_LENGTH_IN_PC / UNIT_VEL_IN_KMS) /* code time unit in pc / (km/s) */

/* the state of R from physical code units to those of MSTAR (to_mstar = 1) or back (0) */
void ketju_state_change_units(struct ketju_system *R, int to_mstar)
{
    double fL = UNIT_LENGTH_IN_PC, fM = UNIT_MASS_IN_SOLAR, fV = UNIT_VEL_IN_KMS, fT = KETJU_TIME_UNIT;
    if(!to_mstar) {fL = 1 / fL; fM = 1 / fM; fV = 1 / fV; fT = 1 / fT;}
    struct ketju_system_physical_state *ps = R->physical_state;
    ps->time *= fT;
    for(int i = 0; i < R->num_particles; i++)
    {
        ps->mass[i] *= fM;
        for(int k = 0; k < 3; k++) {ps->pos[i][k] *= fL; ps->vel[i][k] *= fV; if(i < R->num_pn_particles) {ps->spin[i][k] *= fM * fL * fV;}}
    }
}

void ketju_set_constants(struct ketju_system *R)
{
    R->constants->G = All.G * UNIT_LENGTH_IN_PC * UNIT_VEL_IN_KMS * UNIT_VEL_IN_KMS / UNIT_MASS_IN_SOLAR;
    R->constants->c = C_LIGHT_CGS / 1.e5;
}

/* ---- the regions: which stars are integrated together ----
   A centre is a star (Type 4) of at least KetjuMinStarMass whose step starts now. Centres are joined in pairs by their orbits, after the
   subsystems of BIFROST (Rantala et al. 2023, MNRAS 522, 5180), and a region is a connected group of two or more of them. */

#define KETJU_CAPTURE_REACH 16.0 /* in region radii: pairs farther apart are never joined */

struct ketju_center
{
    MyIDType ID, Child, Generation;
    int Task, Index;             /* where the particle is */
    integertime Step;            /* its step, which starts now */
    double Mass, Pos[3], Vel[3]; /* as in P; Vel at the current time (below) */
};

static std::vector<std::vector<struct ketju_center>> KetjuRegions; /* of the steps that start now; the same on all tasks */

/* by identity, not by task: the regions do not depend on where the stars are. Positions decide between equal identities */
static bool ketju_center_before(const struct ketju_center &a, const struct ketju_center &b)
{
    return std::tie(a.ID, a.Child, a.Generation, a.Pos[0], a.Pos[1], a.Pos[2]) < std::tie(b.ID, b.Child, b.Generation, b.Pos[0], b.Pos[1], b.Pos[2]);
}

static std::vector<struct ketju_center> ketju_local_centers(void)
{
    std::vector<struct ketju_center> mine;
    if(All.KetjuMinStarMass <= 0) {return mine;}
    double pm_kick = 0; /* inside a longer PM step P.Vel carries the long-range kick to the PM midpoint: back to the current time, as for VelPred */
#ifdef PMGRID
    if(All.Ti_Current > All.PM_Ti_begstep && All.Ti_Current < All.PM_Ti_endstep)
    {
        const integertime pm_mid = All.PM_Ti_begstep + (All.PM_Ti_endstep - All.PM_Ti_begstep) / 2;
        pm_kick = get_gravkick_factor(pm_mid, All.Ti_Current, -1, 0);
    }
#endif
    for(int i : ActiveParticleList)
    {
        if(P[i].Type != 4 || P[i].Mass < All.KetjuMinStarMass) {continue;}
        struct ketju_center c = {P[i].ID, P[i].ID_child_number, (MyIDType)P[i].ID_generation, ThisTask, i, P[i].dt_step, P[i].Mass, {}, {}};
        for(int k = 0; k < 3; k++) {c.Pos[k] = P[i].Pos[k]; c.Vel[k] = P[i].Vel[k];}
#ifdef PMGRID
        for(int k = 0; k < 3; k++) {c.Vel[k] += P[i].GravPM[k] * pm_kick;}
#endif
        mine.push_back(c);
    }
    (void)pm_kick;
    return mine;
}

/* the centres of all tasks, in the order of their identities */
static std::vector<struct ketju_center> ketju_gather_centers(const std::vector<struct ketju_center> &mine)
{
    int n = (int)mine.size(), ntot = 0; std::vector<int> count(NTask), offset(NTask);
    MPI_Allgather(&n, 1, MPI_INT, count.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int t = 0; t < NTask; t++) {offset[t] = ntot; ntot += count[t];}
    std::vector<struct ketju_center> all(ntot);
    MPI_Datatype type; MPI_Type_contiguous((int)sizeof(struct ketju_center), MPI_BYTE, &type); MPI_Type_commit(&type); /* counts in bytes would overflow first */
    MPI_Allgatherv(mine.data(), n, type, all.data(), count.data(), offset.data(), type, MPI_COMM_WORLD);
    MPI_Type_free(&type);
    std::sort(all.begin(), all.end(), ketju_center_before);
    return all;
}

/* cells of at least the given comoving size; in a periodic box they tile the box */
struct ketju_grid
{
    double width[3]; long long n[3]; /* n: cells across the box, 0 without periodic boundaries */
    explicit ketju_grid(double size)
    {
        for(int k = 0; k < 3; k++) {width[k] = size; n[k] = 0;}
#ifdef BOX_PERIODIC
        const double box[3] = {boxSize_X, boxSize_Y, boxSize_Z};
        for(int k = 0; k < 3; k++) {n[k] = (long long)DMAX(floor(box[k] / size), 1); width[k] = box[k] / n[k];}
#endif
    }
    /* key of the cell that holds x, moved by some cells. Distant cells may share a key: their pairs are tested and refused */
    unsigned long long key(const double x[3], int dx, int dy, int dz) const
    {
        const int move[3] = {dx, dy, dz}; unsigned long long key = 0;
        for(int k = 0; k < 3; k++)
        {
            long long c = (long long)floor(x[k] / width[k]) + move[k];
            if(n[k] > 0) {c %= n[k]; if(c < 0) {c += n[k];}}
            key = (key << 21) | (c & 0x1fffff);
        }
        return key;
    }
};

/* Whether two centres belong together, from their physical separation and velocity and the orbit of the two alone: closer than the region
   radius, or bound with a smaller semi-major axis, or on an orbit (bound or not) with its pericentre inside it, before or after the passage
   (no sign of r.v, as in BIFROST). The last holds within the reach, and for r / v below the value it has at the reach on a parabolic orbit:
   a pair with slow or distant partners is left to the tree. */
static bool ketju_pair_is_joined(const struct ketju_center &a, const struct ketju_center &b)
{
    const double radius = All.KetjuRegionRadius, reach = KETJU_CAPTURE_REACH * radius;
    double dr[3], dv[3], r2 = 0, v2 = 0, rv = 0;
    for(int k = 0; k < 3; k++) {dr[k] = a.Pos[k] - b.Pos[k];}
    gravity_box_nearest_image(dr[0], dr[1], dr[2], -1);
    for(int k = 0; k < 3; k++)
    {
        dr[k] *= All.cf_atime; dv[k] = (a.Vel[k] - b.Vel[k]) / All.cf_atime;
        if(All.ComovingIntegrationOn) {dv[k] += All.cf_hubble_a * dr[k];}
        r2 += dr[k] * dr[k]; v2 += dv[k] * dv[k]; rv += dr[k] * dv[k];
    }
    if(r2 < radius * radius) {return true;}
    if(r2 >= reach * reach) {return false;}
    const double GM = All.G * (a.Mass + b.Mass), energy = 0.5 * v2 - GM / sqrt(r2);
    if(GM < -2 * energy * radius) {return true;} /* bound, semi-major axis below the radius */
    const double L2 = DMAX(r2 * v2 - rv * rv, 0), ecc = sqrt(DMAX(1 + 2 * energy * L2 / (GM * GM), 0));
    if(L2 >= GM * (1 + ecc) * radius) {return false;} /* pericentre outside */
    return 2 * GM * r2 < reach * reach * reach * v2;
}

/* for each centre the first one of its group */
static std::vector<int> ketju_join_centers(const std::vector<struct ketju_center> &centers)
{
    std::vector<int> first(centers.size());
    auto root = [&](int i) {while(first[i] != i) {i = first[i] = first[first[i]];} return i;};
    const struct ketju_grid grid(KETJU_CAPTURE_REACH * All.KetjuRegionRadius / All.cf_atime);
    std::unordered_map<unsigned long long, std::vector<int>> cells;
    for(int i = 0; i < (int)centers.size(); i++) /* against the earlier ones in the cell and its neighbours */
    {
        first[i] = i;
        for(int dx = -1; dx <= 1; dx++) {for(int dy = -1; dy <= 1; dy++) {for(int dz = -1; dz <= 1; dz++)
        {
            auto cell = cells.find(grid.key(centers[i].Pos, dx, dy, dz));
            if(cell == cells.end()) {continue;}
            for(int j : cell->second)
            {
                const int p = root(i), q = root(j);
                if(p != q && ketju_pair_is_joined(centers[i], centers[j])) {first[std::max(p, q)] = std::min(p, q);}
            }
        }}}
        cells[grid.key(centers[i].Pos, 0, 0, 0)].push_back(i);
    }
    for(int i = 0; i < (int)first.size(); i++) {first[i] = root(i);}
    return first;
}

#ifdef TEST_KETJU_REGION_LOG
/* test: the centres a search was given and the regions it found */
static void ketju_print_regions(const std::vector<struct ketju_center> &centers)
{
    if(ThisTask != 0) {return;}
    printf("KETJU_SEARCH %lld %.17g %d %d\n", (long long)All.Ti_Current, All.Time, (int)centers.size(), (int)KetjuRegions.size());
    for(const auto &c : centers)
    {
        printf("KETJU_CENTER %llu %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", (unsigned long long)c.ID, c.Task, c.Mass,
               c.Pos[0], c.Pos[1], c.Pos[2], c.Vel[0], c.Vel[1], c.Vel[2]);
    }
    for(size_t r = 0; r < KetjuRegions.size(); r++) {for(const auto &c : KetjuRegions[r]) {printf("KETJU_MEMBER %d %llu\n", (int)r, (unsigned long long)c.ID);}}
    fflush(stdout);
}
#endif

/* Finds the regions of the steps that start now; called on all tasks after find_timesteps has set the steps. It does the controlled-stop
   collective of find_timesteps, which also tells whether any task has a centre: without one the search costs no communication, else two
   collectives. */
void ketju_find_regions(void)
{
    KetjuRegions.clear();
    std::vector<struct ketju_center> centers = ketju_local_centers();
    const int any = gizmo_collect_controlled_stop_and_max(centers.empty() ? 0 : 1);
    if(!any || gizmo_controlled_stop_code() != 0) {return;}
    centers = ketju_gather_centers(centers);
    const std::vector<int> first = ketju_join_centers(centers);
    std::vector<int> size(centers.size(), 0), region(centers.size());
    for(int f : first) {size[f]++;}
    for(size_t i = 0; i < centers.size(); i++)
    {
        const int f = first[i];
        if(size[f] < 2) {continue;} /* alone: stays with the tree */
        if(f == (int)i) {region[f] = (int)KetjuRegions.size(); KetjuRegions.emplace_back();}
        KetjuRegions[region[f]].push_back(centers[i]);
    }
#ifdef TEST_KETJU_REGION_LOG
    ketju_print_regions(centers);
#endif
}

/* ---- the regions are integrated ----
   After the first half-kick of the step, each region whose members share one step is integrated with MSTAR over that step, in its
   centre-of-mass frame, on the task that holds its first member (MPI_COMM_SELF). The tree's own pair force between members is taken
   out by two negative half-kicks, with the walk's pair kernel: at the start, from the velocities the kick just set, and at the end
   positions, from the end velocities, before the host's closing kick adds it back. The members then drift on the chord to their end
   positions (the velocity trick of Mannerkoski et al. 2023), and their end velocity replaces the chord velocity at the closing kick.
   Members on other tasks travel to and from the integrating task by point-to-point messages whose sizes every task knows from the
   search: no collective and no communicator. */

struct ketju_body /* a member as its task sends it: the state after the first half-kick */
{
    MyIDType ID, Child; int Index, Type;
    double Mass, Pos[3], Vel[3], Soft[2], Zeta[2]; /* softening and AGS zeta as the walk uses them: [0] as target, [1] as source */
};
struct ketju_result {MyIDType ID, Child; int Index, Done; double Pos[3], Vel[3];}; /* comoving end position, end velocity (code units) */

/* a region is integrated if its members all have the same step: the same on every task (the search gathered the steps) */
static int ketju_region_is_integrated(const std::vector<struct ketju_center> &region)
{
    for(const auto &c : region) {if(c.Step != region[0].Step || c.Step <= 0) {return 0;}}
    return 1;
}

static struct ketju_body ketju_body_of(int i)
{
    struct ketju_body b = {P[i].ID, P[i].ID_child_number, i, P[i].Type, P[i].Mass, {}, {}, {}, {}};
    for(int k = 0; k < 3; k++) {b.Pos[k] = P[i].Pos[k]; b.Vel[k] = P[i].Vel[k];}
    b.Soft[0] = b.Soft[1] = ForceSoftening_KernelRadius(i);
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    grav_target_select_soft_and_zeta(P[i].Type, P[i].AGS_zeta, b.Soft[0], b.Zeta[0]);
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    b.Zeta[1] = P[i].AGS_zeta;
#endif
#endif
    return b;
}

/* the members' velocity changes (physical, into dv) that remove the tree's pair force over a kick of factor kick (as do_the_kick takes
   it), at comoving positions x and masses m; a: scale factor of the gravity call. Returns the largest physical separation */
static double ketju_pair_kicks(const std::vector<struct ketju_body> &b, const std::vector<double> &x, const std::vector<double> &m, double kick, double a, std::vector<double> &dv)
{
    const int n = (int)b.size(); double r_max = 0;
    dv.assign(3 * n, 0.);
    for(int i = 0; i < n; i++)
    {
        for(int j = 0; j < n; j++)
        {
            if(j == i) {continue;}
            double dr[3]; for(int k = 0; k < 3; k++) {dr[k] = x[3*j+k] - x[3*i+k];} /* source minus target, as in the walk */
#if defined(BOX_PERIODIC) && !defined(GRAVITY_NOT_PERIODIC)
            NEAREST_XYZ(dr[0], dr[1], dr[2], 1);
#endif
            const double r2 = dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2], r = sqrt(r2);
            if(!(r > 0)) {continue;}
            r_max = DMAX(r_max, r * a);
            const double f = grav_force_pair(r, r2, m[j], b[i].Soft[0], b[j].Soft[1], b[i].Type, b[j].Type, m[i], b[i].Zeta[0], b[j].Zeta[1],
                                             ags_gravity_kernel_shared_BITFLAG(b[i].Type)).fac_accel;
            for(int k = 0; k < 3; k++) {dv[3*i+k] -= All.G * f * dr[k] * kick / a;} /* Vel changes by G f dr kick; the peculiar velocity by that / a */
        }
    }
    return r_max;
}

#ifdef TEST_KETJU_REGION_LOG
static void ketju_print_integrated(const char *what, const std::vector<struct ketju_body> &b, const struct ketju_system *R, const double com[6])
{
    for(int i = 0; i < R->num_particles; i++)
    {
        const double *x = R->physical_state->pos[i], *v = R->physical_state->vel[i];
        printf("KETJU_INTEGRATED %s %lld %.17g %llu %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", what, (long long)All.Ti_Current,
               All.Time, (unsigned long long)b[i].ID, R->physical_state->mass[i], x[0], x[1], x[2], v[0], v[1], v[2], com[0], com[1], com[2], com[3], com[4], com[5]);
    }
}
#endif

/* integrates one region on this task over its step; out gets the members' end states in the order of b */
static void ketju_integrate_region(const std::vector<struct ketju_body> &b, integertime step, std::vector<struct ketju_result> &out)
{
    const int n = (int)b.size();
    out.assign(n, {});
    for(int i = 0; i < n; i++) {out[i].ID = b[i].ID; out[i].Child = b[i].Child; out[i].Index = b[i].Index; out[i].Done = 0;}
    const integertime t0 = All.Ti_Current, t1 = t0 + step, tmid = t0 + step / 2;
    double a0 = All.cf_atime, a1 = a0, hub0 = 0, hub1 = 0, kick0, kick1, dt;
    if(All.ComovingIntegrationOn)
    {
        a1 = a0 * exp(step * All.Timebase_interval); hub0 = hubble_function(a0); hub1 = hubble_function(a1);
        dt = get_gravkick_factor(t0, t1, -1, 0) * a0 * exp(0.5 * step * All.Timebase_interval); /* physical time of the step */
    } else {dt = step * All.Timebase_interval;}
    kick0 = get_gravkick_factor(t0, tmid, -1, 0); kick1 = get_gravkick_factor(tmid, t1, -1, 0);
    /* centre of mass, nearest images of the first member */
    double M = 0, com[6] = {0, 0, 0, 0, 0, 0};
    std::vector<double> x(3 * n), m(n);
    for(int i = 0; i < n; i++)
    {
        double d[3]; for(int k = 0; k < 3; k++) {d[k] = b[i].Pos[k] - b[0].Pos[k];}
        gravity_box_nearest_image(d[0], d[1], d[2], -1);
        for(int k = 0; k < 3; k++) {x[3*i+k] = b[0].Pos[k] + d[k]; com[k] += b[i].Mass * d[k]; com[3+k] += b[i].Mass * b[i].Vel[k];}
        m[i] = b[i].Mass; M += b[i].Mass;
    }
    for(int k = 0; k < 3; k++) {com[k] = b[0].Pos[k] + com[k] / M; com[3+k] /= M;}
    std::vector<double> dv;
    const double r_max = ketju_pair_kicks(b, x, m, kick0, a0, dv);
#ifdef PMGRID
    { /* the mesh carries the long-range part of the members' mutual force, which MSTAR also has: it must be small, 1 - S(r) <= 1.1e-2 for r <= r_s / 2 */
        double rs = All.Asmth[0];
#ifdef PM_PLACEHIGHRESREGION
        if(All.Asmth[1] > 0) {rs = DMIN(rs, All.Asmth[1]);}
#endif
        if(r_max > 0.5 * rs * a0) {printf("KETJU: a region of %d stars spans %g, more than half the PM split scale %g (physical): left to the tree in this step\n", n, r_max, 0.5 * rs * a0); return;}
    }
#endif
    (void)r_max;
    struct ketju_system R;
    kj_mstar_create_system(&R, 0, n, MPI_COMM_SELF);
    ketju_set_constants(&R);
    if(All.KetjuUseStarStarSoftening) {R.options->star_star_softening = All.ForceSoftening[4] * a0 * UNIT_LENGTH_IN_PC;}
    struct ketju_system_physical_state *ps = R.physical_state;
    ps->time = 0;
    for(int i = 0; i < n; i++)
    {
        ps->mass[i] = m[i];
        for(int k = 0; k < 3; k++)
        {
            ps->pos[i][k] = (x[3*i+k] - com[k]) * a0;
            ps->vel[i][k] = (b[i].Vel[k] - com[3+k]) / a0 + dv[3*i+k] + hub0 * ps->pos[i][k]; /* peculiar plus Hubble flow */
        }
    }
#ifdef TEST_KETJU_REGION_LOG
    ketju_print_integrated("start", b, &R, com);
#endif
    ketju_state_change_units(&R, 1);
    const int failed = kj_mstar_run_integrator(&R, dt * KETJU_TIME_UNIT);
    ketju_state_change_units(&R, 0);
    if(!failed)
    {
        const double drift = get_drift_factor(t0, t1, -1, 0); /* the centre of mass moves with its velocity: no kick inside the step */
        for(int i = 0; i < n; i++) {m[i] = ps->mass[i]; for(int k = 0; k < 3; k++) {x[3*i+k] = com[k] + com[3+k] * drift + ps->pos[i][k] / a1;}}
#ifdef TEST_KETJU_REGION_LOG
        double com1[6]; for(int k = 0; k < 3; k++) {com1[k] = com[k] + com[3+k] * drift; com1[3+k] = com[3+k];}
        ketju_print_integrated("end", b, &R, com1);
#endif
        ketju_pair_kicks(b, x, m, kick1, a1, dv);
        for(int i = 0; i < n; i++)
        {
            out[i].Done = 1;
            for(int k = 0; k < 3; k++)
            {
                out[i].Pos[k] = x[3*i+k];
                out[i].Vel[k] = com[3+k] + (ps->vel[i][k] - hub1 * ps->pos[i][k] + dv[3*i+k]) * a1;
            }
        }
    }
    kj_mstar_free_system(&R);
}

/* the member's end state on its own task: it drifts on the chord to its end position, and keeps its end velocity for the closing kick */
static void ketju_write_back(const struct ketju_result &r, integertime step, std::vector<int> &moved)
{
    const int i = r.Index;
    if(i < 0 || i >= NumPart || P[i].ID != r.ID || P[i].ID_child_number != r.Child) {printf("KETJU: task %d holds another particle than the member %llu it integrated\n", ThisTask, (unsigned long long)r.ID); endrun(7814); return;}
    if(!r.Done) {return;}
    const double drift = get_drift_factor(P[i].Ti_current, All.Ti_Current + step, i, 0);
    double d[3]; for(int k = 0; k < 3; k++) {d[k] = r.Pos[k] - P[i].Pos[k];}
    gravity_box_nearest_image(d[0], d[1], d[2], -1);
    for(int k = 0; k < 3; k++)
    {
        const double chord = d[k] / drift;
        P[i].dp[k] += P[i].Mass * (chord - P[i].Vel[k]); /* the nodes' bulk velocity follows, as for a kick */
        P[i].Vel[k] = chord; P[i].KetjuFinalVel[k] = r.Vel[k];
    }
    P[i].KetjuIntegrated = 1;
    moved.push_back(i);
}

/* at the end of do_first_halfstep_kick, on all tasks */
void ketju_run_integration(void)
{
    if(KetjuRegions.empty()) {return;} /* the same on every task */
    const int nr = (int)KetjuRegions.size();
    std::vector<std::vector<struct ketju_body>> sendb(NTask), recvb(NTask);
    std::vector<int> nrecv(NTask, 0), mine;
    long long skipped = 0;
    for(int r = 0; r < nr; r++)
    {
        const auto &reg = KetjuRegions[r];
        if(!ketju_region_is_integrated(reg)) {skipped++; continue;}
        const int root = reg[0].Task;
        if(root == ThisTask) {mine.push_back(r);}
        for(const auto &c : reg)
        {
            if(c.Task == ThisTask && root != ThisTask) {sendb[root].push_back(ketju_body_of(c.Index));}
            if(root == ThisTask && c.Task != ThisTask) {nrecv[c.Task]++;}
        }
    }
    if(skipped && ThisTask == 0) {printf("KETJU: %lld of %d regions have members on different steps: left to the tree in this step\n", skipped, nr);}
    /* the members to the integrating tasks */
    std::vector<MPI_Request> req;
    for(int t = 0; t < NTask; t++)
    {
        if(nrecv[t]) {recvb[t].resize(nrecv[t]); req.emplace_back(); MPI_Irecv(recvb[t].data(), (int)(nrecv[t] * sizeof(struct ketju_body)), MPI_BYTE, t, TAG_KETJU_BODY, MPI_COMM_WORLD, &req.back());}
    }
    for(int t = 0; t < NTask; t++)
    {
        if(!sendb[t].empty()) {req.emplace_back(); MPI_Isend(sendb[t].data(), (int)(sendb[t].size() * sizeof(struct ketju_body)), MPI_BYTE, t, TAG_KETJU_BODY, MPI_COMM_WORLD, &req.back());}
    }
    MPI_Waitall((int)req.size(), req.data(), MPI_STATUSES_IGNORE); req.clear();
    /* integrate, in the order of the regions; members from task t are taken in the order t sent them */
    std::vector<std::vector<struct ketju_result>> sendr(NTask), recvr(NTask);
    std::vector<size_t> taken(NTask, 0); std::vector<int> moved;
    for(int r : mine)
    {
        const auto &reg = KetjuRegions[r];
        std::vector<struct ketju_body> b;
        for(const auto &c : reg) {b.push_back(c.Task == ThisTask ? ketju_body_of(c.Index) : recvb[c.Task][taken[c.Task]++]);}
        std::vector<struct ketju_result> out;
        ketju_integrate_region(b, reg[0].Step, out);
        for(size_t q = 0; q < reg.size(); q++)
        {
            if(reg[q].Task == ThisTask) {ketju_write_back(out[q], reg[0].Step, moved);} else {sendr[reg[q].Task].push_back(out[q]);}
        }
    }
    /* the results back to the members' tasks, again in the order of the regions */
    std::vector<int> nback(NTask, 0);
    for(int r = 0; r < nr; r++)
    {
        const auto &reg = KetjuRegions[r];
        if(!ketju_region_is_integrated(reg) || reg[0].Task == ThisTask) {continue;}
        for(const auto &c : reg) {if(c.Task == ThisTask) {nback[reg[0].Task]++;}}
    }
    for(int t = 0; t < NTask; t++)
    {
        if(nback[t]) {recvr[t].resize(nback[t]); req.emplace_back(); MPI_Irecv(recvr[t].data(), (int)(nback[t] * sizeof(struct ketju_result)), MPI_BYTE, t, TAG_KETJU_RESULT, MPI_COMM_WORLD, &req.back());}
    }
    for(int t = 0; t < NTask; t++)
    {
        if(!sendr[t].empty()) {req.emplace_back(); MPI_Isend(sendr[t].data(), (int)(sendr[t].size() * sizeof(struct ketju_result)), MPI_BYTE, t, TAG_KETJU_RESULT, MPI_COMM_WORLD, &req.back());}
    }
    MPI_Waitall((int)req.size(), req.data(), MPI_STATUSES_IGNORE);
    std::fill(taken.begin(), taken.end(), 0);
    for(int r = 0; r < nr; r++)
    {
        const auto &reg = KetjuRegions[r];
        if(!ketju_region_is_integrated(reg) || reg[0].Task == ThisTask) {continue;}
        for(const auto &c : reg) {if(c.Task == ThisTask) {ketju_write_back(recvr[reg[0].Task][taken[reg[0].Task]++], reg[0].Step, moved);}}
    }
    if(!moved.empty()) {gizmo_motion_bound_raise(moved.data(), (int)moved.size());} /* velocities set outside the kick: the nodes must cover the drift */
}

/* at the start of do_second_halfstep_kick: members whose step ends now take their end velocity back from the chord velocity */
void ketju_set_end_velocities(void)
{
    std::vector<int> moved;
    for(int i : ActiveParticleList)
    {
        if(!P[i].KetjuIntegrated || P[i].Ti_begstep + P[i].dt_step != All.Ti_Current) {continue;}
        for(int k = 0; k < 3; k++) {P[i].dp[k] += P[i].Mass * (P[i].KetjuFinalVel[k] - P[i].Vel[k]); P[i].Vel[k] = P[i].KetjuFinalVel[k];}
        P[i].KetjuIntegrated = 0;
        moved.push_back(i);
    }
    if(!moved.empty()) {gizmo_motion_bound_raise(moved.data(), (int)moved.size());}
}

#ifdef TEST_KETJU_MSTAR_PAIR
/* time, then mass, position and velocity of both bodies */
static void ketju_pair_state(const struct ketju_system *R, double out[15])
{
    const struct ketju_system_physical_state *ps = R->physical_state;
    out[0] = ps->time;
    for(int i = 0; i < 2; i++) {out[1+7*i] = ps->mass[i]; for(int k = 0; k < 3; k++) {out[2+7*i+k] = ps->pos[i][k]; out[5+7*i+k] = ps->vel[i][k];}}
}

static void ketju_pair_print(const char *what, int task, const double *x, int n)
{
    printf("KETJU_MSTAR_PAIR %s %d", what, task); for(int j = 0; j < n; j++) {printf(" %.17g", x[j]);} printf("\n");
}

/* test: the particles with IDs 1 and 2 integrated as one group from TimeBegin to TimeMax. Task 0 prints what MSTAR gets and returns, in
   its units, and the final state every task holds, in code units */
void ketju_test_mstar_pair(void)
{
    double in[2][7] = {}; struct ketju_system R;
    for(int i = 0; i < NumPart; i++)
    {
        if(P[i].ID != 1 && P[i].ID != 2) {continue;}
        double *b = in[P[i].ID - 1]; b[0] = P[i].Mass;
        for(int k = 0; k < 3; k++) {b[1+k] = P[i].Pos[k]; b[4+k] = P[i].Vel[k];}
    }
    MPI_Reduce(ThisTask == 0 ? MPI_IN_PLACE : in, in, 14, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD); /* the input is on task 0 only */
    kj_mstar_create_system(&R, 0, 2, MPI_COMM_WORLD);
    ketju_set_constants(&R);
    struct ketju_system_physical_state *ps = R.physical_state;
    for(int i = 0; i < 2; i++) {ps->mass[i] = in[i][0]; for(int k = 0; k < 3; k++) {ps->pos[i][k] = in[i][1+k]; ps->vel[i][k] = in[i][4+k];}}
    ketju_state_change_units(&R, 1);
    double set[3] = {R.constants->G, R.constants->c, (All.TimeMax - All.TimeBegin) * KETJU_TIME_UNIT}, to_mstar[15], from_mstar[15], out[15];
    ketju_pair_state(&R, to_mstar);
    if(kj_mstar_run_integrator(&R, set[2]) != 0) {kj_mstar_free_system(&R); return;}
    ketju_pair_state(&R, from_mstar);
    ketju_state_change_units(&R, 0);
    ketju_pair_state(&R, out);
    double *all = new double[15 * (size_t)NTask];
    MPI_Gather(out, 15, MPI_DOUBLE, all, 15, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if(ThisTask == 0)
    {
        ketju_pair_print("set", 0, set, 3); ketju_pair_print("to", 0, to_mstar, 15); ketju_pair_print("from", 0, from_mstar, 15);
        for(int t = 0; t < NTask; t++) {ketju_pair_print("task", t, all + 15*t, 15);}
        printf("KETJU_MSTAR_PAIR steps %d failed %d\n", R.perf->successful_steps, R.perf->failed_steps); fflush(stdout);
    }
    delete[] all;
    kj_mstar_free_system(&R);
}
#endif

#endif
