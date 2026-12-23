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
#include "../../system/gpu_particles_arena.h"
#include "ketju_mstar_kokkos.h"
#if defined(KETJU_MERGERS) && defined(GALSF_RESOLVEDISM_RECORDS)
#include "../../galaxy_sf/single_star_record.h"
#if defined(KETJU_MERGE_STARS) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
#include "../../galaxy_sf/stellar_evolution_tables.h"
#endif
#endif
#if defined(KETJU_PN_REMNANTS) && !defined(TEST_KETJU_COMPACT_IDS)
#include "../../galaxy_sf/stellar_evolution_tables.h" /* remnant types */
#endif
#ifdef KETJU_MERGER_FILE
#include <unistd.h>
#endif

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

/* ---- shared steps ----
   The members of a region take the shortest of their steps, so that MSTAR and the host cover one interval for all of them. A centre in no
   region within twice the region radius of a member is put on the same step (and its step shortens the region's): it can then join the
   region at the region's next step boundary, not only at its own, and the region resolves it while it approaches. Every task knows every
   centre and its step from the search, so each moves its own stars without any communication. All these steps start now and each was
   allowed by find_timesteps, so the shortest of them is allowed too: a star only ever moves to a shorter, active bin. */
static void ketju_move_to_bin(int i, int bin)
{
    const int old = P[i].TimeBin, prev = PrevInTimeBin[i], next = NextInTimeBin[i];
    if(bin == old) {return;}
    TimeBinCount[old]--;
    if(FirstInTimeBin[old] == i) {FirstInTimeBin[old] = next;}
    if(LastInTimeBin[old] == i) {LastInTimeBin[old] = prev;}
    if(prev >= 0) {NextInTimeBin[prev] = next;}
    if(next >= 0) {PrevInTimeBin[next] = prev;}
    if(TimeBinCount[bin] > 0) {PrevInTimeBin[i] = LastInTimeBin[bin]; NextInTimeBin[LastInTimeBin[bin]] = i; NextInTimeBin[i] = -1; LastInTimeBin[bin] = i;}
    else {FirstInTimeBin[bin] = LastInTimeBin[bin] = i; PrevInTimeBin[i] = NextInTimeBin[i] = -1;}
    TimeBinCount[bin]++;
    P[i].TimeBin = bin;
    P[i].dt_step = GET_INTEGERTIME_FROM_TIMEBIN(bin);
}

/* first: for each centre the first one of its region (as ketju_join_centers gives it); size: centres per region. Sets the shared steps in
   centers and on the local stars; returns the steps the centres had before (for the log) */
static std::vector<integertime> ketju_share_steps(std::vector<struct ketju_center> &centers, const std::vector<int> &first, const std::vector<int> &size)
{
    const int n = (int)centers.size();
    std::vector<integertime> before(n);
    std::vector<int> group(first); /* regions, joined with the neighbours of their members */
    auto root = [&](int i) {while(group[i] != i) {i = group[i] = group[group[i]];} return i;};
    const double reach = 2 * All.KetjuRegionRadius;
    const struct ketju_grid grid(reach / All.cf_atime);
    std::unordered_map<unsigned long long, std::vector<int>> cells; /* members only */
    for(int i = 0; i < n; i++) {before[i] = centers[i].Step; if(size[first[i]] >= 2) {cells[grid.key(centers[i].Pos, 0, 0, 0)].push_back(i);}}
    for(int i = 0; i < n; i++)
    {
        if(size[first[i]] >= 2) {continue;}
        for(int dx = -1; dx <= 1; dx++) {for(int dy = -1; dy <= 1; dy++) {for(int dz = -1; dz <= 1; dz++)
        {
            auto cell = cells.find(grid.key(centers[i].Pos, dx, dy, dz));
            if(cell == cells.end()) {continue;}
            for(int j : cell->second)
            {
                double dr[3]; for(int k = 0; k < 3; k++) {dr[k] = centers[i].Pos[k] - centers[j].Pos[k];}
                gravity_box_nearest_image(dr[0], dr[1], dr[2], -1);
                if((dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]) * All.cf_atime * All.cf_atime >= reach * reach) {continue;}
                const int p = root(i), q = root(j);
                if(p != q) {group[std::max(p, q)] = std::min(p, q);}
            }
        }}}
    }
    std::vector<integertime> shortest(n, TIMEBASE); std::vector<int> count(n, 0);
    for(int i = 0; i < n; i++) {const int g = root(i); count[g]++; if(centers[i].Step > 0) {shortest[g] = std::min(shortest[g], centers[i].Step);}}
    int moved = 0;
    for(int i = 0; i < n; i++)
    {
        const int g = root(i);
        if(count[g] < 2 || shortest[g] >= centers[i].Step) {continue;}
        centers[i].Step = shortest[g];
        if(centers[i].Task == ThisTask) {ketju_move_to_bin(centers[i].Index, get_timestep_bin(shortest[g])); moved++;}
    }
    if(moved) {gpu_particles_arena_invalidate();} /* steps set on the host after the timestep pass: the device copy is re-uploaded */
    return before;
}

#ifdef TEST_KETJU_REGION_LOG
/* test: the centres a search was given and the regions it found */
static void ketju_print_regions(const std::vector<struct ketju_center> &centers, const std::vector<integertime> &before)
{
    if(ThisTask != 0) {return;}
    printf("KETJU_SEARCH %lld %.17g %d %d\n", (long long)All.Ti_Current, All.Time, (int)centers.size(), (int)KetjuRegions.size());
    for(const auto &c : centers)
    {
        printf("KETJU_CENTER %llu %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", (unsigned long long)c.ID, c.Task, c.Mass,
               c.Pos[0], c.Pos[1], c.Pos[2], c.Vel[0], c.Vel[1], c.Vel[2]);
    }
    for(size_t r = 0; r < KetjuRegions.size(); r++) {for(const auto &c : KetjuRegions[r]) {printf("KETJU_MEMBER %d %llu\n", (int)r, (unsigned long long)c.ID);}}
    for(size_t i = 0; i < centers.size(); i++) {printf("KETJU_STEP %llu %lld %lld\n", (unsigned long long)centers[i].ID, (long long)before[i], (long long)centers[i].Step);}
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
    const std::vector<integertime> before = ketju_share_steps(centers, first, size);
    (void)before;
    for(size_t i = 0; i < centers.size(); i++)
    {
        const int f = first[i];
        if(size[f] < 2) {continue;} /* alone: stays with the tree */
        if(f == (int)i) {region[f] = (int)KetjuRegions.size(); KetjuRegions.emplace_back();}
        KetjuRegions[region[f]].push_back(centers[i]);
    }
#ifdef TEST_KETJU_REGION_LOG
    ketju_print_regions(centers, before);
#endif
}

/* ---- the regions are integrated ----
   After the first half-kick of the step, each region whose members share one step is integrated with MSTAR over that step, in its
   centre-of-mass frame, on one task (MPI_COMM_SELF; ketju_region_tasks chooses it). The tree's own pair force between members is taken
   out by two negative half-kicks, with the walk's pair kernel: at the start, from the velocities the kick just set, and at the end
   positions, from the end velocities, before the host's closing kick adds it back. The members then drift on the chord to their end
   positions (the velocity trick of Mannerkoski et al. 2023), and their end velocity replaces the chord velocity at the closing kick.
   Members on other tasks travel to and from the integrating task by point-to-point messages whose sizes every task knows from the
   search: no collective and no communicator. */

#ifdef KETJU_MERGERS
/* what a body that others merged into takes from them: their metals, mass-weighted, and (a star alive) the drawn and birth masses of its
   record; it keeps its own age */
struct ketju_merger_data
{
#ifdef METALS
    double Metal[NUM_METAL_SPECIES];
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
    double Drawn, Birth; int Alive; /* Drawn, Birth: M_drawn and M_birth of its record (0 without); Alive: it has one and has not died */
#endif
    int Unused; /* the struct is not empty without either */
};
#endif
struct ketju_body /* a member as its task sends it: the state after the first half-kick */
{
    MyIDType ID, Child; int Index, Type;
    double Mass, TreeMass, Pos[3], Vel[3], Soft[2], Zeta[2]; /* TreeMass: the mass the last gravity call used; softening and AGS zeta as the walk uses them: [0] as target, [1] as source */
#ifdef KETJU_MERGERS
    double Radius; struct ketju_merger_data Data; /* contact radius (physical; 0: never collides) */
#endif
#ifdef KETJU_PN_REMNANTS
    int Compact; /* a compact remnant: MSTAR applies the PN terms between such bodies */
#endif
};
struct ketju_result /* comoving end position, end velocity (code units), mass */
{
    MyIDType ID, Child; int Index, Done; double Pos[3], Vel[3], Mass;
#ifdef KETJU_MERGERS
    int Merged; struct ketju_merger_data Data; /* 1: others merged into it, Data is its new; 2: it merged into another and is removed */
#endif
};

/* The other members of a region, as the tasks holding a member see them at the gravity call that ends the step. Another task's tree
   reaches this one as copies made at the last tree build, which between builds move on straight lines; the opening kick of the next step
   takes out the exact pair force, so the walk must see the partners where they are. The integrating task sends every task holding a
   member the end states of all members (with the results, no further message), and before the gravity call at the end of the step each
   such task overwrites its copies of the members on other tasks (ketju_refresh_partner_copies). */
struct ketju_partner {MyIDType ID, Child; integertime Ti; double Pos[3], Vel[3], Mass;};
static std::vector<struct ketju_partner> KetjuPartners;
static void ketju_note_partner(const struct ketju_result &r, integertime ti)
{
    struct ketju_partner q = {r.ID, r.Child, ti, {}, {}, r.Mass};
    for(int k = 0; k < 3; k++) {q.Pos[k] = r.Pos[k]; q.Vel[k] = r.Vel[k];}
    KetjuPartners.push_back(q);
}

/* a region is integrated if its members all have the same step: the same on every task (the search gathered the steps) */
static int ketju_region_is_integrated(const std::vector<struct ketju_center> &region)
{
    for(const auto &c : region) {if(c.Step != region[0].Step || c.Step <= 0) {return 0;}}
    return 1;
}

#ifdef KETJU_MERGERS
/* ---- mergers ----
   MSTAR merges two bodies of a region inside its integration: with KETJU_MERGE_STARS two live stars when they touch (the sum of their
   contact radii), at their centre of mass with mass and momentum conserved; the heavier survives. The integrating task sends the survivor
   its new mass, metals and record with its result, and the merged body mass 0: the next rearrangement of the particles removes it. Until
   then it moves with the survivor and exerts no force. */

#ifdef KETJU_PN_REMNANTS
/* Compact remnants: a star that has died as a neutron star or a black hole (the remnant type of the stellar tables for its drawn mass and
   birth metallicity). MSTAR takes them as its PN particles: the post-Newtonian terms of KetjuPNTerms act between them, and two of them
   merge at 12 Schwarzschild radii of their mass (with the recoil of MSTAR's fit if KetjuMergerKicks is 1). They do not collide as stars. */
static int ketju_is_compact(int i)
{
    if(P[i].Type != 4) {return 0;}
#ifdef TEST_KETJU_COMPACT_IDS /* test: the stars with these IDs and below are compact remnants */
    return P[i].ID <= (MyIDType)(TEST_KETJU_COMPACT_IDS);
#else
    if(P[i].StarIdx <= 0) {return 0;}
    const int s = single_star_slot(P[i].StarIdx), e = SingleStars.event_bits[s];
    if(e != SINGLE_STAR_EVENT_SN_DONE && e != SINGLE_STAR_EVENT_PAST_DEATH_AT_START) {return 0;}
    const int t = stellar_remnant_type(log10(SingleStars.M_drawn[s]), log10(DMAX(SingleStars.Z_birth[s], 1e-10)));
    return t == REM_ECSN || t == REM_CCSN || t == REM_FSN || t == REM_PPISN || t == REM_DBH;
#endif
}
#endif

#ifdef KETJU_MERGER_FILE
/* ---- the merger file ----
   Every merger is a row of the dataset "Mergers" of OutputDir/ketju_mergers.hdf5: the IDs and child numbers of the survivor (1) and of the
   body merged into it (2), their masses and the mass after (code units), the time of the merger (comoving runs: the start of the step) and
   whether it was a collision of two stars (1) or a merger of compact remnants (0). The integrating task keeps its rows until the next
   snapshot, whose existing collective brings them to task 0, which appends them in the order of time. */
struct ketju_merger_row {MyIDType ID1, Child1, ID2, Child2; double M1, M2, MRemnant, Time; int IsCollision;};
static std::vector<struct ketju_merger_row> KetjuMergerRows;
static int KetjuMergerFileOpen = 0; /* the file of this run has been created */

static hid_t ketju_merger_row_type(void)
{
    hid_t t = H5Tcreate(H5T_COMPOUND, sizeof(struct ketju_merger_row));
    H5Tinsert(t, "ID1", HOFFSET(struct ketju_merger_row, ID1), H5T_NATIVE_ULLONG);
    H5Tinsert(t, "Child1", HOFFSET(struct ketju_merger_row, Child1), H5T_NATIVE_ULLONG);
    H5Tinsert(t, "ID2", HOFFSET(struct ketju_merger_row, ID2), H5T_NATIVE_ULLONG);
    H5Tinsert(t, "Child2", HOFFSET(struct ketju_merger_row, Child2), H5T_NATIVE_ULLONG);
    H5Tinsert(t, "M1", HOFFSET(struct ketju_merger_row, M1), H5T_NATIVE_DOUBLE);
    H5Tinsert(t, "M2", HOFFSET(struct ketju_merger_row, M2), H5T_NATIVE_DOUBLE);
    H5Tinsert(t, "MRemnant", HOFFSET(struct ketju_merger_row, MRemnant), H5T_NATIVE_DOUBLE);
    H5Tinsert(t, "Time", HOFFSET(struct ketju_merger_row, Time), H5T_NATIVE_DOUBLE);
    H5Tinsert(t, "IsCollision", HOFFSET(struct ketju_merger_row, IsCollision), H5T_NATIVE_INT);
    return t;
}

/* collective, at each snapshot: the rows of all tasks to task 0, appended to the file (created at the first call of a run from initial
   conditions; a restart, from restart files or a snapshot, appends to an existing one) */
static void ketju_write_merger_rows(void)
{
    static_assert(sizeof(MyIDType) == sizeof(unsigned long long), "the merger file stores IDs as unsigned long long");
    int n = (int)(KetjuMergerRows.size() * sizeof(struct ketju_merger_row)), ntot = 0; std::vector<int> count(NTask), offset(NTask);
    MPI_Gather(&n, 1, MPI_INT, count.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    for(int t = 0; t < NTask; t++) {offset[t] = ntot; ntot += count[t];}
    std::vector<struct ketju_merger_row> all(ThisTask == 0 ? ntot / sizeof(struct ketju_merger_row) : 0);
    MPI_Gatherv(KetjuMergerRows.data(), n, MPI_BYTE, all.data(), count.data(), offset.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
    KetjuMergerRows.clear();
    if(ThisTask != 0) {return;}
    std::sort(all.begin(), all.end(), [](const struct ketju_merger_row &a, const struct ketju_merger_row &b)
              {return std::tie(a.Time, a.ID1, a.Child1, a.ID2, a.Child2) < std::tie(b.Time, b.ID1, b.Child1, b.ID2, b.Child2);});
    char buf[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(buf, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%sketju_mergers.hdf5", All.OutputDir);
    const hid_t type = ketju_merger_row_type();
    hid_t f = -1, d = -1;
    if((KetjuMergerFileOpen || RestartFlag != 0) && access(buf, F_OK) == 0) {f = H5Fopen(buf, H5F_ACC_RDWR, H5P_DEFAULT); if(f >= 0) {d = H5Dopen2(f, "Mergers", H5P_DEFAULT);}}
    else
    {
        f = H5Fcreate(buf, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        hsize_t dims[1] = {0}, maxdims[1] = {H5S_UNLIMITED}, chunk[1] = {64};
        const hid_t space = H5Screate_simple(1, dims, maxdims), plist = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(plist, 1, chunk);
        if(f >= 0) {d = H5Dcreate2(f, "Mergers", type, space, H5P_DEFAULT, plist, H5P_DEFAULT);}
        H5Pclose(plist); H5Sclose(space);
    }
    KetjuMergerFileOpen = 1;
    if(f < 0 || d < 0)
    {
        printf("KETJU: cannot write the merger file %s\n", buf); fflush(stdout);
        if(d >= 0) {H5Dclose(d);}
        if(f >= 0) {H5Fclose(f);}
        H5Tclose(type);
        endrun(7815);
        return; /* to the collective of ketju_output_states, which every task enters */
    }
    const hid_t old = H5Dget_space(d); hsize_t have[1]; H5Sget_simple_extent_dims(old, have, NULL); H5Sclose(old);
    if(RestartFlag != 0 && have[0] > 0 && !all.empty()) /* a resumed run can bring rows the file has already: the final restart files are written before the final snapshot */
    {
        std::vector<struct ketju_merger_row> rows(have[0]);
        if(H5Dread(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, rows.data()) >= 0)
        {
            auto key = [](const struct ketju_merger_row &q) {return std::tie(q.ID1, q.Child1, q.ID2, q.Child2, q.M1, q.M2, q.MRemnant, q.Time, q.IsCollision);};
            all.erase(std::remove_if(all.begin(), all.end(), [&](const struct ketju_merger_row &a) {return std::any_of(rows.begin(), rows.end(), [&](const struct ketju_merger_row &b) {return key(a) == key(b);});}), all.end());
        }
    }
    if(!all.empty())
    {
        hsize_t size[1] = {have[0] + all.size()}, start[1] = {have[0]}, add[1] = {all.size()};
        H5Dset_extent(d, size);
        const hid_t file_space = H5Dget_space(d), mem_space = H5Screate_simple(1, add, NULL);
        H5Sselect_hyperslab(file_space, H5S_SELECT_SET, start, NULL, add, NULL);
        H5Dwrite(d, type, mem_space, file_space, H5P_DEFAULT, all.data());
        H5Sclose(mem_space); H5Sclose(file_space);
    }
    H5Dclose(d); H5Fclose(f); H5Tclose(type);
}
#endif

/* the contact radius (physical code length) and the merger data of local particle i */
#ifdef KETJU_MERGE_STARS
/* the contact radius of a live star (physical code length), 0 once it has died. With the stellar tables: the table radius of its drawn mass
   and birth metallicity at its age since the start of the main sequence (trilinear over the grid stars, dead corners left out; at least
   100 yr), 0 without a record or past its lifetime. Without the tables: the main-sequence radius of its mass, R / Rsun = M^0.8 below
   1 Msun, M^0.57 above (Demircan & Kahraman 1991) */
static double ketju_contact_radius(int i, const struct ketju_merger_data &d)
{
    if(P[i].Mass <= 0) {return 0;}
#if defined(GALSF_RESOLVEDISM_RECORDS) && defined(GALSF_RESOLVEDISM_STELLAR_TABLES)
    if(P[i].StarIdx <= 0 || !d.Alive || d.Drawn <= 0) {return 0;}
    const int s = single_star_slot(P[i].StarIdx);
    const double logM = log10(d.Drawn), logZ = log10(DMAX(SingleStars.Z_birth[s], 1e-10));
    const double age = DMAX(evaluate_time_since_t_initial_in_Gyr(P[i].StellarAge), 0.) * 1.e9 - stellar_t_PMS(logM, logZ); /* [yr] */
    if(age >= stellar_lifetime(logM, logZ)) {return 0;}
    return pow(10., stellar_log_R_cm(logM, logZ, log10(DMAX(age, 100.)))) / UNIT_LENGTH_IN_CGS;
#else
#if defined(GALSF_RESOLVEDISM_RECORDS)
    if(P[i].StarIdx > 0 && !d.Alive) {return 0;}
#endif
    const double M = P[i].Mass * UNIT_MASS_IN_SOLAR;
    return SOLAR_RADIUS_CGS * ((M < 1) ? pow(M, 0.8) : pow(M, 0.57)) / UNIT_LENGTH_IN_CGS;
#endif
}
#endif

static void ketju_merger_body(int i, double &radius, struct ketju_merger_data &d)
{
    memset(&d, 0, sizeof(d)); radius = 0;
#ifdef METALS
    for(int k = 0; k < NUM_METAL_SPECIES; k++) {d.Metal[k] = P[i].Metallicity[k];}
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
    if(P[i].StarIdx > 0)
    {
        const int s = single_star_slot(P[i].StarIdx);
        d.Drawn = SingleStars.M_drawn[s]; d.Alive = 1;
#ifdef GALSF_RESOLVEDISM_WINDS
        d.Birth = SingleStars.M_birth[s];
#endif
#if defined(GALSF_RESOLVEDISM_STELLAR_TABLES) && defined(GALSF_FB_MECHANICAL)
        d.Alive = (SingleStars.event_bits[s] == 0);
#endif
    }
#endif
#ifdef KETJU_MERGE_STARS
    radius = ketju_contact_radius(i, d);
#endif
}

/* the mergers of an integration (R, its bodies in the order of b; t0: the start of the step): each survivor's new data in out, the merged
   ones marked, and a line in the log for each */
static void ketju_take_mergers(const std::vector<struct ketju_body> &b, const struct ketju_system *R, std::vector<struct ketju_result> &out)
{
    const int n = (int)b.size();
    std::vector<struct ketju_merger_data> d(n); std::vector<double> w(n);
    for(int i = 0; i < n; i++) {d[i] = b[i].Data; w[i] = b[i].Mass; out[i].Merged = 0;}
    for(int m = 0; m < R->num_mergers; m++)
    {
        const struct ketju_bh_merger_info *mi = &R->merger_infos[m];
        const int s = mi->extra_index1, v = mi->extra_index2;
        if(s < 0 || s >= n || v < 0 || v >= n) {continue;}
        const double ws = w[s], wv = w[v], wt = ws + wv;
#ifdef METALS
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {d[s].Metal[k] = (ws * d[s].Metal[k] + wv * d[v].Metal[k]) / wt;}
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
        if(d[s].Alive) {d[s].Drawn += d[v].Drawn; d[s].Birth += d[v].Birth;}
#endif
        w[s] = wt; out[s].Merged = 1; out[v].Merged = 2;
        const double t = All.Time + (All.ComovingIntegrationOn ? 0 : mi->t_merger / KETJU_TIME_UNIT); /* comoving: the start of the step */
#ifdef KETJU_MERGER_FILE
        KetjuMergerRows.push_back({b[s].ID, b[s].Child, b[v].ID, b[v].Child, mi->m1 / UNIT_MASS_IN_SOLAR, mi->m2 / UNIT_MASS_IN_SOLAR, mi->m_remnant / UNIT_MASS_IN_SOLAR, t, mi->is_collision});
#endif
        printf("KETJU: %s: ID %llu (child %llu, mass %g) into ID %llu (child %llu, mass %g) at time %.10g, mass after %g\n",
               mi->is_collision ? "star collision" : "merger of compact remnants", (unsigned long long)b[v].ID, (unsigned long long)b[v].Child, mi->m2 / UNIT_MASS_IN_SOLAR,
               (unsigned long long)b[s].ID, (unsigned long long)b[s].Child, mi->m1 / UNIT_MASS_IN_SOLAR, t, mi->m_remnant / UNIT_MASS_IN_SOLAR);
#ifdef TEST_KETJU_REGION_LOG
        printf("KETJU_MERGER %lld %.17g %llu %llu %llu %llu %.17g %.17g %.17g %d\n", (long long)All.Ti_Current, t, (unsigned long long)b[s].ID, (unsigned long long)b[s].Child,
               (unsigned long long)b[v].ID, (unsigned long long)b[v].Child, mi->m1 / UNIT_MASS_IN_SOLAR, mi->m2 / UNIT_MASS_IN_SOLAR, mi->m_remnant / UNIT_MASS_IN_SOLAR, mi->is_collision);
#endif
    }
    for(int i = 0; i < n; i++) {if(out[i].Merged == 1) {out[i].Data = d[i];}}
}

/* a member's own task: the mass, metals and record its region's integration gave it */
static void ketju_apply_merger(int i, const struct ketju_result &r)
{
    P[i].Mass = r.Mass;
    if(r.Merged == 1)
    {
#ifdef METALS
        for(int k = 0; k < NUM_METAL_SPECIES; k++) {P[i].Metallicity[k] = r.Data.Metal[k];}
#endif
#ifdef GALSF_RESOLVEDISM_RECORDS
        if(P[i].StarIdx > 0 && r.Data.Alive)
        {
            const int s = single_star_slot(P[i].StarIdx);
            SingleStars.M_drawn[s] = r.Data.Drawn;
#ifdef GALSF_RESOLVEDISM_WINDS
            SingleStars.M_birth[s] = r.Data.Birth;
#endif
        }
#endif
    }
    TreeMomentsStaleFlag = 1; /* the node masses follow at the next gravity call */
    host_walk_shadow_update_particle(i);
    gpu_particles_arena_invalidate();
}
#endif

static struct ketju_body ketju_body_of(int i)
{
    struct ketju_body b = {P[i].ID, P[i].ID_child_number, i, P[i].Type, P[i].Mass, P[i].KetjuTreeMass > 0 ? (double)P[i].KetjuTreeMass : P[i].Mass, {}, {}, {}, {}};
    for(int k = 0; k < 3; k++) {b.Pos[k] = P[i].Pos[k]; b.Vel[k] = P[i].Vel[k];}
    b.Soft[0] = b.Soft[1] = ForceSoftening_KernelRadius(i);
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) || defined(ADAPTIVE_GRAVSOFT_FORALL)
    grav_target_select_soft_and_zeta(P[i].Type, P[i].AGS_zeta, b.Soft[0], b.Zeta[0]);
#if defined(ADAPTIVE_GRAVSOFT_FORALL)
    b.Zeta[1] = P[i].AGS_zeta;
#endif
#endif
#ifdef KETJU_MERGERS
    ketju_merger_body(i, b.Radius, b.Data);
#endif
#ifdef KETJU_PN_REMNANTS
    b.Compact = ketju_is_compact(i);
    if(b.Compact) {b.Radius = 0;}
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

/* the start state of each region whose step is still running, on the task that integrated it: a snapshot or a restart in the middle of the
   step needs it. One entry per member, a region's members in a row (Count in each) */
struct ketju_saved
{
    MyIDType ID, Child; integertime T0, T1; int Count; double Mass, Pos[3], Vel[3], Com[6];
#ifdef KETJU_MERGERS
    double Radius; /* contact radius in the units of MSTAR */
#endif
#ifdef KETJU_PN_REMNANTS
    int Compact; /* the compact remnants come first, as integrated */
#endif
};
static std::vector<struct ketju_saved> KetjuSaved;

/* the physical time from t0 to t1, and the scale factor and Hubble rate at t1 */
static double ketju_physical_time(integertime t0, integertime t1, double *a1, double *hub1)
{
    *a1 = All.cf_atime; *hub1 = 0;
    if(!All.ComovingIntegrationOn) {return (t1 - t0) * All.Timebase_interval;}
    const double a0 = All.TimeBegin * exp(t0 * All.Timebase_interval);
    *a1 = All.TimeBegin * exp(t1 * All.Timebase_interval); *hub1 = hubble_function(*a1);
    return get_gravkick_factor(t0, t1, -1, 0) * a0 * exp(0.5 * (t1 - t0) * All.Timebase_interval);
}

/* integrates one region on this task over its step; out gets the members' end states in the order of b */
static void ketju_integrate_region(const std::vector<struct ketju_body> &b, integertime step, std::vector<struct ketju_result> &out)
{
    const int n = (int)b.size();
    out.assign(n, {});
    for(int i = 0; i < n; i++) {out[i].ID = b[i].ID; out[i].Child = b[i].Child; out[i].Index = b[i].Index; out[i].Done = 0; out[i].Mass = b[i].Mass;}
#ifdef KETJU_PN_REMNANTS
    int npn = 0; std::vector<int> order; /* MSTAR takes the compact remnants first: integrate in that order, give the results in the given one */
    for(int i = 0; i < n; i++) {if(b[i].Compact) {order.push_back(i); npn++;}}
    for(int i = 0; i < n; i++) {if(!b[i].Compact) {order.push_back(i);}}
    for(int q = 0; q < n; q++)
    {
        if(order[q] == q) {continue;}
        std::vector<struct ketju_body> bs(n); std::vector<struct ketju_result> os;
        for(int k = 0; k < n; k++) {bs[k] = b[order[k]];}
        ketju_integrate_region(bs, step, os);
        for(int k = 0; k < n; k++) {out[order[k]] = os[k];}
        return;
    }
#endif
    const integertime t0 = All.Ti_Current, t1 = t0 + step, tmid = t0 + step / 2;
    double a0 = All.cf_atime, a1, hub0 = All.ComovingIntegrationOn ? hubble_function(a0) : 0, hub1, kick0, kick1;
    const double dt = ketju_physical_time(t0, t1, &a1, &hub1);
    kick0 = get_gravkick_factor(t0, tmid, -1, 0); kick1 = get_gravkick_factor(tmid, t1, -1, 0);
    /* centre of mass, nearest images of the first member */
    double M = 0, com[6] = {0, 0, 0, 0, 0, 0};
    std::vector<double> x(3 * n), m(n), mt(n);
    for(int i = 0; i < n; i++)
    {
        double d[3]; for(int k = 0; k < 3; k++) {d[k] = b[i].Pos[k] - b[0].Pos[k];}
        gravity_box_nearest_image(d[0], d[1], d[2], -1);
        for(int k = 0; k < 3; k++) {x[3*i+k] = b[0].Pos[k] + d[k]; com[k] += b[i].Mass * d[k]; com[3+k] += b[i].Mass * b[i].Vel[k];}
        m[i] = b[i].Mass; mt[i] = b[i].TreeMass; M += b[i].Mass;
    }
    for(int k = 0; k < 3; k++) {com[k] = b[0].Pos[k] + com[k] / M; com[3+k] /= M;}
    std::vector<double> dv;
    const double r_max = ketju_pair_kicks(b, x, mt, kick0, a0, dv); /* the force the opening kick used: with the masses of its gravity call */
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
#ifdef KETJU_PN_REMNANTS
    kj_mstar_create_system(&R, npn, n - npn, MPI_COMM_SELF);
    R.options->PN_flags = All.KetjuPNTerms; R.options->enable_bh_mergers = 1; R.options->enable_bh_merger_kicks = All.KetjuMergerKicks;
#else
    kj_mstar_create_system(&R, 0, n, MPI_COMM_SELF);
#endif
    ketju_set_constants(&R);
    if(All.KetjuUseStarStarSoftening) {R.options->star_star_softening = All.ForceSoftening[4] * a0 * UNIT_LENGTH_IN_PC;}
#ifdef KETJU_MERGERS
    std::vector<double> radius(n); int collide = 0;
    for(int i = 0; i < n; i++) {radius[i] = b[i].Radius * UNIT_LENGTH_IN_PC; collide |= (radius[i] > 0);}
    if(collide) {R.collision_radius = radius.data();}
#endif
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
    for(int i = 0; i < n; i++)
    {
        struct ketju_saved sv = {b[i].ID, b[i].Child, t0, t1, n, ps->mass[i], {}, {}, {}};
        for(int k = 0; k < 3; k++) {sv.Pos[k] = ps->pos[i][k]; sv.Vel[k] = ps->vel[i][k];}
        for(int k = 0; k < 6; k++) {sv.Com[k] = com[k];}
#ifdef KETJU_MERGERS
        sv.Radius = radius[i];
#endif
#ifdef KETJU_PN_REMNANTS
        sv.Compact = b[i].Compact;
#endif
        KetjuSaved.push_back(sv);
    }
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
#ifdef KETJU_MERGERS
        ketju_take_mergers(b, &R, out);
#endif
        for(int i = 0; i < n; i++)
        {
            out[i].Done = 1; out[i].Mass = m[i];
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
#ifdef KETJU_MERGERS
    if(r.Merged) {ketju_apply_merger(i, r);}
#endif
    host_walk_shadow_update_particle(i); /* other particles' walks drift the member with the chord velocity */
    P[i].KetjuIntegrated = 1;
    moved.push_back(i);
}

/* Which task integrates each region: the same on all tasks, from the regions alone. A region's cost is taken as the square of its size
   (MSTAR's work per step grows with the number of pairs). Regions are taken from the costliest down; each stays on the task that holds
   most of its members unless that would load the task beyond the mean load (or the region's own cost, if larger), in which case it
   goes to the least loaded task. Members on other tasks travel there and back by point-to-point messages as before. -1: not integrated */
static std::vector<int> ketju_region_tasks(void)
{
    const int nr = (int)KetjuRegions.size();
    std::vector<int> task(nr, -1), order;
    std::vector<double> load(NTask, 0.), cost(nr, 0.);
    double total = 0;
    for(int r = 0; r < nr; r++)
    {
        if(!ketju_region_is_integrated(KetjuRegions[r])) {continue;}
        cost[r] = (double)KetjuRegions[r].size() * KetjuRegions[r].size(); total += cost[r]; order.push_back(r);
    }
    std::stable_sort(order.begin(), order.end(), [&](int p, int q) {return cost[p] > cost[q];});
    const double mean = total / NTask;
    for(int r : order)
    {
        std::unordered_map<int, int> held; int home = KetjuRegions[r][0].Task;
        for(const auto &c : KetjuRegions[r]) {held[c.Task]++;}
        for(const auto &h : held) {if(h.second > held[home] || (h.second == held[home] && h.first < home)) {home = h.first;}}
        int t = home;
        if(load[home] + cost[r] > std::max(mean, cost[r])) {t = (int)(std::min_element(load.begin(), load.end()) - load.begin());}
        task[r] = t; load[t] += cost[r];
    }
    return task;
}

/* at the end of do_first_halfstep_kick, on all tasks */
void ketju_run_integration(void)
{
    KetjuSaved.erase(std::remove_if(KetjuSaved.begin(), KetjuSaved.end(), [](const struct ketju_saved &sv) {return sv.T1 <= All.Ti_Current;}), KetjuSaved.end());
    if(KetjuRegions.empty()) {return;} /* the same on every task */
    const int nr = (int)KetjuRegions.size();
    std::vector<std::vector<struct ketju_body>> sendb(NTask), recvb(NTask);
    std::vector<int> nrecv(NTask, 0), mine;
    const std::vector<int> task = ketju_region_tasks();
    long long skipped = 0;
    for(int r = 0; r < nr; r++)
    {
        const auto &reg = KetjuRegions[r];
        if(!ketju_region_is_integrated(reg)) {skipped++; continue;}
        const int root = task[r];
#ifdef TEST_KETJU_REGION_LOG
        if(ThisTask == 0) {printf("KETJU_TASK %lld %d %d\n", (long long)All.Ti_Current, r, root);}
#endif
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
        std::vector<int> to; /* the other tasks holding members: each gets the whole region */
        for(const auto &c : reg) {if(c.Task != ThisTask && std::find(to.begin(), to.end(), c.Task) == to.end()) {to.push_back(c.Task);}}
        for(int t : to) {sendr[t].insert(sendr[t].end(), out.begin(), out.end());}
        const bool here = (int)to.size() < (int)reg.size() && std::any_of(reg.begin(), reg.end(), [](const struct ketju_center &c) {return c.Task == ThisTask;}); /* this task may integrate a region it holds no member of */
        for(size_t q = 0; q < reg.size(); q++)
        {
            if(reg[q].Task == ThisTask) {ketju_write_back(out[q], reg[0].Step, moved);} else if(out[q].Done && here) {ketju_note_partner(out[q], All.Ti_Current + reg[0].Step);}
        }
    }
    /* the results back to the members' tasks, again in the order of the regions: every member of a region to each task holding one */
    std::vector<int> nback(NTask, 0);
    for(int r = 0; r < nr; r++)
    {
        const auto &reg = KetjuRegions[r];
        if(task[r] < 0 || task[r] == ThisTask) {continue;}
        for(const auto &c : reg) {if(c.Task == ThisTask) {nback[task[r]] += (int)reg.size(); break;}}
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
        if(task[r] < 0 || task[r] == ThisTask) {continue;}
        int holds = 0; for(const auto &c : reg) {holds |= (c.Task == ThisTask);}
        if(!holds) {continue;}
        for(const auto &c : reg)
        {
            const struct ketju_result &res = recvr[task[r]][taken[task[r]]++];
            if(c.Task == ThisTask) {ketju_write_back(res, reg[0].Step, moved);} else if(res.Done) {ketju_note_partner(res, All.Ti_Current + reg[0].Step);}
        }
    }
    if(!moved.empty()) {gizmo_motion_bound_raise(moved.data(), (int)moved.size());} /* velocities set outside the kick: the nodes must cover the drift */
}

/* before the gravity call: the copies of the members of other tasks (from the last tree build) take the states the integration gave them
   for this time; work per member only. A member not imported as a single leaf here is not refreshed (counted in the log under
   TEST_KETJU_REGION_LOG): the walk then cannot have used it as a leaf either */
void ketju_refresh_partner_copies(void)
{
    if(KetjuPartners.empty()) {return;}
    std::vector<struct ketju_partner> keep;
    for(const auto &q : KetjuPartners)
    {
        if(q.Ti > All.Ti_Current) {keep.push_back(q); continue;}
        if(q.Ti < All.Ti_Current) {continue;}
        const int done = let_ketju_refresh_foreign_leaf(q.ID, q.Child, q.Pos, q.Vel, q.Mass);
#ifdef TEST_KETJU_REGION_LOG
        printf("KETJU_REFRESH %d %llu %d\n", ThisTask, (unsigned long long)q.ID, done);
#else
        (void)done;
#endif
    }
    KetjuPartners.swap(keep);
}

/* at the end of compute_grav_accelerations: the masses the force was computed with, which the opening kick of the next step will use even
   if the stars lose mass in between (winds, feedback); the start of the integration takes this force out */
void ketju_record_tree_mass(void)
{
    for(int i : ActiveParticleList) {if(P[i].Type == 4) {P[i].KetjuTreeMass = P[i].Mass;}}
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
#ifdef TEST_KETJU_MASS_LOSS /* test: the members lose this fraction of their mass after each gravity call, as with winds */
        for(int k = 0; k < 3; k++) {P[i].dp[k] -= TEST_KETJU_MASS_LOSS * P[i].Mass * P[i].Vel[k];}
        P[i].Mass *= 1 - TEST_KETJU_MASS_LOSS;
        host_walk_shadow_update_particle(i);
#endif
    }
    if(!moved.empty()) {gizmo_motion_bound_raise(moved.data(), (int)moved.size());}
}

/* ---- snapshots and restarts ----
   A snapshot shows the members of a region on their chord. Around the write (savepositions) they show instead the state MSTAR gives at the
   time of the snapshot, from the start of their step to its end (where the end velocity kept for the closing kick still lacks the tree's
   pair force): the task that integrated their region integrates it again from the saved start to that time. As members may have
   changed tasks since, these states are gathered on all tasks: one collective per snapshot. */
struct ketju_output {MyIDType ID, Child; double Pos[3], Vel[3];};
static std::vector<std::pair<int, struct ketju_output>> KetjuSwapped; /* local index, the state it had before the write */

static void ketju_swap(int i, double pos[3], double vel[3])
{
    for(int k = 0; k < 3; k++) {double x = P[i].Pos[k], v = P[i].Vel[k]; P[i].Pos[k] = pos[k]; P[i].Vel[k] = vel[k]; pos[k] = x; vel[k] = v;}
}

/* before == 1: before the write, 0: after it */
void ketju_output_states(int before)
{
    if(!before)
    {
        for(auto &sw : KetjuSwapped) {ketju_swap(sw.first, sw.second.Pos, sw.second.Vel);}
        KetjuSwapped.clear();
        return;
    }
#ifdef KETJU_MERGER_FILE
    ketju_write_merger_rows();
#endif
    const integertime t = All.Ti_Current;
    std::vector<struct ketju_output> mine;
    for(size_t q = 0; q < KetjuSaved.size(); q += KetjuSaved[q].Count)
    {
        const struct ketju_saved *sv = &KetjuSaved[q]; const int n = sv->Count;
        if(!(sv->T0 <= t && t <= sv->T1)) {continue;}
        double a1, hub1; const double dt = ketju_physical_time(sv->T0, t, &a1, &hub1), drift = get_drift_factor(sv->T0, t, -1, 0);
        struct ketju_system R;
#ifdef KETJU_PN_REMNANTS
        int npn = 0; for(int i = 0; i < n; i++) {npn += sv[i].Compact;}
        kj_mstar_create_system(&R, npn, n - npn, MPI_COMM_SELF);
        R.options->PN_flags = All.KetjuPNTerms; R.options->enable_bh_mergers = 1; R.options->enable_bh_merger_kicks = All.KetjuMergerKicks;
#else
        kj_mstar_create_system(&R, 0, n, MPI_COMM_SELF);
#endif
        ketju_set_constants(&R);
        if(All.KetjuUseStarStarSoftening) {R.options->star_star_softening = All.ForceSoftening[4] * (All.ComovingIntegrationOn ? All.TimeBegin * exp(sv->T0 * All.Timebase_interval) : 1) * UNIT_LENGTH_IN_PC;}
        struct ketju_system_physical_state *ps = R.physical_state;
        ps->time = 0;
        for(int i = 0; i < n; i++) {ps->mass[i] = sv[i].Mass; for(int k = 0; k < 3; k++) {ps->pos[i][k] = sv[i].Pos[k]; ps->vel[i][k] = sv[i].Vel[k];}}
#ifdef KETJU_MERGERS
        std::vector<double> radius(n); int collide = 0; /* the same contacts as in the step */
        for(int i = 0; i < n; i++) {radius[i] = sv[i].Radius; collide |= (radius[i] > 0);}
        if(collide) {R.collision_radius = radius.data();}
#endif
        ketju_state_change_units(&R, 1);
        const int failed = (t > sv->T0) ? kj_mstar_run_integrator(&R, dt * KETJU_TIME_UNIT) : 0; /* at the start: the saved state itself */
        ketju_state_change_units(&R, 0);
        for(int i = 0; i < n && !failed; i++)
        {
            struct ketju_output o = {sv[i].ID, sv[i].Child, {}, {}};
            for(int k = 0; k < 3; k++)
            {
                o.Pos[k] = sv[i].Com[k] + sv[i].Com[3+k] * drift + ps->pos[i][k] / a1;
                o.Vel[k] = sv[i].Com[3+k] + (ps->vel[i][k] - hub1 * ps->pos[i][k]) * a1;
            }
            mine.push_back(o);
        }
        kj_mstar_free_system(&R);
    }
    int n = (int)mine.size(), ntot = 0; std::vector<int> count(NTask), offset(NTask);
    MPI_Allgather(&n, 1, MPI_INT, count.data(), 1, MPI_INT, MPI_COMM_WORLD);
    for(int k = 0; k < NTask; k++) {offset[k] = ntot; ntot += count[k];}
    std::vector<struct ketju_output> all(ntot);
    if(ntot > 0)
    {
        MPI_Datatype type; MPI_Type_contiguous((int)sizeof(struct ketju_output), MPI_BYTE, &type); MPI_Type_commit(&type);
        MPI_Allgatherv(mine.data(), n, type, all.data(), count.data(), offset.data(), type, MPI_COMM_WORLD);
        MPI_Type_free(&type);
    }
    std::unordered_map<MyIDType, std::vector<int>> by_id; for(int q = 0; q < ntot; q++) {by_id[all[q].ID].push_back(q);}
    for(int i = 0; i < NumPart; i++)
    {
        if(!P[i].KetjuIntegrated) {continue;}
        auto it = by_id.find(P[i].ID); int found = -1;
        if(it != by_id.end()) {for(int q : it->second) {if(all[q].Child == P[i].ID_child_number) {found = q;}}}
        if(found < 0) {continue;}
        struct ketju_output o = all[found];
        ketju_swap(i, o.Pos, o.Vel);
        KetjuSwapped.push_back({i, o});
    }
}

/* a restart with a larger TimeMax halves the integer times (readjust_timebase): those of the running steps kept here follow */
void ketju_halve_integer_times(void)
{
    for(auto &sv : KetjuSaved) {sv.T0 /= 2; sv.T1 /= 2;}
    for(auto &q : KetjuPartners) {q.Ti /= 2;}
}

/* the saved start states in the restart files (modus 0 write, 1 read); without io: the bytes of an entry, for the layout header */
unsigned long long ketju_restart_io(void (*io)(void *, size_t, int), int modus)
{
#ifdef KETJU_MERGER_FILE
    if(!io) {return sizeof(struct ketju_saved) + sizeof(struct ketju_partner) + sizeof(struct ketju_merger_row);}
#else
    if(!io) {return sizeof(struct ketju_saved) + sizeof(struct ketju_partner);}
#endif
    long long n = (long long)KetjuSaved.size();
    io(&n, sizeof(n), modus);
    if(modus == 1) {KetjuSaved.resize(n);}
    if(n > 0) {io(KetjuSaved.data(), n * sizeof(struct ketju_saved), modus);}
    n = (long long)KetjuPartners.size(); /* and the end states of the members of other tasks, for the copies at the end of the step */
    io(&n, sizeof(n), modus);
    if(modus == 1) {KetjuPartners.resize(n);}
    if(n > 0) {io(KetjuPartners.data(), n * sizeof(struct ketju_partner), modus);}
#ifdef KETJU_MERGER_FILE
    n = (long long)KetjuMergerRows.size(); /* and the rows not yet in the merger file */
    io(&n, sizeof(n), modus);
    if(modus == 1) {KetjuMergerRows.resize(n);}
    if(n > 0) {io(KetjuMergerRows.data(), n * sizeof(struct ketju_merger_row), modus);}
    return sizeof(struct ketju_saved) + sizeof(struct ketju_partner) + sizeof(struct ketju_merger_row);
#endif
    return sizeof(struct ketju_saved) + sizeof(struct ketju_partner);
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
