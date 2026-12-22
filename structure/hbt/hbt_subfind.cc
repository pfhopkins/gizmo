/* SUBFIND_HBT inside GIZMO: subhaloes of every FOF group from the previous catalogue's subhaloes (history-based
   tracking, after GADGET-4's SUBFIND-HBT), written with the groups to groups_NNN/fof_subhalo_tab_NNN.hdf5 in
   GADGET-4's dataset names. Called from fof_save_groups at every FOF output (snapshot times, RestartFlag 3).
   The finder works on copies of the group members (collected in fof_save_groups); P[] and CellP[] are neither changed
   nor reordered, so there is no particle layout to restore.
   Task 0 gathers the members in global (group, type, key) order, matches their keys against the previous catalogue
   and sends every group whole to one task (largest first, to the task with the least work so far); every task
   processes its groups with the kernels (hbt_group_core.h, hbt_unbind_core.h, hbt_tree_potential.h); task 0 collects
   the subhaloes and the member order and writes the file. A group above SUBFIND_HBT_LARGE_GROUP_FACTOR x particles /
   tasks is large: after the others, the task holding it processes it with the tasks whose node memory holds the replicated
   set (hbt_coll_takes_part; hbt_collective_mpi.h: candidates spread over them, the large sets unbound by them together with only
   positions, masses and kernel radii replicated;
   bitwise the one-task result; SUBFIND_HBT_ONE_TASK_PER_GROUP: every group on one task). Task 0 holds all group members
   once (about 0.3 kB per member).
   History lives in the last catalogue on disk: the nearest earlier catalogue with subhaloes is the previous one;
   without one every group becomes one subhalo (seed). */
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <vector>
#include <string>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"

#if defined(FOF) && defined(SUBFIND_HBT)
#include <hdf5.h>
#include "../../mesh/kernel.h"
#include "hbt_catalogue.h"
#include "hbt_sfr_core.h"
#include "hbt_unbind_core.h"
#include "hbt_kernel_gizmo.h"
#include "hbt_group_core.h"
#include "hbt_collective_mpi.h"
#include "hbt_so_core.h"
#ifdef SUBCLUSTER
#include "../subcluster/subcluster_gizmo.h"
#endif
#ifdef SUBCLOUD
#include "../subcloud/subcloud_gizmo.h"
#endif

#ifndef SUBFIND_HBT_COLLECTIVE_BYTES_PER_MEMBER
#define SUBFIND_HBT_COLLECTIVE_BYTES_PER_MEMBER 200.
#endif
#ifndef SUBFIND_HBT_COLLECTIVE_MEM_FRACTION
#define SUBFIND_HBT_COLLECTIVE_MEM_FRACTION 0.6
#endif

/* free memory of this node in bytes: MemAvailable, capped by the room under every cgroup memory limit above this task
   (v2 memory.max, else the v1 memory controller; reclaimable inactive file pages counted as free); -1 if unknown */
static double hbt_node_free_bytes(void)
{
    double fr = -1; char line[4096]; std::string cg2, cg1; bool has2 = false, has1 = false; FILE *fs = fopen("/proc/meminfo", "r");
    if(fs) {while(fgets(line, sizeof(line), fs)) {if(!strncmp(line, "MemAvailable:", 13)) {fr = 1024. * atof(line + 13);}} fclose(fs);}
    if((fs = fopen("/proc/self/cgroup", "r")))
    {
        while(fgets(line, sizeof(line), fs))
        {
            const char *c1 = strchr(line, ':'), *c2 = c1 ? strchr(c1 + 1, ':') : NULL; if(!c2) {continue;}
            const std::string ctl(c1 + 1, c2 - c1 - 1);
            if(!strncmp(line, "0::", 3)) {cg2 = c2 + 1; has2 = true;}
            else if(("," + ctl + ",").find(",memory,") != std::string::npos) {cg1 = c2 + 1; has1 = true;}
        }
        fclose(fs);
    }
    static bool warned = false;
    if(!has2 && !has1 && !warned) {printf("SUBFIND_HBT: no cgroup memory controller found, free memory from MemAvailable only\n"); fflush(stdout); warned = true;}
    const bool v2 = has2 && !has1;   /* hybrid hosts: the memory controller is in v1 */
    std::string cg = v2 ? cg2 : cg1; const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
    if(!v2 && !has1) {return fr;}
    while(!cg.empty() && (cg.back() == '\n' || cg.back() == '/')) {cg.pop_back();}
    for(std::string p = cg;;)
    {
        const std::string d = root + p; double mx = -1, cur = -1, inact = 0;
        if((fs = fopen((d + (v2 ? "/memory.max" : "/memory.limit_in_bytes")).c_str(), "r"))) {if(fgets(line, sizeof(line), fs) && strncmp(line, "max", 3)) {mx = atof(line);} fclose(fs);}
        if(mx >= 1e18) {mx = -1;}   /* v1 without a limit */
        if(mx > 0 && (fs = fopen((d + (v2 ? "/memory.current" : "/memory.usage_in_bytes")).c_str(), "r"))) {if(fgets(line, sizeof(line), fs)) {cur = atof(line);} fclose(fs);}
        const char *ik = v2 ? "inactive_file " : "total_inactive_file "; const size_t il = strlen(ik);
        if(mx > 0 && (fs = fopen((d + "/memory.stat").c_str(), "r"))) {while(fgets(line, sizeof(line), fs)) {if(!strncmp(line, ik, il)) {inact = atof(line + il);}} fclose(fs);}
        if(mx > 0 && cur >= 0) {const double r = mx - cur + inact; if(fr < 0 || r < fr) {fr = r;}}
        const size_t sl = p.rfind('/');
        if(p.empty() || sl == std::string::npos) {break;}
        p = p.substr(0, sl);
    }
    return fr;
}

/* does this task take part in the collective processing of a set of n members held by task own? Per node as many tasks as fit
   SUBFIND_HBT_COLLECTIVE_MEM_FRACTION of the node's free memory at SUBFIND_HBT_COLLECTIVE_BYTES_PER_MEMBER per member (owner always,
   then the lowest node ranks); the result does not depend on the number of tasks taking part (STL-549) */
static bool hbt_coll_takes_part(long long n, int own, MPI_Comm node)
{
    int nr, nn; MPI_Comm_rank(node, &nr); MPI_Comm_size(node, &nn);
    double fr = (nr == 0) ? hbt_node_free_bytes() : 0; MPI_Bcast(&fr, 1, MPI_DOUBLE, 0, node);
    int ownr = (ThisTask == own) ? nr : -1, on; MPI_Allreduce(&ownr, &on, 1, MPI_INT, MPI_MAX, node);
    double k = (fr < 0) ? nn : floor((SUBFIND_HBT_COLLECTIVE_MEM_FRACTION) * fr / ((SUBFIND_HBT_COLLECTIVE_BYTES_PER_MEMBER) * (double)n));
#ifdef SUBFIND_HBT_COLLECTIVE_MAX_TASKS_PER_NODE
    if(k > (SUBFIND_HBT_COLLECTIVE_MAX_TASKS_PER_NODE)) {k = (SUBFIND_HBT_COLLECTIVE_MAX_TASKS_PER_NODE);}
#endif
    if(ThisTask == own) {return true;}
    const int i = nr - ((on >= 0 && on < nr) ? 1 : 0);   /* index among this node's tasks other than the owner */
    return (double)i < k - (on >= 0 ? 1 : 0);
}

static int hbt_sf_member_cmp(const void *a, const void *b)
{
    const hbt_member_t *x = (const hbt_member_t *)a, *y = (const hbt_member_t *)b;
    if(x->GrNr != y->GrNr) {return (x->GrNr < y->GrNr) ? -1 : 1;}
    if(x->Type != y->Type) {return (x->Type < y->Type) ? -1 : 1;}
    if(x->ID != y->ID) {return (x->ID < y->ID) ? -1 : 1;}
    if(x->Child != y->Child) {return (x->Child < y->Child) ? -1 : 1;}
    return 0;
}

/* all tasks' items on task 0, in task order; count per task below 2^31 items */
static void hbt_sf_gather(const void *local, long nitems, size_t itemsize, std::vector<char> &out)
{
    std::vector<long long> nb(NTask); long long nloc = nitems;
    MPI_Gather(&nloc, 1, MPI_LONG_LONG, nb.data(), 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    std::vector<int> cnt(NTask), dsp(NTask); int bad = 0;
    if(ThisTask == 0)
    {
        long long tot = 0;
        for(int t = 0; t < NTask; t++) {cnt[t] = (int)nb[t]; dsp[t] = (int)tot; tot += nb[t];}
        if(tot > INT_MAX) {bad = 1;} else {out.resize((size_t)(tot > 0 ? tot : 1) * itemsize);}
    }
    MPI_Bcast(&bad, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(bad) {if(ThisTask == 0) {printf("SUBFIND_HBT: more than 2^31 items (group members in total) for task 0\n");} endrun(1192);}
    MPI_Datatype item; MPI_Type_contiguous((int)itemsize, MPI_BYTE, &item); MPI_Type_commit(&item);
    MPI_Gatherv((void *)local, (int)nitems, item, ThisTask == 0 ? out.data() : NULL, cnt.data(), dsp.data(), item, 0, MPI_COMM_WORLD);
    MPI_Type_free(&item);
}

static void hbt_sf_wr(hid_t g, const char *name, hid_t type, const void *data, hsize_t n, hsize_t ncol)
{
    hsize_t dims[2] = {n, ncol};
    const hid_t space = H5Screate_simple(ncol > 1 ? 2 : 1, dims, NULL), ds = H5Dcreate2(g, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if(space < 0 || ds < 0 || (n > 0 && H5Dwrite(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0)) {printf("SUBFIND_HBT: cannot write dataset %s\n", name); endrun(1193);}
    H5Dclose(ds); H5Sclose(space);
}
static void hbt_sf_attr(hid_t g, const char *name, hid_t type, const void *v)
{
    const hid_t space = H5Screate(H5S_SCALAR), at = H5Acreate2(g, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(at, type, v); H5Aclose(at); H5Sclose(space);
}
/* reads a whole dataset group/name with ncol columns if it exists; returns the number of rows, -1 if absent (stops if required) */
template <typename T> static long long hbt_sf_rd(hid_t file, const char *group, const char *dset, hid_t type, std::vector<T> &out, hsize_t ncol, int required)
{
    char name[300]; snprintf(name, 300, "%s/%s", group, dset);
    if(H5Lexists(file, group, H5P_DEFAULT) <= 0 || H5Lexists(file, name, H5P_DEFAULT) <= 0)
    {
        if(required) {printf("SUBFIND_HBT: previous catalogue has no dataset %s\n", name); endrun(1194);}
        return -1;
    }
    const hid_t ds = H5Dopen2(file, name, H5P_DEFAULT), space = H5Dget_space(ds); hsize_t dims[2] = {0, 1};
    const int rank = H5Sget_simple_extent_dims(space, dims, NULL);
    if(rank != (ncol > 1 ? 2 : 1) || (ncol > 1 && dims[1] != ncol)) {printf("SUBFIND_HBT: dataset %s does not have %d columns\n", name, (int)ncol); endrun(1194);}
    out.resize((size_t)(dims[0] * ncol) + 1);
    if(dims[0] > 0 && H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) < 0) {printf("SUBFIND_HBT: cannot read dataset %s\n", name); endrun(1194);}
    H5Sclose(space); H5Dclose(ds);
    return (long long)dims[0];
}

/* two ranks in one table column: rank over the type mask (low 32 bits) and over all members (high 32 bits), each + 1, 0 = none */
static inline long long hbt_sf_pack_ranks(long long mask_rank, long long all_rank) {return ((all_rank < 0 ? 0 : all_rank + 1) << 32) | (mask_rank < 0 ? 0 : mask_rank + 1);}
static inline long long hbt_sf_mask_rank(long long packed) {return (packed & 0xffffffffLL) - 1;}
static inline long long hbt_sf_all_rank(long long packed) {return (packed >> 32) - 1;}

/* History table from a catalogue in our layout: every member key of every group with its subhalo number (HBT_NONE
   for members bound to no subhalo: they stop the lineage walk) and ranks (hbt_sf_pack_ranks); sublen = SubhaloLen. Returns the number of
   subhaloes, 0 if the catalogue holds none (then the table is empty). */
static long long hbt_sf_read_previous(const char *fname, double time_now, std::vector<hbt_key_t> &tk, std::vector<long long> &tsub, std::vector<long long> &trank, std::vector<long long> &sublen)
{
    tk.clear(); tsub.clear(); trank.clear(); sublen.clear();
    const hid_t file = H5Fopen(fname, H5F_ACC_RDONLY, H5P_DEFAULT);
    if(file < 0) {printf("SUBFIND_HBT: cannot open %s\n", fname); endrun(1195);}
    /* a catalogue that is not earlier than now (e.g. left from another run) is not a previous catalogue */
    if(H5Lexists(file, "/Header", H5P_DEFAULT) > 0 && H5Aexists_by_name(file, "/Header", "Time", H5P_DEFAULT) > 0)
    {
        double tprev = 0; const hid_t hd = H5Gopen2(file, "/Header", H5P_DEFAULT), at = H5Aopen(hd, "Time", H5P_DEFAULT);
        H5Aread(at, H5T_NATIVE_DOUBLE, &tprev); H5Aclose(at); H5Gclose(hd);
        if(!(tprev < time_now)) {H5Fclose(file); return 0;}
    }
    std::vector<long long> slt, sot, glt, got; std::vector<long long> slen;
    const long long nsub = hbt_sf_rd(file, "/Subhalo", "SubhaloLenType", H5T_NATIVE_LLONG, slt, 6, 0), ng = hbt_sf_rd(file, "/Group", "GroupLenType", H5T_NATIVE_LLONG, glt, 6, 0);
    if(nsub <= 0 || ng <= 0) {H5Fclose(file); return 0;}
    const long long n1 = hbt_sf_rd(file, "/Subhalo", "SubhaloOffsetType", H5T_NATIVE_LLONG, sot, 6, 1), n2 = hbt_sf_rd(file, "/Group", "GroupOffsetType", H5T_NATIVE_LLONG, got, 6, 1);
    const long long n3 = hbt_sf_rd(file, "/Subhalo", "SubhaloLen", H5T_NATIVE_LLONG, slen, 1, 1);
    if(n1 != nsub || n3 != nsub || n2 != ng) {printf("SUBFIND_HBT: %s: inconsistent numbers of rows\n", fname); endrun(1195);}
    sublen.assign(slen.begin(), slen.begin() + nsub);
    for(int t = 0; t < 6; t++)
    {
        char grp[64]; std::vector<unsigned long long> id, ch; std::vector<long long> rk;
        snprintf(grp, 64, "/IDs/PartType%d", t);
        const long long n = hbt_sf_rd(file, grp, "ParticleIDs", H5T_NATIVE_ULLONG, id, 1, 0);
        if(n <= 0) {continue;}
        if(hbt_sf_rd(file, grp, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, ch, 1, 1) != n) {printf("SUBFIND_HBT: %s: key lists of type %d differ in length\n", fname, t); endrun(1195);}
        const long long nr = hbt_sf_rd(file, grp, "SubhaloRank", H5T_NATIVE_LLONG, rk, 1, 0);
        std::vector<long long> rka; const long long nra = hbt_sf_rd(file, grp, "SubhaloRankAll", H5T_NATIVE_LLONG, rka, 1, 0);
        std::vector<long long> sub((size_t)n, HBT_NONE), rank((size_t)n, HBT_NONE); std::vector<char> ingroup((size_t)n, 0);
        for(long long g = 0; g < ng; g++) {if(got[6 * g + t] < 0 || glt[6 * g + t] < 0 || got[6 * g + t] + glt[6 * g + t] > n) {printf("SUBFIND_HBT: %s: group range outside the key list of type %d\n", fname, t); endrun(1195);}}
        for(long long s = 0; s < nsub; s++) {if(sot[6 * s + t] < 0 || slt[6 * s + t] < 0 || sot[6 * s + t] + slt[6 * s + t] > n) {printf("SUBFIND_HBT: %s: subhalo range outside the key list of type %d\n", fname, t); endrun(1195);}}
        for(long long g = 0; g < ng; g++) {for(long long j = got[6 * g + t]; j < got[6 * g + t] + glt[6 * g + t]; j++) {ingroup[j] = 1;}}
        for(long long s = 0; s < nsub; s++) {for(long long j = sot[6 * s + t]; j < sot[6 * s + t] + slt[6 * s + t]; j++) {sub[j] = s; rank[j] = hbt_sf_pack_ranks((nr == n) ? rk[j] : ((((SUBFIND_HBT_RANK_TYPES) >> t) & 1) ? j - sot[6 * s + t] : HBT_NONE), (nra == n) ? rka[j] : j - sot[6 * s + t]);}}
        /* without rank datasets (seed from another code): the position within the type, for the types of the rank mask only; the all-member rank is then per type too */
        for(long long j = 0; j < n; j++) {if(ingroup[j]) {tk.push_back(hbt_key_make(id[j], ch[j])); tsub.push_back(sub[j]); trank.push_back(rank[j]);}}
    }
    H5Fclose(file);
    std::vector<long> work(tk.size() + 1);
    const long ndup = hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data());
    if(ndup != 0) {printf("SUBFIND_HBT: %ld member keys occur twice in %s\n", ndup, fname); endrun(1196);}
    return nsub;
}

/* number -> time of the catalogues listed in OutputDir/hbt_catalogues.txt (task 0) */
static void hbt_sf_read_index(std::vector<std::pair<int, double> > &list)
{
    list.clear(); char name[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(name, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/hbt_catalogues.txt", All.OutputDir);
    FILE *fd = fopen(name, "r"); if(!fd) {return;}
    int k; double t;
    while(fscanf(fd, "%d %lg", &k, &t) == 2)
    {
        size_t i = 0; while(i < list.size() && list[i].first != k) {i++;}
        if(i < list.size()) {list[i].second = t;} else {list.push_back(std::make_pair(k, t));}
    }
    fclose(fd);
}

void hbt_register_catalogue(int num)
{
    char name[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(name, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/hbt_catalogues.txt", All.OutputDir);
    FILE *fd = fopen(name, "a"); if(!fd) {printf("SUBFIND_HBT: WARNING: cannot write %s\n", name); return;}
    fprintf(fd, "%d %.17g\n", num, All.Time); fclose(fd);
}

std::vector<int> hbt_previous_catalogues(int num)
{
    return hbt_previous_catalogues_at(All.OutputDir, num, All.Time);
}

/* the catalogue-only outputs earlier than now keep their numbers; the next one follows them (also after a restart from an earlier time) */
int hbt_next_catalogue_only_number(double scheduled)
{
    int n = HBT_CATALOGUE_ONLY_FIRST;
    if(All.SnapshotFileCount >= HBT_CATALOGUE_ONLY_FIRST)
    {if(ThisTask == 0) {printf("SUBFIND_HBT: snapshot numbers reach %d, where the catalogue-only outputs of TimeBetOnTheFlySubfind start; switch the cadence off\n", HBT_CATALOGUE_ONLY_FIRST);} endrun(1233);}
    if(ThisTask == 0)
    {
        std::vector<std::pair<int, double> > list; hbt_sf_read_index(list);
        for(const auto &e : list) {if(e.first >= HBT_CATALOGUE_ONLY_FIRST && e.second < All.Time && e.first + 1 > n) {n = e.first + 1;}}
        for(const auto &e : list) {if(e.second >= scheduled * (1. - 1e-12) && e.second <= All.Time) {n = -1;}}
        if(All.Ti_nextoutput >= 0)   /* a snapshot (with its catalogue) due at the scheduled time but written later in this step (STL-507, D38): the accumulated schedule differs from the output time by rounding */
        {
            const double tn = All.ComovingIntegrationOn ? All.TimeBegin * exp(All.Ti_nextoutput * All.Timebase_interval) : All.TimeBegin + All.Ti_nextoutput * All.Timebase_interval;
            const double tol = 1e-9 * (All.ComovingIntegrationOn ? scheduled * (All.TimeBetOnTheFlySubfind - 1.) : All.TimeBetOnTheFlySubfind);
            if(fabs(tn - scheduled) <= tol) {n = -1;}
        }
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return n;
}

/* collective: 0 if a KETJU chain member or a RUMI++ star is part-way through its step. It then sits on the chord of that step (drift velocity =
   displacement / step, ketju_set_final_velocities, rumi_finish_drift), and its state at this time is kept for snapshot times only
   (ketju_swap_output_velocities, rumi_swap_output_state): a catalogue-only output waits for the next synchronisation point without such a star */
int hbt_stars_on_true_state(void)
{
    int loc = 1, all = 1;
#if defined(KETJU_REGULARIZATION) || defined(STARS_INTEGRATED_BY_RUMI)
    for(int i = 0; i < NumPart && loc; i++)
    {
#ifdef KETJU_REGULARIZATION
        if(P[i].KetjuIntegrated && P[i].Mass > 0 && !TimeBinActive[P[i].TimeBin]) {loc = 0;}   /* a member on an active bin got its MSTAR velocity back after the drift */
#endif
#ifdef STARS_INTEGRATED_BY_RUMI
        if(P[i].Type == 4 && P[i].RumiIntegrated) {loc = 0;}   /* the flag is cleared where the star's step ends */
#endif
    }
    MPI_Allreduce(&loc, &all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    return all;
}

/* Spherical-overdensity masses (collective): for every group position gpos (3 per group, valid on task 0; sent to all) the radius at
   which the mean density of ALL particles inside equals rho[d] (comoving; <= 0: not computed), and the mass inside it. Every task
   builds a tree of its particles; the radii of all groups are searched together: masses of all tasks are added, then every task takes
   the same search step (hbt_so_core.h: GADGET-4's bisection and final rules). guess: group mass for GADGET-4's first bracket, 0 = not
   computed (GADGET-4: a group without subhalo); mfloor: 5 mean particle masses of the group (task 0). Results on task 0: som, sor[nd * g + d]. */
static void hbt_sf_overdensity(long long ng, std::vector<double> &gpos, std::vector<double> &guess, std::vector<double> &mfloor, const double *rho, int nd, double box, std::vector<double> &som, std::vector<double> &sor, long long *nrounds)
{
    *nrounds = 0; som.assign((size_t)(nd * ng) + 1, 0.); sor.assign((size_t)(nd * ng) + 1, 0.);
    if(ng <= 0 || 3 * ng > INT_MAX / 2) {return;}
    gpos.resize(3 * (size_t)ng + 3); guess.resize((size_t)ng + 1); mfloor.resize((size_t)ng + 1);
    MPI_Bcast(gpos.data(), (int)(3 * ng), MPI_DOUBLE, 0, MPI_COMM_WORLD); MPI_Bcast(guess.data(), (int)ng, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(mfloor.data(), (int)ng, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    hbt_tree_storage T;
    {
        const size_t n = (size_t)NumPart; std::vector<double> x(3 * n + 3), m(n + 1), zero(n + 1, 0.); std::vector<long> idx(n + 1);
        /* masses as multiples of a power-of-two unit with the whole box below 2^51 units: every partial sum is exact, so the
           masses and radii do not depend on the order of the sums, i.e. on the number of tasks (largest error per particle 2^-52 of the box mass) */
        double mmax = 0, mmax_all = 0; long long nloc = (long long)n, nall = 0;
        for(size_t i = 0; i < n; i++) {if(P[i].Mass > mmax) {mmax = P[i].Mass;}}
        MPI_Allreduce(&mmax, &mmax_all, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD); MPI_Allreduce(&nloc, &nall, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        const double unit = (mmax_all > 0 && nall > 0) ? ldexp(1., (int)ceil(log2(mmax_all * (double)nall)) - 51) : 1.;
        for(size_t i = 0; i < n; i++)
        {
            for(int k = 0; k < 3; k++) {double y = P[i].Pos[k]; if(box > 0) {y -= box * floor(y / box); if(y >= box) {y = 0;}} x[3 * i + k] = y;}
            m[i] = unit * nearbyint(P[i].Mass / unit); idx[i] = (long)i;
        }
        hbt_particles q; q.pos = x.data(); q.vel = x.data(); q.mass = m.data(); q.h = zero.data(); q.utherm = zero.data();
        T.build(q, 0., idx.data(), (long)n, 8);
    }
    const hbt_tree_view tv = T.view();
    const double rmax = (box > 0) ? 0.49 * box : 1e30, h0 = All.Hubble_H0_CodeUnits;
    std::vector<hbt_so_state> st((size_t)(nd * ng)); std::vector<double> mloc((size_t)(nd * ng)), mtot((size_t)(nd * ng));
    for(long long g = 0; g < ng; g++) {for(int d = 0; d < nd; d++)
    {
        const double rg = (rho[d] > 0 && guess[g] > 0 && h0 > 0) ? cbrt(All.G * guess[g] / (100. * h0 * h0)) : 0;   /* GADGET-4: comoving, with H0 */
        st[nd * g + d] = hbt_so_start(rg, rmax);
    }}
    for(long long active = 1; active > 0;)
    {
        for(size_t i = 0; i < st.size(); i++) {mloc[i] = (st[i].phase == 0) ? hbt_so_mass_within(tv, gpos.data() + 3 * (i / nd), st[i].r, box) : 0;}
        MPI_Allreduce(mloc.data(), mtot.data(), (int)st.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        active = 0;
        for(size_t i = 0; i < st.size(); i++) {active += hbt_so_bisect_step(&st[i], mtot[i], rho[i % nd]);}
        (*nrounds)++;
    }
    long long nunconv = 0;
    for(size_t i = 0; i < st.size(); i++) {hbt_so_result(&st[i], rho[i % nd], mfloor[i / nd], &som[i], &sor[i]); nunconv += (st[i].phase == 3 && guess[i / nd] > 0);}
    if(ThisTask == 0 && nunconv > 0) {printf("SUBFIND_HBT: WARNING: %lld spherical-overdensity searches did not converge in 10000 steps and are written as 0 (GADGET-4 stops the run)\n", nunconv);}
}

void hbt_subfind(int num, group_properties *Grp, int ngroups, hbt_member_t *mem, long nmem, const void *stars, long nstars)
{
    const double t0 = my_second();
    if(All.DesLinkNgb > FOF_GROUP_MIN_SIZE || All.DesLinkNgb < 1)
    {
        if(ThisTask == 0) {printf("SUBFIND_HBT: DesLinkNgb = %d must be between 1 and the minimum group length %d\n", All.DesLinkNgb, (int)FOF_GROUP_MIN_SIZE);}
        endrun(1197);
    }
#if defined(SELFGRAVITY_OFF)
#error "SUBFIND_HBT needs self-gravity"
#endif
#if defined(BOX_LONG_X) || defined(BOX_LONG_Y) || defined(BOX_LONG_Z) || defined(BOX_SHEARING) || defined(BOX_REFLECT_X) || defined(BOX_REFLECT_Y) || defined(BOX_REFLECT_Z)
#error "SUBFIND_HBT handles open boxes and cubic periodic boxes only"
#endif
#ifdef BOX_PERIODIC
    const double box = All.BoxSize;
#else
    const double box = 0;
#endif
    parallel_sort(mem, nmem, sizeof(hbt_member_t), hbt_sf_member_cmp);   /* global (group, type, key) order: task order = group order */
    std::vector<char> gmem, gsfr; std::vector<float> sfr(ngroups > 0 ? ngroups : 1, 0.f);
#ifdef GALSF
    for(int g = 0; g < ngroups; g++) {sfr[g] = (float)Grp[g].Sfr;}
#endif
    hbt_sf_gather(mem, nmem, sizeof(hbt_member_t), gmem);
    hbt_sf_gather(sfr.data(), ngroups, sizeof(float), gsfr);
#ifdef SUBCLUSTER
    std::vector<char> gstars; hbt_sf_gather(stars, nstars, sizeof(hbt_star_t), gstars);
#else
    (void)stars; (void)nstars;
#endif
    long long ngtot = 0, nloc = ngroups;
    MPI_Allreduce(&nloc, &ngtot, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    /* parameters of the kernels (all tasks) */
    hbt_unbind_params up = hbt_unbind_params_default();
    up.G = All.G; up.box = box;
    if(All.ComovingIntegrationOn) {up.fac_vel_to_phys = 1. / All.Time; up.fac_hubbleflow = hubble_function(All.Time); up.fac_comov_to_phys = All.Time;}
    hbt_group_params gp = hbt_group_params_default(); gp.min_len = All.DesLinkNgb;
#ifdef SUBFIND_HBT_BACKGROUND_BY_LENGTH
    gp.background_by_prevlen = 0;
#endif
    hbt_tree_params tp = hbt_tree_params_default(); tp.theta = SUBFIND_HBT_TREE_THETA;
    const hbt_gizmo_pair_potential phi{};
    hbt_history_params hp = hbt_history_params_default();
#ifdef SUBFIND_HBT_NO_LINEAGE
    hp.lineage = 0;
#endif
#ifdef SUBFIND_HBT_NO_TREE_FALLBACK
    hp.fallback = 0;
#endif

    /* task 0: members in global order, previous subhalo of every member, target task of every group */
    const hbt_member_t *M = (const hbt_member_t *)gmem.data(); const float *SFR = (const float *)gsfr.data();
    long long nm = 0, nprev = 0, nlarge = 0; int prevnum = -1; char fname[DEFAULT_PATH_BUFFERSIZE_TOUSE];
    std::vector<double> pos, vel, mass; std::vector<int> type; std::vector<long long> gfirst;
    long long n_exact = 0, n_lineage = 0, n_unbound = 0, n_stopped = 0, n_new = 0;
    struct xmem {double pos[3], vel[3], mass, h, u; long long psub, psize; int type, grnr;};   /* what the processing task needs of a member */
    std::vector<xmem> sendbuf; std::vector<int> target, cnt(NTask, 0), dsp(NTask, 0);
    std::vector<hbt_key_t> tk; std::vector<long long> tsub, trank, sublen; std::vector<long> pidxv;   /* previous catalogue's table; table entry of every member with a previous subhalo (task 0) */
    if(ThisTask == 0)
    {
        nm = (ngtot > 0) ? (long long)(gmem.size() / sizeof(hbt_member_t)) : 0;
        /* gfirst[g] = first member of group g (0-based; group numbers in the members are 1-based) */
        pos.resize(3 * (size_t)nm + 3); vel.resize(3 * (size_t)nm + 3); mass.resize((size_t)nm + 1); type.resize((size_t)nm + 1); gfirst.assign((size_t)ngtot + 2, 0);
        for(long long i = 0; i < nm; i++)
        {
            for(int k = 0; k < 3; k++) {pos[3 * i + k] = M[i].Pos[k]; vel[3 * i + k] = M[i].Vel[k];}
            mass[i] = M[i].Mass; type[i] = M[i].Type;
            if(M[i].GrNr < 1 || M[i].GrNr > ngtot || (i > 0 && M[i].GrNr < M[i - 1].GrNr) || M[i].Type < 0 || M[i].Type > 5) {printf("SUBFIND_HBT: members not in group order\n"); endrun(1198);}
            gfirst[M[i].GrNr]++;   /* count of group g = GrNr - 1 in slot g + 1 */
        }
        for(long long g = 0; g < ngtot; g++) {gfirst[g + 1] += gfirst[g];}   /* exclusive prefix sums: gfirst[0] = 0, gfirst[ngtot] = nm */

        /* previous catalogue: the nearest earlier one that has subhaloes (a FOF-only or a later-time file is passed over) */
        for(int k : hbt_previous_catalogues(num))
        {
            if(prevnum >= 0) {break;}
            snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/fof_subhalo_tab_%03d.hdf5", All.OutputDir, k, k);
            FILE *fd = fopen(fname, "r"); if(!fd) {continue;}
            fclose(fd);
            nprev = hbt_sf_read_previous(fname, All.Time, tk, tsub, trank, sublen);
            if(nprev > 0) {prevnum = k;}
        }
        /* every member is one of: previous subhalo by its own key / through an ancestor; itself unbound in a previous group; ancestor unbound
           in a previous group; not in the previous groups (new, or it or its ancestors were outside all groups) */
        std::vector<long long> psub((size_t)nm + 1, HBT_NONE), psize((size_t)nm + 1, 0); pidxv.assign((size_t)nm + 1, -1);
        for(long long i = 0; i < nm; i++)
        {
            int exact = 0; const long idx = (nprev > 0) ? hbt_history_lookup(tk.data(), (long)tk.size(), hbt_key_make((uint64_t)M[i].ID, (uint64_t)M[i].Child), hp.lineage, &exact) : -1;
            if(idx < 0) {n_new++; continue;}
            if(tsub[idx] == HBT_NONE) {if(exact) {n_unbound++;} else {n_stopped++;} continue;}
            psub[i] = tsub[idx]; psize[i] = sublen[tsub[idx]]; pidxv[i] = idx; if(exact) {n_exact++;} else {n_lineage++;}
        }
        /* every group goes whole to one task: largest first, each to the task with the least work so far (work ~ n log n);
           a group above SUBFIND_HBT_LARGE_GROUP_FACTOR x particles / tasks is "large" (GADGET-4's criterion, subfind.cc GroupSizeThresholdFactor;
           counted here; it is unbound by the same routine) */
        target.assign((size_t)ngtot + 1, 0);
        std::vector<long long> order((size_t)ngtot);
        for(long long g = 0; g < ngtot; g++) {order[g] = g;}
        std::sort(order.begin(), order.end(), [&gfirst](long long a, long long b) {const long long la = gfirst[a + 1] - gfirst[a], lb = gfirst[b + 1] - gfirst[b]; return (la != lb) ? (la > lb) : (a < b);});
        std::vector<std::pair<double, int> > heap(NTask);
        for(int t = 0; t < NTask; t++) {heap[t] = std::make_pair(0., t);}
        auto worse = [](const std::pair<double, int> &a, const std::pair<double, int> &b) {return (a.first != b.first) ? (a.first > b.first) : (a.second > b.second);};
        std::make_heap(heap.begin(), heap.end(), worse);
        const double large = (SUBFIND_HBT_LARGE_GROUP_FACTOR) * (double)All.TotNumPart / NTask;
        for(long long j = 0; j < ngtot; j++)
        {
            const long long g = order[j]; const double len = (double)(gfirst[g + 1] - gfirst[g]);
            if(len > large) {nlarge++;}
            std::pop_heap(heap.begin(), heap.end(), worse); std::pair<double, int> &b = heap.back();
            target[g] = b.second; b.first += len * log2(len + 2.); cnt[b.second] += (int)len;
            std::push_heap(heap.begin(), heap.end(), worse);
        }
        long long run = 0; for(int t = 0; t < NTask; t++) {dsp[t] = (int)run; run += cnt[t];}
        std::vector<int> cur(dsp); sendbuf.resize((size_t)nm + 1);
        for(long long g = 0; g < ngtot; g++)   /* each task receives its groups in increasing group number */
        {
            for(long long i = gfirst[g]; i < gfirst[g + 1]; i++)
            {
                xmem &x = sendbuf[cur[target[g]]++];
                for(int k = 0; k < 3; k++) {x.pos[k] = M[i].Pos[k]; x.vel[k] = M[i].Vel[k];}
                x.mass = M[i].Mass; x.h = M[i].H; x.u = M[i].U; x.psub = psub[i]; x.psize = psize[i]; x.type = M[i].Type; x.grnr = M[i].GrNr;
            }
        }
    }
    int mycnt = 0;
    MPI_Scatter(cnt.data(), 1, MPI_INT, &mycnt, 1, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<xmem> my((size_t)mycnt + 1);
    MPI_Datatype xtype; MPI_Type_contiguous((int)sizeof(xmem), MPI_BYTE, &xtype); MPI_Type_commit(&xtype);
    MPI_Scatterv(sendbuf.data(), cnt.data(), dsp.data(), xtype, my.data(), mycnt, xtype, 0, MPI_COMM_WORLD);
    MPI_Type_free(&xtype);
    std::vector<xmem>().swap(sendbuf);
    const double t1 = my_second();

    /* every task: its groups, one after the other */
    struct subrow {long long group, rank, prev; int from_pool; hbt_subhalo_props p; unsigned long long mbid, mbchild; long long off[6];};
    std::vector<subrow> mysubs; std::vector<long long> myord((size_t)mycnt + 1), myrank((size_t)mycnt + 1, HBT_NONE);   /* per member in the group's output order: list position, rank over the type mask */
    long long cnts[5] = {0, 0, 0, 0, 0};   /* candidates, too short, dissolved, failed unbindings, bound members */
    {
        std::vector<double> lp(3 * (size_t)mycnt + 3), lv(3 * (size_t)mycnt + 3), lm((size_t)mycnt + 1), lh((size_t)mycnt + 1), lu((size_t)mycnt + 1); std::vector<int> lt((size_t)mycnt + 1);
        std::vector<long long> lps((size_t)mycnt + 1), lpz((size_t)mycnt + 1);
        for(int i = 0; i < mycnt; i++)
        {
            for(int k = 0; k < 3; k++) {lp[3 * i + k] = my[i].pos[k]; lv[3 * i + k] = my[i].vel[k];}
            lm[i] = my[i].mass; lh[i] = my[i].h; lu[i] = my[i].u; lt[i] = my[i].type; lps[i] = my[i].psub; lpz[i] = my[i].psize;
        }
        std::vector<long> idx;
        /* large groups (STL-541, STL-548): more members than SUBFIND_HBT_LARGE_GROUP_FACTOR x particles / tasks, processed after the others
           by all tasks together (hbt_collective_mpi.h: the task holding the group runs it, the others serve; bitwise the one-task result);
           SUBFIND_HBT_ONE_TASK_PER_GROUP keeps every group on its own task */
        const double large = (SUBFIND_HBT_LARGE_GROUP_FACTOR) * (double)All.TotNumPart / NTask;
        hbt_coll_params cpar; cpar.up = up; cpar.gp = gp; cpar.tp = tp; cpar.coll_min = (long)large;
        /* one group: members [f, f + n) of this task's arrays; collective: with the other tasks serving */
        auto process = [&](long f, long n, long long grnr, bool collective, MPI_Comm ccomm)
        {
            if((long)idx.size() < n) {const long o = (long)idx.size(); idx.resize(n); for(long i = o; i < n; i++) {idx[i] = i;}}
            hbt_particles q; q.pos = lp.data() + 3 * f; q.vel = lv.data() + 3 * f; q.mass = lm.data() + f; q.h = lh.data() + f; q.utherm = lu.data() + f;
            hbt_unbind_params upg = up;
#ifdef SUBFIND_HBT_PRINT_PROGRESS
            upg.progress_seconds = 60; upg.progress_min_len = 100000;
            if(n >= 100000) {printf("SUBFIND_HBT progress: task %d starts group %lld with %ld members%s\n", ThisTask, grnr, n, collective ? " (collective)" : ""); fflush(stdout);}
#endif
            hbt_group_result r; hbt_group_runner runner;
            if(collective) {hbt_coll_params cp = cpar; cp.up = upg; runner = hbt_coll_owner(ccomm, cp, phi, q);}
            hbt_process_group(gp, upg, tp, q, idx.data(), n, lps.data() + f, lpz.data() + f, phi, n, r, collective ? &runner : nullptr);
            cnts[0] += r.ncand; cnts[1] += r.ncand_short; cnts[2] += r.ncand_lost; cnts[3] += r.nfail;
            for(long s = 0; s < r.nsub(); s++)
            {
                subrow row; memset(&row, 0, sizeof(row)); row.group = grnr - 1; row.rank = s; row.prev = r.prev_nr[s]; row.from_pool = r.from_pool[s];
                hbt_subhalo_properties(up, q, idx.data(), lt.data() + f, r.order.data() + r.first[s], r.len[s], r.pot.data(), r.energy.data(), row.p);
                long long rk = 0;
                for(long j = r.first[s]; j < r.first[s] + r.len[s]; j++) {if((1 << lt[f + r.order[j]]) & (SUBFIND_HBT_RANK_TYPES)) {myrank[f + j] = rk++;}}
                cnts[4] += r.len[s]; mysubs.push_back(row);
            }
            for(long j = 0; j < n; j++) {myord[f + j] = r.order[j];}
        };
        std::vector<long long> lgr;   /* group numbers (1-based) of the large groups, in increasing order */
#ifndef SUBFIND_HBT_ONE_TASK_PER_GROUP
        if(NTask > 1)
        {
            long long nl = 0;
            if(ThisTask == 0)
            {
                for(long long g = 0; g < ngtot; g++) {if((double)(gfirst[g + 1] - gfirst[g]) > large) {lgr.push_back(g + 1);}}
                nl = (long long)lgr.size();
            }
            MPI_Bcast(&nl, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD); lgr.resize(nl);
            if(nl > 0) {MPI_Bcast(lgr.data(), (int)nl, MPI_LONG_LONG, 0, MPI_COMM_WORLD);}
        }
#endif
        auto is_large = [&lgr](long long g) {return std::binary_search(lgr.begin(), lgr.end(), g);};
        std::vector<std::pair<long, long> > mylarge;   /* this task's large groups: first member, length */
        for(long f = 0; f < mycnt;)
        {
            long e = f; while(e < mycnt && my[e].grnr == my[f].grnr) {e++;}
            if(is_large(my[f].grnr)) {mylarge.push_back(std::make_pair(f, e - f));}
            else {process(f, e - f, my[f].grnr, false, MPI_COMM_NULL);}
            f = e;
        }
        size_t k = 0; MPI_Comm node = MPI_COMM_NULL;
        if(!lgr.empty()) {MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, ThisTask, MPI_INFO_NULL, &node);}
        for(long long g : lgr)
        {
            /* owner: the task holding the group */
            long long info[3] = {-1, 0, 0};   /* owner, first member there, length */
            if(k < mylarge.size() && my[mylarge[k].first].grnr == g) {info[0] = ThisTask; info[1] = mylarge[k].first; info[2] = mylarge[k].second;}
            long long inf[3]; MPI_Allreduce(info, inf, 3, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
            const int own = (int)inf[0];
            /* the tasks whose node memory holds the replicated set (owner always): bitwise the same result for any number of them */
            const bool part = hbt_coll_takes_part(inf[2], own, node);
            MPI_Comm sub; MPI_Comm_split(MPI_COMM_WORLD, part ? 0 : MPI_UNDEFINED, ThisTask, &sub);
            if(!part) {continue;}
            int srank, ssize, sown, mine = -1; MPI_Comm_rank(sub, &srank); MPI_Comm_size(sub, &ssize);
            if(own == ThisTask) {mine = srank;}
            MPI_Allreduce(&mine, &sown, 1, MPI_INT, MPI_MAX, sub);
            if(own == ThisTask)
            {
                printf("SUBFIND_HBT: large group %lld with %lld members on %d of %d tasks\n", g, inf[2], ssize, NTask); fflush(stdout);
                k++; process((long)inf[1], (long)inf[2], g, ssize > 1, sub);
            }
            else {hbt_coll_serve(sub, sown, cpar, phi);}
            MPI_Comm_free(&sub);
        }
        if(node != MPI_COMM_NULL) {MPI_Comm_free(&node);}
    }
    const double t2 = my_second();
#ifdef SUBFIND_HBT_PRINT_PROGRESS
    {   /* peak resident memory of every task so far (VmHWM) */
        long long kb = 0; char line[256]; FILE *fs = fopen("/proc/self/status", "r");
        if(fs) {while(fgets(line, sizeof(line), fs)) {if(!strncmp(line, "VmHWM:", 6)) {kb = atoll(line + 6);}} fclose(fs);}
        struct {double v; int r;} mine = {(double)kb, ThisTask}, mx; double sum = 0, v = (double)kb;
        MPI_Reduce(&mine, &mx, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD); MPI_Reduce(&v, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if(ThisTask == 0) {printf("SUBFIND_HBT progress: peak resident memory after the unbinding: largest %.2f GB (task %d), sum over tasks %.1f GB\n", mx.v / 1048576., mx.r, sum / 1048576.); fflush(stdout);}
    }
#endif
    /* results to task 0 */
    std::vector<long long> allord, allrank; std::vector<char> gsubs; long long tot[5] = {0, 0, 0, 0, 0}; double tmine = timediff(t1, t2), tmaxall = 0, tsumall = 0;
    if(ThisTask == 0) {allord.resize((size_t)nm + 1); allrank.resize((size_t)nm + 1);}
    MPI_Gatherv(myord.data(), mycnt, MPI_LONG_LONG, allord.data(), cnt.data(), dsp.data(), MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Gatherv(myrank.data(), mycnt, MPI_LONG_LONG, allrank.data(), cnt.data(), dsp.data(), MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    hbt_sf_gather(mysubs.data(), (long)mysubs.size(), sizeof(subrow), gsubs);
    MPI_Reduce(cnts, tot, 5, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&tmine, &tmaxall, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD); MPI_Reduce(&tmine, &tsumall, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* task 0: results back into global member order (each task's block holds its groups in increasing group number) */
    const long long ncand = tot[0], nshort = tot[1], nlost = tot[2], nfail = tot[3], nbound = tot[4];
    std::vector<long long> outorder((size_t)nm + 1), outrank((size_t)nm + 1, HBT_NONE);
    if(ThisTask == 0)
    {
        std::vector<long long> cur(NTask); for(int t = 0; t < NTask; t++) {cur[t] = dsp[t];}
        for(long long g = 0; g < ngtot; g++)
        {
            const long long f = gfirst[g], n = gfirst[g + 1] - f; long long &c = cur[target[g]];
            for(long long j = 0; j < n; j++) {outorder[f + j] = f + allord[c + j]; outrank[f + j] = allrank[c + j];}
            c += n;
        }
    }
    std::vector<subrow> subs; std::vector<long long> gfirstsub((size_t)ngtot + 1, -1), gnsub((size_t)ngtot + 1, 0);
    if(ThisTask == 0)
    {
        const long long nsall = (nbound > 0) ? (long long)(gsubs.size() / sizeof(subrow)) : 0;
        const subrow *S = (const subrow *)gsubs.data();
        subs.assign(S, S + nsall);
        std::sort(subs.begin(), subs.end(), [](const subrow &a, const subrow &b) {return (a.group != b.group) ? (a.group < b.group) : (a.rank < b.rank);});
        for(size_t s = 0; s < subs.size(); s++)
        {
            const long long g = subs[s].group; if(gnsub[g]++ == 0) {gfirstsub[g] = (long long)s;}
            const long long f = gfirst[g];
            subs[s].mbid = (unsigned long long)M[f + subs[s].p.mostbound].ID; subs[s].mbchild = (unsigned long long)M[f + subs[s].p.mostbound].Child;
        }
    }
    /* task 0: group properties in double from the members; GroupVel is the mean internal velocity, as GADGET-4 writes it (fof/fof.cc: no conversion) */
    const size_t ng = (size_t)ngtot;
    std::vector<long long> len(ng + 1), first(ng + 1), nsubs(ng + 1); std::vector<double> gm(ng + 1), gmt(6 * ng + 6, 0.), cm(3 * ng + 3), gv(3 * ng + 3), gpos(3 * ng + 3); std::vector<float> gs(ng + 1);
    if(ThisTask == 0)
    {
        for(size_t g = 0; g < ng; g++)
        {
            const long long f = gfirst[g], e = gfirst[g + 1]; double m = 0, sx[3] = {0, 0, 0}, sv[3] = {0, 0, 0};
            for(long long i = f; i < e; i++)
            {
                m += mass[i]; gmt[6 * g + type[i]] += mass[i];
                for(int k = 0; k < 3; k++) {sx[k] += mass[i] * hbt_nearest(pos[3 * i + k] - pos[3 * f + k], box); sv[k] += mass[i] * vel[3 * i + k];}
            }
            len[g] = e - f; first[g] = gfirstsub[g]; nsubs[g] = gnsub[g]; gm[g] = m; gs[g] = SFR[g];
            for(int k = 0; k < 3; k++)
            {
                double c = pos[3 * f + k] + sx[k] / m; if(box > 0) {if(c < 0) {c += box;} else if(c >= box) {c -= box;}}
                cm[3 * g + k] = c; gv[3 * g + k] = sv[k] / m; gpos[3 * g + k] = (gnsub[g] > 0) ? subs[gfirstsub[g]].p.pos[k] : c;
            }
        }
    }
    /* all tasks: spherical-overdensity masses about the group positions (GADGET-4's names and thresholds; comoving densities) */
    enum {HBT_NSO = 4};
    std::vector<double> som, sor; long long so_rounds = 0; double so_rho[HBT_NSO] = {0, 0, 0, 0};
    {
        const double pi = 3.14159265358979323846, hub = All.ComovingIntegrationOn ? hubble_function(All.Time) : All.Hubble_H0_CodeUnits, a3 = All.ComovingIntegrationOn ? All.Time * All.Time * All.Time : 1.;
        const double rhocrit = 3. * hub * hub / (8. * pi * All.G) * a3, rhomean = All.OmegaMatter * 3. * All.Hubble_H0_CodeUnits * All.Hubble_H0_CodeUnits / (8. * pi * All.G);
        if(rhocrit > 0 && rhomean > 0)
        {
            const double x = rhomean / rhocrit - 1.;   /* Omega_matter(z) - 1 */
            so_rho[0] = 200. * rhocrit; so_rho[1] = 200. * rhomean; so_rho[2] = (18. * pi * pi + 82. * x - 39. * x * x) * rhocrit; so_rho[3] = 500. * rhocrit;
        }
        std::vector<double> guess(gm), mfloor(ng + 1, 0.);   /* GADGET-4: groups without subhalo get 0; floor 5 mean particle masses */
        for(size_t g = 0; g < ng; g++) {if(nsubs[g] <= 0) {guess[g] = 0;} if(len[g] > 0) {mfloor[g] = 5. * gm[g] / (double)len[g];}}
        hbt_sf_overdensity(ngtot, gpos, guess, mfloor, so_rho, HBT_NSO, box, som, sor, &so_rounds);
    }
    const double t3 = my_second();
    if(ThisTask != 0) {return;}
    std::vector<double> gposv(gpos);   /* group positions, kept for SUBCLUSTER */
    printf("SUBFIND_HBT: spherical-overdensity masses of %lld groups over all particles: %lld rounds, %g s\n", ngtot, so_rounds, timediff(t2, t3));
    printf("SUBFIND_HBT: %lld groups on %d tasks, %lld above %g members (factor %g x particles / tasks); unbinding: longest task %g s, sum over tasks %g s; set-up on task 0 %g s\n",
           ngtot, NTask, nlarge, (SUBFIND_HBT_LARGE_GROUP_FACTOR) * (double)All.TotNumPart / NTask, (double)(SUBFIND_HBT_LARGE_GROUP_FACTOR), tmaxall, tsumall, timediff(t0, t1));


    /* per-type lists in output order, offsets of groups and subhaloes into them */
    const size_t ns = subs.size();
    std::vector<std::vector<unsigned long long> > lid(6), lch(6); std::vector<std::vector<long long> > lrank(6), lrankall(6);   /* rank over the type mask; rank over all members of the subhalo */
    std::vector<long long> goff(6 * ng + 6, 0), glen(6 * ng + 6, 0), run(6, 0);
    std::vector<double> gsfrw(HBT_SFR_NWIN * ng + HBT_SFR_NWIN, 0.), ssfrw(HBT_SFR_NWIN * ns + HBT_SFR_NWIN, 0.);   /* windowed SFR from member stars (hbt_sfr_core.h) */
    {
        size_t s = 0;
        for(size_t g = 0; g < ng; g++)
        {
            for(int t = 0; t < 6; t++) {goff[6 * g + t] = run[t];}
            long long j = gfirst[g];
            for(long long k = 0; k < gnsub[g]; k++, s++)
            {
                for(int t = 0; t < 6; t++) {subs[s].off[t] = run[t];}
                for(long long c = 0; c < subs[s].p.len; c++, j++) {const hbt_member_t &m = M[outorder[j]]; lid[m.Type].push_back(m.ID); lch[m.Type].push_back(m.Child); lrank[m.Type].push_back(outrank[j]); lrankall[m.Type].push_back(c); run[m.Type]++;
#ifdef GALSF
                    hbt_sfr_add(m.StarAgeMyr, m.StarBirthMsun, &ssfrw[HBT_SFR_NWIN * s]); hbt_sfr_add(m.StarAgeMyr, m.StarBirthMsun, &gsfrw[HBT_SFR_NWIN * g]);
#endif
                }
                hbt_sfr_finish(&ssfrw[HBT_SFR_NWIN * s]);
            }
            for(; j < gfirst[g + 1]; j++) {const hbt_member_t &m = M[outorder[j]]; lid[m.Type].push_back(m.ID); lch[m.Type].push_back(m.Child); lrank[m.Type].push_back(HBT_NONE); lrankall[m.Type].push_back(HBT_NONE); run[m.Type]++;
#ifdef GALSF
                hbt_sfr_add(m.StarAgeMyr, m.StarBirthMsun, &gsfrw[HBT_SFR_NWIN * g]);
#endif
            }
            hbt_sfr_finish(&gsfrw[HBT_SFR_NWIN * g]);
            for(int t = 0; t < 6; t++) {glen[6 * g + t] = run[t] - goff[6 * g + t];}
        }
    }

    /* file; link files of an earlier catalogue with this number would no longer fit its numbering */
    snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subhalo_desc_%03d.hdf5", All.OutputDir, num, num); remove(fname);
    snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subhalo_prog_%03d.hdf5", All.OutputDir, num, num); remove(fname);
    snprintf(fname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/fof_subhalo_tab_%03d.hdf5", All.OutputDir, num, num);
    const hid_t file = H5Fcreate(fname, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if(file < 0) {printf("SUBFIND_HBT: cannot create %s\n", fname); endrun(1199);}
    {
        const hid_t hd = H5Gcreate2(file, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        long long one = 1, nsl = (long long)ns, pn = prevnum, mask = SUBFIND_HBT_RANK_TYPES, dl = All.DesLinkNgb; double redshift = All.ComovingIntegrationOn ? 1. / All.Time - 1. : 0, theta = tp.theta;
        hbt_sf_attr(hd, "Ngroups_ThisFile", H5T_NATIVE_LLONG, &ngtot); hbt_sf_attr(hd, "Ngroups_Total", H5T_NATIVE_LLONG, &ngtot);
        hbt_sf_attr(hd, "Nsubhalos_ThisFile", H5T_NATIVE_LLONG, &nsl); hbt_sf_attr(hd, "Nsubhalos_Total", H5T_NATIVE_LLONG, &nsl);
        hbt_sf_attr(hd, "Nids_ThisFile", H5T_NATIVE_LLONG, &nm); hbt_sf_attr(hd, "Nids_Total", H5T_NATIVE_LLONG, &nm); hbt_sf_attr(hd, "NumFiles", H5T_NATIVE_LLONG, &one);
        hbt_sf_attr(hd, "Time", H5T_NATIVE_DOUBLE, &All.Time); hbt_sf_attr(hd, "Redshift", H5T_NATIVE_DOUBLE, &redshift);
        hbt_sf_attr(hd, "BoxSize", H5T_NATIVE_DOUBLE, &All.BoxSize); hbt_sf_attr(hd, "HubbleParam", H5T_NATIVE_DOUBLE, &All.HubbleParam);
        hbt_sf_attr(hd, "PreviousCatalogueNumber", H5T_NATIVE_LLONG, &pn); hbt_sf_attr(hd, "SubhaloRankTypeMask", H5T_NATIVE_LLONG, &mask);
        hbt_sf_attr(hd, "DesLinkNgb", H5T_NATIVE_LLONG, &dl); hbt_sf_attr(hd, "TreeTheta", H5T_NATIVE_DOUBLE, &theta);
        const long long n_with = n_exact + n_lineage;
        hbt_sf_attr(hd, "MembersWithPreviousSubhalo", H5T_NATIVE_LLONG, &n_with); hbt_sf_attr(hd, "MembersWithPreviousSubhaloByLineage", H5T_NATIVE_LLONG, &n_lineage);
        hbt_sf_attr(hd, "MembersPreviouslyUnbound", H5T_NATIVE_LLONG, &n_unbound); hbt_sf_attr(hd, "MembersLineageStoppedAtUnboundAncestor", H5T_NATIVE_LLONG, &n_stopped);
        hbt_sf_attr(hd, "MembersNotInPreviousGroups", H5T_NATIVE_LLONG, &n_new);
        hbt_sf_attr(hd, "Candidates", H5T_NATIVE_LLONG, &ncand); hbt_sf_attr(hd, "CandidatesTooShort", H5T_NATIVE_LLONG, &nshort); hbt_sf_attr(hd, "CandidatesDissolved", H5T_NATIVE_LLONG, &nlost);
        hbt_sf_attr(hd, "FailedUnbindings", H5T_NATIVE_LLONG, &nfail);   /* sets that hit the iteration limit or had invalid input: they count as unbound */
        long long thermal = 1, fixedsoft = 0;
#ifdef SUBFIND_HBT_NO_THERMAL_ENERGY
        thermal = 0;
#endif
#ifdef SUBFIND_HBT_FIXED_SOFTENING
        fixedsoft = 1;
#endif
        hbt_sf_attr(hd, "ThermalEnergyInBinding", H5T_NATIVE_LLONG, &thermal); hbt_sf_attr(hd, "FixedSofteningPerType", H5T_NATIVE_LLONG, &fixedsoft);
        const char *gv = "GroupVel: mass-weighted mean of the internal velocity (as GADGET-4's GroupVel); SubhaloVel, SubhaloVelDisp: physical; positions comoving; SubhaloHalfmassRad(Type): physical (as GADGET-4)";
        {const hid_t st = H5Tcopy(H5T_C_S1); H5Tset_size(st, strlen(gv) + 1); hbt_sf_attr(hd, "VelocityConvention", st, gv); H5Tclose(st);}
        H5Gclose(hd);
    }
    {
        const hid_t gg = H5Gcreate2(file, "/Group", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hbt_sf_wr(gg, "GroupLen", H5T_NATIVE_LLONG, len.data(), ng, 1); hbt_sf_wr(gg, "GroupLenType", H5T_NATIVE_LLONG, glen.data(), ng, 6); hbt_sf_wr(gg, "GroupOffsetType", H5T_NATIVE_LLONG, goff.data(), ng, 6);
        hbt_sf_wr(gg, "GroupMass", H5T_NATIVE_DOUBLE, gm.data(), ng, 1); hbt_sf_wr(gg, "GroupMassType", H5T_NATIVE_DOUBLE, gmt.data(), ng, 6);
        hbt_sf_wr(gg, "GroupCM", H5T_NATIVE_DOUBLE, cm.data(), ng, 3); hbt_sf_wr(gg, "GroupPos", H5T_NATIVE_DOUBLE, gpos.data(), ng, 3); hbt_sf_wr(gg, "GroupVel", H5T_NATIVE_DOUBLE, gv.data(), ng, 3);
        hbt_sf_wr(gg, "GroupSFR", H5T_NATIVE_FLOAT, gs.data(), ng, 1);
        hbt_sf_wr(gg, "GroupSFRStars", H5T_NATIVE_DOUBLE, gsfrw.data(), ng, HBT_SFR_NWIN);   /* Msun/yr over the last 1, 5, 10, 20, 40 Myr from member stars' birth masses (0 without GALSF) */
        {
            const char *nm_[HBT_NSO] = {"Crit200", "Mean200", "TopHat200", "Crit500"}; std::vector<double> col(ng + 1);
            for(int d = 0; d < HBT_NSO; d++)
            {
                char name[64];
                for(size_t g = 0; g < ng; g++) {col[g] = som[HBT_NSO * g + d];}
                snprintf(name, 64, "Group_M_%s", nm_[d]); hbt_sf_wr(gg, name, H5T_NATIVE_DOUBLE, col.data(), ng, 1);
                for(size_t g = 0; g < ng; g++) {col[g] = sor[HBT_NSO * g + d];}
                snprintf(name, 64, "Group_R_%s", nm_[d]); hbt_sf_wr(gg, name, H5T_NATIVE_DOUBLE, col.data(), ng, 1);   /* comoving */
            }
        }
        hbt_sf_wr(gg, "GroupFirstSub", H5T_NATIVE_LLONG, first.data(), ng, 1); hbt_sf_wr(gg, "GroupNsubs", H5T_NATIVE_LLONG, nsubs.data(), ng, 1);
        H5Gclose(gg);
    }
    {
        std::vector<long long> i1(ns + 1), i6(6 * ns + 6), o6(6 * ns + 6), gr(ns + 1), rk(ns + 1), pr(ns + 1), fp(ns + 1), par(ns + 1, 0); std::vector<unsigned long long> mb(ns + 1), mc(ns + 1);
        std::vector<double> d1(ns + 1), d6(6 * ns + 6), p3(3 * ns + 3), c3(3 * ns + 3), v3(3 * ns + 3), vd(ns + 1), hr(ns + 1), h6(6 * ns + 6);
        for(size_t s = 0; s < ns; s++)
        {
            const subrow &r = subs[s]; i1[s] = r.p.len; d1[s] = r.p.mass; gr[s] = r.group; rk[s] = r.rank; pr[s] = r.prev; fp[s] = r.from_pool; mb[s] = r.mbid; mc[s] = r.mbchild; vd[s] = r.p.veldisp; hr[s] = up.fac_comov_to_phys * r.p.halfmassrad;   /* half-mass radii physical, as GADGET-4 writes them */
            for(int t = 0; t < 6; t++) {i6[6 * s + t] = r.p.lentype[t]; o6[6 * s + t] = r.off[t]; d6[6 * s + t] = r.p.masstype[t]; h6[6 * s + t] = up.fac_comov_to_phys * r.p.halfmassradtype[t];}
            for(int k = 0; k < 3; k++) {p3[3 * s + k] = r.p.pos[k]; c3[3 * s + k] = r.p.cm[k]; v3[3 * s + k] = r.p.vel[k];}
        }
        const hid_t sg = H5Gcreate2(file, "/Subhalo", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        hbt_sf_wr(sg, "SubhaloLen", H5T_NATIVE_LLONG, i1.data(), ns, 1); hbt_sf_wr(sg, "SubhaloLenType", H5T_NATIVE_LLONG, i6.data(), ns, 6); hbt_sf_wr(sg, "SubhaloOffsetType", H5T_NATIVE_LLONG, o6.data(), ns, 6);
        hbt_sf_wr(sg, "SubhaloMass", H5T_NATIVE_DOUBLE, d1.data(), ns, 1); hbt_sf_wr(sg, "SubhaloMassType", H5T_NATIVE_DOUBLE, d6.data(), ns, 6);
        hbt_sf_wr(sg, "SubhaloPos", H5T_NATIVE_DOUBLE, p3.data(), ns, 3); hbt_sf_wr(sg, "SubhaloCM", H5T_NATIVE_DOUBLE, c3.data(), ns, 3); hbt_sf_wr(sg, "SubhaloVel", H5T_NATIVE_DOUBLE, v3.data(), ns, 3);
        hbt_sf_wr(sg, "SubhaloVelDisp", H5T_NATIVE_DOUBLE, vd.data(), ns, 1); hbt_sf_wr(sg, "SubhaloHalfmassRad", H5T_NATIVE_DOUBLE, hr.data(), ns, 1); hbt_sf_wr(sg, "SubhaloHalfmassRadType", H5T_NATIVE_DOUBLE, h6.data(), ns, 6);
        hbt_sf_wr(sg, "SubhaloIDMostbound", H5T_NATIVE_ULLONG, mb.data(), ns, 1); hbt_sf_wr(sg, "SubhaloChildIDMostbound", H5T_NATIVE_ULLONG, mc.data(), ns, 1);
        hbt_sf_wr(sg, "SubhaloGroupNr", H5T_NATIVE_LLONG, gr.data(), ns, 1); hbt_sf_wr(sg, "SubhaloRankInGr", H5T_NATIVE_LLONG, rk.data(), ns, 1); hbt_sf_wr(sg, "SubhaloParentRank", H5T_NATIVE_LLONG, par.data(), ns, 1);
        hbt_sf_wr(sg, "SubhaloNrPrev", H5T_NATIVE_LLONG, pr.data(), ns, 1); hbt_sf_wr(sg, "SubhaloFromBackground", H5T_NATIVE_LLONG, fp.data(), ns, 1);
        hbt_sf_wr(sg, "SubhaloSFRStars", H5T_NATIVE_DOUBLE, ssfrw.data(), ns, HBT_SFR_NWIN);   /* as GroupSFRStars, over the subhalo's members */
        H5Gclose(sg);
    }
    {
        const hid_t gi = H5Gcreate2(file, "/IDs", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        for(int t = 0; t < 6; t++)
        {
            if(lid[t].empty()) {continue;}
            char name[64]; snprintf(name, 64, "PartType%d", t);
            const hid_t gt = H5Gcreate2(gi, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            hbt_sf_wr(gt, "ParticleIDs", H5T_NATIVE_ULLONG, lid[t].data(), lid[t].size(), 1); hbt_sf_wr(gt, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, lch[t].data(), lch[t].size(), 1);
            hbt_sf_wr(gt, "SubhaloRank", H5T_NATIVE_LLONG, lrank[t].data(), lrank[t].size(), 1); hbt_sf_wr(gt, "SubhaloRankAll", H5T_NATIVE_LLONG, lrankall[t].data(), lrankall[t].size(), 1);
            H5Gclose(gt);
        }
        H5Gclose(gi);
    }
    H5Fclose(file);
    hbt_register_catalogue(num);

    /* descendant and progenitor links between the previous catalogue and this one (GADGET-4's mergertree step and file names): the same
       code and rank definition on the fly and in a snapshot run; equal scores go to the pair sharing more mass, then to the lower number */
    long long nwithdesc = 0, nwithprog = 0, ndescfb = 0, nprogfb = 0, nrows = 0;
    if(nprev > 0)
    {
        std::vector<long long> ps, pr, cs, cr, pra, cra; std::vector<double> ms; std::vector<long> ridx;
        for(size_t g = 0; g < ng; g++)
        {
            long long j = gfirst[g];
            for(long long k = 0; k < gnsub[g]; k++)
            {
                const long long sn = gfirstsub[g] + k;
                for(long long c = 0; c < subs[sn].p.len; c++, j++)
                {
                    const long long i = outorder[j]; const long ix = pidxv[i];
                    if(ix < 0) {continue;}
                    ps.push_back(tsub[ix]); pr.push_back(hbt_sf_mask_rank(trank[ix])); pra.push_back(hbt_sf_all_rank(trank[ix]));
                    cs.push_back(sn); cr.push_back(outrank[j]); cra.push_back(c); ms.push_back(M[i].Mass); ridx.push_back(ix);
                }
            }
        }
        nrows = (long long)ps.size();
        std::vector<long long> carriers(ps.size() + 1), count(tk.size() + 1); std::vector<long> work(ps.size() + 1);
        hbt_history_carrier_counts(ridx.data(), (long)ridx.size(), (long)tk.size(), count.data(), carriers.data());
        std::vector<long long> desc(nprev + 1), fdesc(nprev + 1), nxprog(nprev + 1), prog(ns + 1), fprog(ns + 1), nxdesc(ns + 1), pnr(nprev + 1), cnr(ns + 1), dfl(nprev + 1), pfl(ns + 1);
        std::vector<char> dfb(nprev + 1, 0), pfb(ns + 1, 0);
        if(hbt_descendant_links_ext(hp, ps.data(), pr.data(), cs.data(), cr.data(), carriers.data(), ms.data(), pra.data(), cra.data(), (long)ps.size(), nprev, (long long)ns,
                                    desc.data(), fdesc.data(), nxprog.data(), prog.data(), fprog.data(), nxdesc.data(), dfb.data(), pfb.data(), work.data()) != 0)
        {printf("SUBFIND_HBT: descendant links: subhalo number out of range\n"); endrun(1200);}
        for(long long q = 0; q < nprev; q++) {pnr[q] = q; dfl[q] = dfb[q]; nwithdesc += (desc[q] != HBT_NONE); ndescfb += dfb[q];}
        for(size_t q = 0; q < ns; q++) {cnr[q] = (long long)q; pfl[q] = pfb[q]; nwithprog += (prog[q] != HBT_NONE); nprogfb += pfb[q];}
        for(int which = 0; which < 2; which++)
        {
            char lname[DEFAULT_PATH_BUFFERSIZE_TOUSE]; const int nn = which ? num : prevnum; const long long nobj = which ? (long long)ns : nprev, other = which ? prevnum : num;
            snprintf(lname, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/groups_%03d/subhalo_%s_%03d.hdf5", All.OutputDir, nn, which ? "prog" : "desc", nn);
            const hid_t lf = H5Fcreate(lname, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
            if(lf < 0) {printf("SUBFIND_HBT: cannot create %s\n", lname); endrun(1201);}
            const hid_t lh = H5Gcreate2(lf, "/Header", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT); long long one = 1, mask = SUBFIND_HBT_RANK_TYPES, ntr = hp.ntrack, fb = hp.fallback;
            hbt_sf_attr(lh, "Nsubhalos_ThisFile", H5T_NATIVE_LLONG, &nobj); hbt_sf_attr(lh, "Nsubhalos_Total", H5T_NATIVE_LLONG, &nobj); hbt_sf_attr(lh, "NumFiles", H5T_NATIVE_LLONG, &one);
            hbt_sf_attr(lh, which ? "ProgenitorCatalogueNumber" : "DescendantCatalogueNumber", H5T_NATIVE_LLONG, &other);
            hbt_sf_attr(lh, "SubhaloRankTypeMask", H5T_NATIVE_LLONG, &mask); hbt_sf_attr(lh, "NumMostBoundTracked", H5T_NATIVE_LLONG, &ntr); hbt_sf_attr(lh, "Fallback", H5T_NATIVE_LLONG, &fb);
            H5Gclose(lh);
            const hid_t lg = H5Gcreate2(lf, "/Subhalo", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            if(which == 0)
            {
                hbt_sf_wr(lg, "SubhaloNr", H5T_NATIVE_LLONG, pnr.data(), nprev, 1); hbt_sf_wr(lg, "DescSubhaloNr", H5T_NATIVE_LLONG, desc.data(), nprev, 1);
                hbt_sf_wr(lg, "FirstDescSubhaloNr", H5T_NATIVE_LLONG, fdesc.data(), nprev, 1); hbt_sf_wr(lg, "NextProgSubhaloNr", H5T_NATIVE_LLONG, nxprog.data(), nprev, 1);
                hbt_sf_wr(lg, "DescByFallback", H5T_NATIVE_LLONG, dfl.data(), nprev, 1);
            }
            else
            {
                hbt_sf_wr(lg, "SubhaloNr", H5T_NATIVE_LLONG, cnr.data(), ns, 1); hbt_sf_wr(lg, "ProgSubhaloNr", H5T_NATIVE_LLONG, prog.data(), ns, 1);
                hbt_sf_wr(lg, "FirstProgSubhaloNr", H5T_NATIVE_LLONG, fprog.data(), ns, 1); hbt_sf_wr(lg, "NextDescSubhaloNr", H5T_NATIVE_LLONG, nxdesc.data(), ns, 1);
                hbt_sf_wr(lg, "ProgByFallback", H5T_NATIVE_LLONG, pfl.data(), ns, 1);
            }
            H5Gclose(lg); H5Fclose(lf);
        }
        printf("SUBFIND_HBT: links %03d -> %03d: %lld of %lld previous subhaloes have a descendant (%lld by fallback), %lld of %lld current ones a progenitor (%lld by fallback); %lld shared members\n",
               prevnum, num, nwithdesc, nprev, ndescfb, nwithprog, (long long)ns, nprogfb, nrows);
    }
#ifdef SUBCLUSTER
    {   /* star clusters of every FOF group, with their host subhaloes */
        std::vector<long long> sgroup(ns + 1), sfirst(ns + 1), slen(ns + 1); std::vector<double> spos(3 * ns + 3); std::vector<unsigned long long> smb(ns + 1), smc(ns + 1);
        for(size_t g = 0; g < ng; g++)
        {
            long long j = gfirst[g];
            for(long long k = 0; k < gnsub[g]; k++)
            {
                const long long sn = gfirstsub[g] + k;
                sgroup[sn] = (long long)g; sfirst[sn] = j; slen[sn] = subs[sn].p.len; j += subs[sn].p.len; smb[sn] = subs[sn].mbid; smc[sn] = subs[sn].mbchild;
                for(int k3 = 0; k3 < 3; k3++) {spos[3 * sn + k3] = subs[sn].p.pos[k3];}
            }
        }
        subcluster_gizmo(num, up, M, nm, ngtot, gfirst.data(), outorder.data(), (long long)ns, sgroup.data(), sfirst.data(), slen.data(), spos.data(), smb.data(), smc.data(),
                         gfirstsub.data(), gnsub.data(), gposv.data(), (const hbt_star_t *)gstars.data(), (long long)(gstars.size() / sizeof(hbt_star_t)));
    }
#endif
#ifdef SUBCLOUD
    {   /* molecular clouds among the gas of every group (after SUBCLUSTER: clusters inside clouds come from its catalogue) */
        std::vector<long long> msub((size_t)nm + 1, -1); std::vector<unsigned long long> cmb(ns + 1), cmc(ns + 1);
        for(size_t g = 0; g < ng; g++)
        {
            long long j = gfirst[g];
            for(long long k = 0; k < gnsub[g]; k++)
            {
                const long long sn = gfirstsub[g] + k;
                for(long long c = 0; c < subs[sn].p.len; c++, j++) {msub[outorder[j]] = sn;}
                cmb[sn] = subs[sn].mbid; cmc[sn] = subs[sn].mbchild;
            }
        }
        subcloud_gizmo(num, up, M, nm, msub.data(), (long long)ns, cmb.data(), cmc.data(), ngtot, gfirstsub.data());
    }
#endif
    printf("SUBFIND_HBT: %s: %lld groups, %lld subhaloes (%lld bound of %lld members), previous catalogue %d with %lld subhaloes\n", fname, ngtot, (long long)ns, nbound, nm, prevnum, nprev);
    printf("SUBFIND_HBT: members with previous subhalo %lld (by lineage %lld), previously unbound %lld, lineage stopped at an unbound ancestor %lld, not in the previous groups %lld\n", n_exact + n_lineage, n_lineage, n_unbound, n_stopped, n_new);
    printf("SUBFIND_HBT: candidates %lld, too short %lld, dissolved %lld; %g s on task 0\n", ncand, nshort, nlost, timediff(t0, my_second()));
    if(nfail > 0) {printf("SUBFIND_HBT: WARNING: %lld unbinding calls failed (iteration limit or invalid input); their particles are left unbound\n", nfail);}
}

#endif
