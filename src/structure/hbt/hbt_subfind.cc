/* SUBFIND_HBT inside GIZMO: subhaloes of every FOF group from the previous catalogue's subhaloes (history-based
   tracking, after GADGET-4's SUBFIND-HBT), written with the groups to groups_NNN/fof_subhalo_tab_NNN.hdf5 in
   GADGET-4's dataset names. Called from fof_save_groups at every FOF output (snapshot times, RestartFlag 3).
   The finder works on copies of the group members (collected in fof_save_groups); P[] and CellP[] are neither changed
   nor reordered, so there is no particle layout to restore.
   Task 0 gathers the members in global (group, type, key) order, matches their keys against the previous catalogue
   and sends every group whole to one task (largest first, to the task with the least work so far); every task
   processes its groups with the kernels (hbt_group_core.h, hbt_unbind_core.h, hbt_tree_potential.h); task 0 collects
   the subhaloes and the member order and writes the file. A group above HBT_LARGE_GROUP_FACTOR x particles / tasks is
   large (GADGET-4's GroupSizeThresholdFactor): after the others, the task holding it processes it together with the tasks
   whose node memory holds the replicated potential sources (hbt_collective_mpi.h: candidates spread over them, the large
   sets unbound by them together on the host; in a CPU build bitwise the one-task result for any number of tasks). Task 0 holds all group members
   once (about 0.3 kB per member).
   History lives in the last catalogue on disk: the nearest earlier catalogue with subhaloes is the previous one;
   without one every group becomes one subhalo (seed).
   endrun() requests a controlled stop and returns. A failure sets hbt_sf_err and unwinds; the collective calls still run
   (with empty data) and all tasks leave through gizmo_exit_bad_stop_if_requested at the end of the stage.
   The potential and the binding energies of large sets run as Kokkos kernels (hbt_kokkos.h; host or device). */
#include <mpi.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <vector>
#include <string>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#include "../../declarations/allvars.h"
#include "../../core/proto.h"

#if defined(FOF) && defined(SUBFIND_HBT)
#include <hdf5.h>
#include "../../mesh/kernel.h"
#include "../../declarations/box_distance.h"
#include "hbt_catalogue.h"
#include "hbt_unbind_core.h"
#include "hbt_kernel_gizmo.h"
#include "hbt_kokkos.h"
#define HBT_GROUP_POTENTIAL hbt_gizmo_offload_potential   /* potential and binding energies of large sets as Kokkos kernels (hbt_kokkos.cc) */
#include "hbt_group_core.h"
#include "hbt_collective_mpi.h"
#include "hbt_so_core.h"

#define HBT_RANK_TYPES 62             /* types whose members carry a rank for the merger trees: all but gas (gas cells change identity) */
#define HBT_TREE_THETA 0.5            /* opening angle of the tree of the unbinding potential */
#define HBT_LARGE_GROUP_FACTOR 0.9    /* large group: more members than this times (particles / tasks) (GADGET-4 subfind.cc GroupSizeThresholdFactor) */
#define HBT_COLL_BYTES_PER_MEMBER 200. /* memory of a task taking part in a large set: replicated sources, lists and tree (measured ~170 B) */
#define HBT_COLL_MEM_FRACTION 0.6     /* share of a node's free memory the tasks taking part may fill */

static int hbt_sf_err = 0;   /* first failure of this call (0: none) */
#define HBT_SF_FAIL(code) do {if(hbt_sf_err == 0) {hbt_sf_err = (code);} endrun(code);} while(0)

/* free memory of this node in bytes: the node headroom of report_node_memory_headroom (MemAvailable; the commit headroom where
   the node enforces strict commit, as gizmo_node_headroom_admits), capped by the room under every cgroup memory limit above this
   task (v2 memory.max, else the v1 memory controller; reclaimable inactive file pages counted as free), which /proc/meminfo does
   not show: a batch job's limit can lie well below the node's free memory; -1 if unknown */
static double hbt_node_free_bytes(void)
{
    double fr = -1; char line[4096]; std::string cg2, cg1; bool has2 = false, has1 = false; FILE *fs;
    {
        long long avail_kb = 0, commit_kb = 0; int strict = 0;
        if(report_node_memory_headroom(&avail_kb, &commit_kb))
        {
            if((fs = fopen("/proc/sys/vm/overcommit_memory", "r"))) {if(fscanf(fs, "%d", &strict) != 1) {strict = 0;} fclose(fs);}
            fr = 1024. * (double)((strict == 2 && commit_kb < avail_kb) ? commit_kb : avail_kb);
        }
    }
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
    if(!has2 && !has1) {return fr;}
    const bool v2 = has2 && !has1;   /* hybrid hosts: the memory controller is in v1 */
    std::string cg = v2 ? cg2 : cg1; const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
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
   HBT_COLL_MEM_FRACTION of the node's free memory at HBT_COLL_BYTES_PER_MEMBER per member (owner always, then the lowest node
   ranks); a set too large for int MPI counts stays with its owner. In a CPU build the result does not depend on the number of
   tasks taking part; in a device build the shared sets are unbound on the host (hbt_collective_mpi.h), the others on the device. */
static bool hbt_coll_takes_part(long long n, int own)
{
    const int nr = GizmoNodeRankOfTask, nn = GizmoRanksThisNode;
    double fr = (nr == 0) ? hbt_node_free_bytes() : 0; MPI_Bcast(&fr, 1, MPI_DOUBLE, 0, GizmoNodeComm);
    int ownr = (ThisTask == own) ? nr : -1, on; MPI_Allreduce(&ownr, &on, 1, MPI_INT, MPI_MAX, GizmoNodeComm);
    double k = (fr < 0) ? nn : floor((HBT_COLL_MEM_FRACTION) * fr / ((HBT_COLL_BYTES_PER_MEMBER) * (double)n));
    if(n > HBT_COLL_MAX_MEMBERS) {k = 0;}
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
    if(bad) {if(ThisTask == 0) {printf("SUBFIND_HBT: more than 2^31 items (group members in total) for task 0\n");} HBT_SF_FAIL(1192); out.clear(); return;}
    MPI_Datatype item; MPI_Type_contiguous((int)itemsize, MPI_BYTE, &item); MPI_Type_commit(&item);
    MPI_Gatherv((void *)local, (int)nitems, item, ThisTask == 0 ? out.data() : NULL, cnt.data(), dsp.data(), item, 0, MPI_COMM_WORLD);
    MPI_Type_free(&item);
}

static void hbt_sf_wr(hid_t g, const char *name, hid_t type, const void *data, hsize_t n, hsize_t ncol)
{
    hsize_t dims[2] = {n, ncol};
    const hid_t space = H5Screate_simple(ncol > 1 ? 2 : 1, dims, NULL), ds = H5Dcreate2(g, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if(space < 0 || ds < 0 || (n > 0 && H5Dwrite(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) < 0)) {printf("SUBFIND_HBT: cannot write dataset %s\n", name); HBT_SF_FAIL(1193);}
    if(ds >= 0) {H5Dclose(ds);}
    if(space >= 0) {H5Sclose(space);}
}
static void hbt_sf_attr(hid_t g, const char *name, hid_t type, const void *v)
{
    const hid_t space = H5Screate(H5S_SCALAR), at = (space >= 0 && g >= 0) ? H5Acreate2(g, name, type, space, H5P_DEFAULT, H5P_DEFAULT) : -1;
    if(at < 0 || H5Awrite(at, type, v) < 0) {printf("SUBFIND_HBT: cannot write attribute %s\n", name); HBT_SF_FAIL(1193);}
    if(at >= 0) {H5Aclose(at);}
    if(space >= 0) {H5Sclose(space);}
}
static hid_t hbt_sf_grp(hid_t loc, const char *name)
{
    const hid_t g = (loc >= 0) ? H5Gcreate2(loc, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) : -1;
    if(g < 0) {printf("SUBFIND_HBT: cannot create group %s\n", name); HBT_SF_FAIL(1193);}
    return g;
}
static void hbt_sf_gclose(hid_t g) {if(g >= 0) {H5Gclose(g);}}
static void hbt_sf_fclose(hid_t f, const char *name) {if(H5Fclose(f) < 0) {printf("SUBFIND_HBT: cannot close %s\n", name); HBT_SF_FAIL(1193);}}
/* reads a whole dataset group/name with ncol columns if it exists; returns the number of rows, -1 if absent or on a failure (then hbt_sf_err is set) */
template <typename T> static long long hbt_sf_rd(hid_t file, const char *group, const char *dset, hid_t type, std::vector<T> &out, hsize_t ncol, int required)
{
    char name[300]; snprintf(name, 300, "%s/%s", group, dset);
    if(H5Lexists(file, group, H5P_DEFAULT) <= 0 || H5Lexists(file, name, H5P_DEFAULT) <= 0)
    {
        if(required) {printf("SUBFIND_HBT: previous catalogue has no dataset %s\n", name); HBT_SF_FAIL(1194);}
        return -1;
    }
    const hid_t ds = H5Dopen2(file, name, H5P_DEFAULT), space = (ds >= 0) ? H5Dget_space(ds) : -1; hsize_t dims[2] = {0, 1};
    if(ds < 0 || space < 0) {printf("SUBFIND_HBT: cannot open dataset %s\n", name); HBT_SF_FAIL(1194); if(ds >= 0) {H5Dclose(ds);} return -1;}
    const int rank = H5Sget_simple_extent_dims(space, dims, NULL);
    if(rank != (ncol > 1 ? 2 : 1) || (ncol > 1 && dims[1] != ncol)) {printf("SUBFIND_HBT: dataset %s does not have %d columns\n", name, (int)ncol); HBT_SF_FAIL(1194); H5Sclose(space); H5Dclose(ds); return -1;}
    out.resize((size_t)(dims[0] * ncol) + 1);
    if(dims[0] > 0 && H5Dread(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) < 0) {printf("SUBFIND_HBT: cannot read dataset %s\n", name); HBT_SF_FAIL(1194); H5Sclose(space); H5Dclose(ds); return -1;}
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
    if(file < 0) {printf("SUBFIND_HBT: cannot open %s\n", fname); HBT_SF_FAIL(1195); return 0;}
    /* a catalogue that is not earlier than now (e.g. left from another run) is not a previous catalogue */
    if(H5Lexists(file, "/Header", H5P_DEFAULT) > 0 && H5Aexists_by_name(file, "/Header", "Time", H5P_DEFAULT) > 0)
    {
        double tprev = 0; const hid_t hd = H5Gopen2(file, "/Header", H5P_DEFAULT), at = (hd >= 0) ? H5Aopen(hd, "Time", H5P_DEFAULT) : -1;
        const int bad = (at < 0 || H5Aread(at, H5T_NATIVE_DOUBLE, &tprev) < 0);
        if(at >= 0) {H5Aclose(at);}
        if(hd >= 0) {hbt_sf_gclose(hd);}
        if(bad) {printf("SUBFIND_HBT: cannot read the time of %s\n", fname); HBT_SF_FAIL(1195); H5Fclose(file); return 0;}
        if(!(tprev < time_now)) {H5Fclose(file); return 0;}
    }
    std::vector<long long> slt, sot, glt, got; std::vector<long long> slen;
    const long long nsub = hbt_sf_rd(file, "/Subhalo", "SubhaloLenType", H5T_NATIVE_LLONG, slt, 6, 0), ng = hbt_sf_rd(file, "/Group", "GroupLenType", H5T_NATIVE_LLONG, glt, 6, 0);
    if(nsub <= 0 || ng <= 0 || hbt_sf_err) {H5Fclose(file); return 0;}
    const long long n1 = hbt_sf_rd(file, "/Subhalo", "SubhaloOffsetType", H5T_NATIVE_LLONG, sot, 6, 1), n2 = hbt_sf_rd(file, "/Group", "GroupOffsetType", H5T_NATIVE_LLONG, got, 6, 1);
    const long long n3 = hbt_sf_rd(file, "/Subhalo", "SubhaloLen", H5T_NATIVE_LLONG, slen, 1, 1);
    if(hbt_sf_err) {H5Fclose(file); return 0;}
    if(n1 != nsub || n3 != nsub || n2 != ng) {printf("SUBFIND_HBT: %s: inconsistent numbers of rows\n", fname); HBT_SF_FAIL(1195); H5Fclose(file); return 0;}
    sublen.assign(slen.begin(), slen.begin() + nsub);
    for(int t = 0; t < 6; t++)
    {
        char grp[64]; std::vector<unsigned long long> id, ch; std::vector<long long> rk;
        snprintf(grp, 64, "/IDs/PartType%d", t);
        const long long n = hbt_sf_rd(file, grp, "ParticleIDs", H5T_NATIVE_ULLONG, id, 1, 0);
        if(hbt_sf_err) {break;}
        if(n <= 0) {continue;}
        if(hbt_sf_rd(file, grp, "ParticleChildIDsNumber", H5T_NATIVE_ULLONG, ch, 1, 1) != n) {printf("SUBFIND_HBT: %s: key lists of type %d differ in length\n", fname, t); HBT_SF_FAIL(1195); break;}
        const long long nr = hbt_sf_rd(file, grp, "SubhaloRank", H5T_NATIVE_LLONG, rk, 1, 0);
        std::vector<long long> rka; const long long nra = hbt_sf_rd(file, grp, "SubhaloRankAll", H5T_NATIVE_LLONG, rka, 1, 0);
        if(hbt_sf_err) {break;}
        std::vector<long long> sub((size_t)n, HBT_NONE), rank((size_t)n, HBT_NONE); std::vector<char> ingroup((size_t)n, 0);
        int outside = 0;
        for(long long g = 0; g < ng && !outside; g++) {if(got[6 * g + t] < 0 || glt[6 * g + t] < 0 || got[6 * g + t] + glt[6 * g + t] > n) {printf("SUBFIND_HBT: %s: group range outside the key list of type %d\n", fname, t); outside = 1;}}
        for(long long s = 0; s < nsub && !outside; s++) {if(sot[6 * s + t] < 0 || slt[6 * s + t] < 0 || sot[6 * s + t] + slt[6 * s + t] > n) {printf("SUBFIND_HBT: %s: subhalo range outside the key list of type %d\n", fname, t); outside = 1;}}
        if(outside) {HBT_SF_FAIL(1195); break;}
        for(long long g = 0; g < ng; g++) {for(long long j = got[6 * g + t]; j < got[6 * g + t] + glt[6 * g + t]; j++) {ingroup[j] = 1;}}
        for(long long s = 0; s < nsub; s++) {for(long long j = sot[6 * s + t]; j < sot[6 * s + t] + slt[6 * s + t]; j++) {sub[j] = s; rank[j] = hbt_sf_pack_ranks((nr == n) ? rk[j] : ((((HBT_RANK_TYPES) >> t) & 1) ? j - sot[6 * s + t] : HBT_NONE), (nra == n) ? rka[j] : j - sot[6 * s + t]);}}
        /* without rank datasets (seed from another code): the position within the type, for the types of the rank mask only; the all-member rank is then per type too */
        for(long long j = 0; j < n; j++) {if(ingroup[j]) {tk.push_back(hbt_key_make(id[j], ch[j])); tsub.push_back(sub[j]); trank.push_back(rank[j]);}}
    }
    H5Fclose(file);
    if(hbt_sf_err) {tk.clear(); tsub.clear(); trank.clear(); sublen.clear(); return 0;}
    std::vector<long> work(tk.size() + 1);
    const long ndup = hbt_history_build(tk.data(), tsub.data(), trank.data(), (long)tk.size(), work.data());
    if(ndup != 0) {printf("SUBFIND_HBT: %ld member keys occur twice in %s\n", ndup, fname); HBT_SF_FAIL(1196); tk.clear(); tsub.clear(); trank.clear(); sublen.clear(); return 0;}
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

static int hbt_sf_exists(const std::string &p) {struct stat st; return stat(p.c_str(), &st) == 0;}
/* flush a file or a directory to disk; 0 = done (a file system that cannot sync a directory, EINVAL, counts as done) */
static int hbt_sf_sync(const std::string &p, int dir)
{
    const int fd = open(p.c_str(), dir ? O_RDONLY | O_DIRECTORY : O_RDONLY); if(fd < 0) {return 1;}
    const int bad = (fsync(fd) != 0) && !(dir && errno == EINVAL); return (close(fd) != 0) || bad;
}

/* one line appended with a single write, flushed to disk (with its directory); on a failure the file is cut back to its previous
   length; 0 = written */
int hbt_register_catalogue(int num)
{
    char name[DEFAULT_PATH_BUFFERSIZE_TOUSE], line[128]; snprintf(name, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/hbt_catalogues.txt", All.OutputDir);
    const int len = snprintf(line, sizeof(line), "%d %.17g\n", num, All.Time);
    FILE *fd = fopen(name, "a"); if(!fd) {printf("SUBFIND_HBT: cannot append to %s\n", name); return 1;}
    long before = (fseek(fd, 0, SEEK_END) == 0) ? ftell(fd) : -1;
    int bad = (before < 0) || (fwrite(line, 1, (size_t)len, fd) != (size_t)len) || (fflush(fd) != 0) || (fsync(fileno(fd)) != 0);
    bad |= (fclose(fd) != 0);
    if(!bad) {bad = hbt_sf_sync(std::string(All.OutputDir), 1);}   /* the index file itself may be new */
    if(bad) {printf("SUBFIND_HBT: cannot append to %s\n", name); if(before >= 0 && truncate(name, (off_t)before) != 0) {printf("SUBFIND_HBT: cannot cut %s back to %ld bytes\n", name, before);}}
    return bad;
}

/* install a catalogue: every path in sw is first backed up (if it exists), then replaced by its temporary file (or left removed if it
   has none), then the index line is added; at the first failure everything installed is removed and every backup restored.
   Returns 0 when the catalogue is complete and registered. Task 0. If a restore itself fails (a second failure), the file stays as
   <path>.bak, the run stops with a message naming it, and the next commit of that path takes the backup as the current copy. */
struct hbt_sf_swap {std::string path, tmp; int backed;};
static int hbt_sf_commit(std::vector<hbt_sf_swap> &sw, int num)
{
    size_t nb = 0, ni = 0; int bad = 0;
    for(; nb < sw.size() && !bad; nb++)
    {
        const std::string bak = sw[nb].path + ".bak"; sw[nb].backed = 0;
        if(!hbt_sf_exists(sw[nb].path) && hbt_sf_exists(bak))   /* an interrupted earlier commit left only the backup: it is the current copy */
            {if(rename(bak.c_str(), sw[nb].path.c_str()) != 0) {printf("SUBFIND_HBT: cannot restore %s from its backup\n", sw[nb].path.c_str()); bad = 1; break;}}
        if(hbt_sf_exists(sw[nb].path)) {if(rename(sw[nb].path.c_str(), bak.c_str()) != 0) {printf("SUBFIND_HBT: cannot back up %s\n", sw[nb].path.c_str()); bad = 1; break;} sw[nb].backed = 1;}
        else {remove(bak.c_str());}
    }
    for(; ni < sw.size() && !bad; ni++)
    {
        if(sw[ni].tmp.empty()) {continue;}
        if(rename(sw[ni].tmp.c_str(), sw[ni].path.c_str()) != 0) {printf("SUBFIND_HBT: cannot rename %s\n", sw[ni].tmp.c_str()); bad = 1; break;}
    }
    for(size_t k = 0; k < sw.size() && !bad; k++)   /* the new files and their directories on disk before the index line names them */
    {
        if(sw[k].tmp.empty()) {continue;}
        const std::string dir = sw[k].path.substr(0, sw[k].path.rfind('/'));
        if(hbt_sf_sync(sw[k].path, 0) || hbt_sf_sync(dir, 1)) {printf("SUBFIND_HBT: cannot flush %s to disk\n", sw[k].path.c_str()); bad = 1;}
    }
    if(!bad) {bad = hbt_register_catalogue(num);}
    if(!bad) {for(auto &x : sw) {if(x.backed) {remove((x.path + ".bak").c_str());}} return 0;}
    for(size_t k = 0; k < sw.size(); k++) {if(!sw[k].tmp.empty()) {if(k < ni) {remove(sw[k].path.c_str());} remove(sw[k].tmp.c_str());}}
    for(size_t k = 0; k < sw.size(); k++)
    {
        if(!sw[k].backed) {continue;}
        if(rename((sw[k].path + ".bak").c_str(), sw[k].path.c_str()) != 0) {printf("SUBFIND_HBT: cannot restore %s from %s.bak: restore it by hand\n", sw[k].path.c_str(), sw[k].path.c_str());}
    }
    return 1;
}

/* start of a run (RestartFlag 0, 1, 2; task 0): catalogues listed with a time after now belong to an abandoned continuation of an
   earlier run in this directory; they leave the index, so none of them becomes a previous catalogue and the catalogue-only numbers
   continue from the kept ones (their files are overwritten when the run reaches them) */
void hbt_index_drop_later_than(double now)
{
    std::vector<std::pair<int, double> > list; hbt_sf_read_index(list);
    std::vector<std::pair<int, double> > keep;
    for(const auto &e : list) {if(e.second <= now * (1. + 1e-12)) {keep.push_back(e);}}
    if(keep.size() == list.size()) {return;}
    char name[DEFAULT_PATH_BUFFERSIZE_TOUSE]; snprintf(name, DEFAULT_PATH_BUFFERSIZE_TOUSE, "%s/hbt_catalogues.txt", All.OutputDir);
    const std::string tmp = std::string(name) + ".tmp"; FILE *fd = fopen(tmp.c_str(), "w"); int bad = !fd;
    if(fd) {for(const auto &e : keep) {bad |= (fprintf(fd, "%d %.17g\n", e.first, e.second) < 0);} bad |= (fflush(fd) != 0) || (fsync(fileno(fd)) != 0); bad |= (fclose(fd) != 0);}
    if(!bad) {bad = (rename(tmp.c_str(), name) != 0) || hbt_sf_sync(std::string(All.OutputDir), 1);}
    if(bad) {printf("SUBFIND_HBT: cannot rewrite %s (the catalogues listed after the start time must leave it)\n", name); remove(tmp.c_str()); HBT_SF_FAIL(1203); return;}
    printf("SUBFIND_HBT: %d catalogues listed after the start time %g dropped from %s\n", (int)(list.size() - keep.size()), now, name);
}

void hbt_index_start(void)
{
    if(ThisTask == 0 && RestartFlag <= 2) {hbt_index_drop_later_than(All.Time);}
    gizmo_exit_bad_stop_if_requested("begrun:hbt_index");   /* all tasks: a failed rewrite stops the run here, before run() */
}

std::vector<int> hbt_previous_catalogues(int num)
{
    std::vector<std::pair<int, double> > list; hbt_sf_read_index(list);
    std::vector<std::pair<double, int> > earlier; std::vector<char> listed(HBT_CATALOGUE_ONLY_FIRST, 0);
    for(const auto &e : list) {if(e.first >= 0 && e.first < HBT_CATALOGUE_ONLY_FIRST) {listed[e.first] = 1;} if(e.first != num && e.second < All.Time) {earlier.push_back(std::make_pair(e.second, e.first));}}
    std::sort(earlier.begin(), earlier.end()); std::vector<int> out;
    for(size_t i = earlier.size(); i > 0; i--) {out.push_back(earlier[i - 1].second);}
    for(int k = (num < HBT_CATALOGUE_ONLY_FIRST ? num : HBT_CATALOGUE_ONLY_FIRST) - 1; k >= 0; k--) {if(!listed[k]) {out.push_back(k);}}
    return out;
}

/* the catalogue-only outputs earlier than now keep their numbers; the next one follows them (also after a restart from an earlier time) */
int hbt_next_catalogue_only_number(double scheduled)
{
    int n = HBT_CATALOGUE_ONLY_FIRST;
    if(All.SnapshotFileCount >= HBT_CATALOGUE_ONLY_FIRST)
    {if(ThisTask == 0) {printf("SUBFIND_HBT: snapshot numbers reach %d, where the catalogue-only outputs of TimeBetOnTheFlySubfind start; switch the cadence off\n", HBT_CATALOGUE_ONLY_FIRST);} endrun(1233); gizmo_exit_bad_stop_if_requested("hbt_subfind:cadence"); return -1;}   /* the same on every task */
    if(ThisTask == 0)
    {
        std::vector<std::pair<int, double> > list; hbt_sf_read_index(list);
        for(const auto &e : list) {if(e.first >= HBT_CATALOGUE_ONLY_FIRST && e.second < All.Time && e.first + 1 > n) {n = e.first + 1;}}
        for(const auto &e : list) {if(e.second >= scheduled * (1. - 1e-12) && e.second <= All.Time * (1. + 1e-12)) {n = -1;}}   /* a snapshot drifted to its output time can sit a few ulp after All.Time */
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if(All.Ti_nextoutput >= 0)
    {   /* a snapshot due at this time to round-off is written after this step and carries the catalogue (same on every task) */
        const double tout = All.ComovingIntegrationOn ? All.TimeBegin * exp(All.Ti_nextoutput * All.Timebase_interval) : All.TimeBegin + All.Ti_nextoutput * All.Timebase_interval;
        if(fabs(tout - All.Time) <= 1e-12 * fabs(tout)) {n = -1;}
    }
    return n;
}

#endif
