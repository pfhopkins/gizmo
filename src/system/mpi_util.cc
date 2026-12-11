/** \file
    MPI utility functions.
*/
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * in part (cleaned up, some routines re-organized and consolidated and a 
 * couple others added, and updated in various places to properly interact with newer
 * libraries and compilers) by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <string.h>
#include <limits.h>
#include <stdlib.h>
#include <stdio.h>
#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "mpi_allgatherv_chunked.h"
#ifdef _OPENMP
#include <omp.h>
#endif


/* Persistent node-local (shared-memory) communicator and the counts derived from
   it. MPI_COMM_WORLD is split once by shared-memory node and the result is kept for
   the run, so anything that needs node-scoped grouping (node count, per-node memory
   aggregation) uses the same single communicator rather than re-splitting. */
MPI_Comm GizmoNodeComm      = MPI_COMM_NULL;
int      GizmoNodeRankOfTask = 0;   /* this task's rank within its node */
int      GizmoRanksThisNode  = 1;   /* MPI tasks sharing this node */
int      GizmoNodeCount      = 1;   /* number of distinct shared-memory nodes */

/** Build the persistent node-local communicator and its derived counts. The first
    (initializing) call is COLLECTIVE over MPI_COMM_WORLD -- it does an Allreduce to
    count nodes -- so it must run on all ranks; it is invoked once at startup. Later
    calls are local no-ops. Not for arbitrary subset-of-ranks use. */
void gizmo_node_comm_init(void)
{
    if(GizmoNodeComm != MPI_COMM_NULL) {return;}
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &GizmoNodeComm);
    gizmo_mpi_set_failfast_errhandler(GizmoNodeComm);  /* fail-fast, not MPI's default wedge-prone abort */
    MPI_Comm_rank(GizmoNodeComm, &GizmoNodeRankOfTask);
    MPI_Comm_size(GizmoNodeComm, &GizmoRanksThisNode);
    int is_node_lead = (GizmoNodeRankOfTask == 0) ? 1 : 0;
    MPI_Allreduce(&is_node_lead, &GizmoNodeCount, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
}

/** Number of unique -nodes- (shared memory machine structures), not MPI tasks, on
    which we are running. Machine-independent internal check for memory allocation
    purposes; derived from the persistent node-local communicator. */
int getNodeCount(void)
{
    gizmo_node_comm_init();
    return GizmoNodeCount;
}



int MPI_Sizelimited_Sendrecv(void *sendbuf0, size_t sendcount, MPI_Datatype sendtype,
                             int dest, int sendtag, void *recvbuf0, size_t recvcount,
                             MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm,
                             MPI_Status *status)
{
    int iter = 0, size_sendtype, size_recvtype, send_now, recv_now;
    char *sendbuf = (char *)sendbuf0;
    char *recvbuf = (char *)recvbuf0;

    if(dest != source) gizmo_fatal_hard_exit_reviewed(90002004, "REVIEWED_HARD_MID_PROTOCOL: mpi_util dest!=source invariant (mid-collective exchange, no symmetric poll)", __FILE__, __LINE__, __FUNCTION__);
    
    MPI_Type_size(sendtype, &size_sendtype);
    MPI_Type_size(recvtype, &size_recvtype);
    
    if(dest == ThisTask)
    {
        memcpy(recvbuf, sendbuf, recvcount * size_recvtype);
        return 0;
    }
    
    size_t count_limit = comm_chunk_bytes() / size_sendtype;
    size_t count_limit_intmax = INT_MAX;
    if(count_limit_intmax < count_limit) {count_limit = count_limit_intmax;}
    
    while(sendcount > 0 || recvcount > 0)
    {
        if(sendcount > count_limit)
        {
            send_now = count_limit;
            iter++;
        }
        else
            send_now = sendcount;
        
        if(recvcount > count_limit)
            recv_now = count_limit;
        else
            recv_now = recvcount;
        
        MPI_Sendrecv(sendbuf, send_now, sendtype, dest, sendtag,
                     recvbuf, recv_now, recvtype, source, recvtag, comm, status);
        
        sendcount -= send_now;
        recvcount -= recv_now;
        
        sendbuf += send_now * size_sendtype;
        recvbuf += recv_now * size_recvtype;
    }
    return 0;
}


/* MPI must not receive directly into the particle storage (P, CellP) where that storage is CUDA managed memory
 * (gizmo_particle_storage_needs_staged_mpi_receive): such writes can be lost.  There, receives meant for the
 * particle storage land in one host buffer, allocated once at start-up, and are copied in from it, a chunk of at
 * most PARTICLE_RECEIVE_STAGING_BYTES at a time.  Everywhere else nothing is allocated and each call makes
 * exactly the call it replaces.  Only for receives into the particle storage; other buffers keep their own
 * MPI calls. */
#define PARTICLE_RECEIVE_STAGING_BYTES ((size_t)64 * 1024 * 1024)
static char *ParticleReceiveStaging = NULL;

void particle_receive_staging_init(void)
{
    if(ParticleReceiveStaging || !gizmo_particle_storage_needs_staged_mpi_receive()) {return;}
    ParticleReceiveStaging = (char *) malloc(PARTICLE_RECEIVE_STAGING_BYTES);
    if(!ParticleReceiveStaging) {
        printf("task %d: could not allocate the %g MB host buffer that particle-storage receives are staged through\n",
               ThisTask, (double) PARTICLE_RECEIVE_STAGING_BYTES / (1024.0 * 1024.0));
        fflush(stdout);
        gizmo_request_controlled_stop(7744, "particle_receive_staging_init: no host buffer for staged particle-storage receives",
                                      __FILE__, __LINE__, __FUNCTION__);
    }
}

/* A pairwise exchange whose receive buffer is in the particle storage.  size_limited selects which call it stands
 * in for where no staging is needed: MPI_Sizelimited_Sendrecv (1) or a plain MPI_Sendrecv (0).  Where staging is
 * needed both partners run this same staged loop, so their chunks match. */
int MPI_Sendrecv_into_particle_storage(void *sendbuf0, size_t sendcount, MPI_Datatype sendtype,
                                       int dest, int sendtag, void *recvbuf0, size_t recvcount,
                                       MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm,
                                       MPI_Status *status, int size_limited)
{
    if(!gizmo_particle_storage_needs_staged_mpi_receive()) {
        if(size_limited) {
            return MPI_Sizelimited_Sendrecv(sendbuf0, sendcount, sendtype, dest, sendtag, recvbuf0, recvcount,
                                            recvtype, source, recvtag, comm, status);
        }
        return MPI_Sendrecv(sendbuf0, (int) sendcount, sendtype, dest, sendtag, recvbuf0, (int) recvcount,
                            recvtype, source, recvtag, comm, status);
    }
    if(dest == ThisTask) {   /* a copy within this rank: host memcpy, no MPI write into the storage */
        return MPI_Sizelimited_Sendrecv(sendbuf0, sendcount, sendtype, dest, sendtag, recvbuf0, recvcount,
                                        recvtype, source, recvtag, comm, status);
    }
    if(!ParticleReceiveStaging) {
        gizmo_fatal_hard_exit_reviewed(90002040, "REVIEWED_HARD_MID_PROTOCOL: staged particle-storage receive without its "
                                       "host buffer (particle_receive_staging_init did not run)", __FILE__, __LINE__, __FUNCTION__);
    }
    int size_sendtype, size_recvtype;
    MPI_Type_size(sendtype, &size_sendtype);
    MPI_Type_size(recvtype, &size_recvtype);
    if(size_sendtype != size_recvtype) {   /* both partners chunk by one count, which must mean the same bytes */
        gizmo_fatal_hard_exit_reviewed(90002041, "REVIEWED_HARD_MID_PROTOCOL: staged particle-storage receive with send and "
                                       "receive types of different sizes", __FILE__, __LINE__, __FUNCTION__);
    }
    size_t count_limit = comm_chunk_bytes() / size_sendtype;
    if(count_limit > (size_t) INT_MAX) {count_limit = INT_MAX;}
    const size_t staging_limit = PARTICLE_RECEIVE_STAGING_BYTES / (size_t) size_recvtype;
    if(count_limit > staging_limit) {count_limit = staging_limit;}
    if(count_limit < 1) {count_limit = 1;}
    char *sendbuf = (char *) sendbuf0;
    char *recvbuf = (char *) recvbuf0;
    while(sendcount > 0 || recvcount > 0)
    {
        const int send_now = (int) ((sendcount > count_limit) ? count_limit : sendcount);
        const int recv_now = (int) ((recvcount > count_limit) ? count_limit : recvcount);
        MPI_Sendrecv(sendbuf, send_now, sendtype, dest, sendtag,
                     ParticleReceiveStaging, recv_now, recvtype, source, recvtag, comm, status);
        if(recv_now > 0) {memcpy(recvbuf, ParticleReceiveStaging, (size_t) recv_now * (size_t) size_recvtype);}
        sendcount -= send_now;
        recvcount -= recv_now;
        sendbuf += (size_t) send_now * (size_t) size_sendtype;
        recvbuf += (size_t) recv_now * (size_t) size_recvtype;
    }
    return 0;
}


/* =====================================================================
 * Striped Hierarchical Node-Shared Recursive-Doubling Allgatherv
 *
 * On multi-rank-per-node clusters (e.g. Frontier: 8 ranks / 4 NICs per node),
 * flat P2P recursive doubling over MPI_COMM_WORLD sends ppn identical copies
 * of every byte across the inter-node fabric. Here:
 *   1. Each local rank copies its own slice into a persistent node-shared
 *      anonymous Linux memfd mapping (eagerly reserved with posix_fallocate +
 *      mmap, zero network traffic and zero /dev/shm files left behind on kill)
 *      and synchronizes via node barrier.
 *   2. Nodes execute log2(n_nodes) recursive-doubling hops, with each hop's
 *      contiguous [my_lo, my_hi) / [peer_lo, peer_hi) payload striped evenly
 *      across all ppn local ranks over per-local-rank inter-node comms so
 *      every NIC on the node stays saturated while total fabric volume drops
 *      by ppn (8x on Frontier).
 *   3. Each rank copies the gathered node-shared buffer into its local recvbuf
 *      in parallel (OpenMP) and synchronizes on the node barrier before return.
 *
 * Collective admission (rank-uniform across MPI_COMM_WORLD):
 *   - comm == MPI_COMM_WORLD
 *   - total_bytes in [4 MiB, 512 MiB]
 *   - uniform ppn > 1, power-of-2 n_nodes > 1, contiguous-by-node rank layout
 *   - collective preflight verifies node headroom and cgroup v1/v2 ancestors
 *     BEFORE allocating, then reserves anonymous backing via Linux
 *     memfd_create() + posix_fallocate() + mmap() on the node leader, with
 *     local peers mapping /proc/<leader_pid>/fd/<leader_fd> before the leader
 *     closes the fd. All-rank mapping success is verified via MPI_Allreduce
 *     before replacing any existing mapping. Any reservation or mapping failure
 *     falls back cleanly to flat recursive doubling with zero leaked shm files.
 * ===================================================================== */
static constexpr uint64_t GIZMO_HIER_SHM_MAX_BYTES = GIZMO_ALLGATHERV_HIER_SHM_MAX_BYTES;
static int      g_hier_init_done  = 0;
static int      g_hier_eligible   = 0;
static int      g_hier_ppn        = 1;
static int      g_hier_nnodes     = 1;
static int      g_hier_node_id    = 0;
static int      g_hier_local_rank = 0;
static MPI_Comm g_hier_node_comm  = MPI_COMM_NULL;
static MPI_Comm g_hier_inter_comm = MPI_COMM_NULL;
static void    *g_hier_shm_base   = NULL;
static uint64_t g_hier_shm_cap    = 0;
static uint64_t g_hier_shm_failed_cap = UINT64_MAX;
static int      g_hier_shm_failed_cooldown = 0;

static void hier_shm_win_release(void)
{
    if(g_hier_shm_base != NULL && g_hier_shm_cap > 0)
    {
#if defined(__linux__)
        munmap(g_hier_shm_base, (size_t) g_hier_shm_cap);
#endif
        if(g_hier_local_rank == 0)
            gizmo_mem_account_add(GIZMO_MEM_SHARED_HOST, -(long long) g_hier_shm_cap);
    }
    g_hier_shm_base = NULL;
    g_hier_shm_cap  = 0;
}

#if defined(__linux__) && defined(SYS_memfd_create)
static void hier_shm_win_release_sync(void)
{
    const int had_map = (g_hier_shm_base != NULL && g_hier_shm_cap > 0) ? 1 : 0;
    hier_shm_win_release();
    if(had_map && g_hier_node_comm != MPI_COMM_NULL)
    {
        /* Ensure every local rank has unmapped the memfd backing before any peer enters
         * flat recursive doubling and faults destination receive pages. */
        const int brc = MPI_Barrier(g_hier_node_comm);
        if(brc != MPI_SUCCESS)
            gizmo_fatal_fast_exit(brc, "gizmo_mpi_allgatherv_hier_shm: node MPI_Barrier(unmap) failed");
    }
}
#endif

void gizmo_mpi_allgatherv_hier_finalize(void)
{
    int mpi_init = 0, mpi_fin = 0;
    MPI_Initialized(&mpi_init);
    MPI_Finalized(&mpi_fin);
    if(!mpi_init || mpi_fin) {return;}
    hier_shm_win_release();
    if(g_hier_inter_comm != MPI_COMM_NULL)
    {
        MPI_Comm_free(&g_hier_inter_comm);
        g_hier_inter_comm = MPI_COMM_NULL;
    }
    if(g_hier_node_comm != MPI_COMM_NULL)
    {
        MPI_Comm_free(&g_hier_node_comm);
        g_hier_node_comm = MPI_COMM_NULL;
    }
    g_hier_init_done = 0;
    g_hier_eligible  = 0;
    g_hier_shm_failed_cap = UINT64_MAX;
    g_hier_shm_failed_cooldown = 0;
}

#if defined(__linux__) && defined(SYS_memfd_create)
static void hier_shm_init_once(int ntask, int my_rank)
{
    if(g_hier_init_done) {return;}
    g_hier_init_done = 1;
    g_hier_eligible  = 0;

    gizmo_node_comm_init();
    const int ppn     = GizmoRanksThisNode;
    const int n_nodes = GizmoNodeCount;
    const int local_r = GizmoNodeRankOfTask;

    int local_ok = (ppn > 1 && n_nodes > 1 && ((n_nodes & (n_nodes - 1)) == 0)
                    && ((long long) n_nodes * (long long) ppn == (long long) ntask)) ? 1 : 0;
    const int node_id = (ppn > 0) ? (my_rank / ppn) : -1;
    if(local_ok)
    {
        if((my_rank % ppn) != local_r) {local_ok = 0;}
        int min_nid = node_id, max_nid = node_id;
        MPI_Allreduce(&node_id, &min_nid, 1, MPI_INT, MPI_MIN, GizmoNodeComm);
        MPI_Allreduce(&node_id, &max_nid, 1, MPI_INT, MPI_MAX, GizmoNodeComm);
        if(min_nid != node_id || max_nid != node_id) {local_ok = 0;}
    }

    int min_ppn = ppn, max_ppn = ppn, all_ok = 0;
    MPI_Allreduce(&ppn, &min_ppn, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&ppn, &max_ppn, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    if(!all_ok || min_ppn != max_ppn || min_ppn <= 1) {return;}

    int rc = MPI_Comm_dup(GizmoNodeComm, &g_hier_node_comm);
    if(rc != MPI_SUCCESS || g_hier_node_comm == MPI_COMM_NULL)
        gizmo_fatal_fast_exit(rc ? rc : 90009108, "gizmo_mpi_allgatherv_hier_shm: MPI_Comm_dup failed");
    gizmo_mpi_set_failfast_errhandler(g_hier_node_comm);

    rc = MPI_Comm_split(MPI_COMM_WORLD, local_r, node_id, &g_hier_inter_comm);
    if(rc != MPI_SUCCESS || g_hier_inter_comm == MPI_COMM_NULL)
        gizmo_fatal_fast_exit(rc ? rc : 90009109, "gizmo_mpi_allgatherv_hier_shm: MPI_Comm_split failed");
    gizmo_mpi_set_failfast_errhandler(g_hier_inter_comm);

    int isz = 0, irk = -1;
    rc = MPI_Comm_size(g_hier_inter_comm, &isz);
    if(rc != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: MPI_Comm_size failed");
    rc = MPI_Comm_rank(g_hier_inter_comm, &irk);
    if(rc != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: MPI_Comm_rank failed");
    int comms_local_ok = (isz == n_nodes && irk == node_id) ? 1 : 0;
    int comms_all_ok = 0;
    rc = MPI_Allreduce(&comms_local_ok, &comms_all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(rc != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: inter-comm layout check failed");
    if(!comms_all_ok)
    {
        rc = MPI_Comm_free(&g_hier_inter_comm);
        if(rc != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: MPI_Comm_free(inter) failed");
        g_hier_inter_comm = MPI_COMM_NULL;
        rc = MPI_Comm_free(&g_hier_node_comm);
        if(rc != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: MPI_Comm_free(node) failed");
        g_hier_node_comm = MPI_COMM_NULL;
        return;
    }

    g_hier_ppn        = ppn;
    g_hier_nnodes     = n_nodes;
    g_hier_node_id    = node_id;
    g_hier_local_rank = local_r;
    g_hier_eligible   = 1;
}
#endif /* defined(__linux__) && defined(SYS_memfd_create) */

#if defined(__linux__)
/* Verify effective Linux memory cgroup headroom (v2 memory.max/memory.current along
 * the ancestor chain, or v1 memory.limit_in_bytes/memory.usage_in_bytes along the
 * ancestor chain). Returns 1 only when the job's effective memory limit is read and
 * confirmed to have at least req_bytes + margin_bytes free; returns 0 otherwise. */
static int hier_shm_path_has_dotdot(const char *path)
{
    if(!path || path[0] != '/') {return 1;}
    const char *p = path;
    while(*p)
    {
        while(*p == '/') {p++;}
        if(!*p) {break;}
        const char *seg = p;
        while(*p && *p != '/') {p++;}
        if((p - seg) == 2 && seg[0] == '.' && seg[1] == '.') {return 1;}
    }
    return 0;
}

static int hier_shm_dir_contains_self_pid(const char *cg_dir)
{
    char p_procs[1024];
    const int n = snprintf(p_procs, sizeof(p_procs), "%s/cgroup.procs", cg_dir);
    if(n <= 0 || (size_t) n >= sizeof(p_procs)) {return 0;}
    FILE *fp = fopen(p_procs, "r");
    if(!fp) {return 0;}
    const long self_pid = (long) getpid();
    long pid = -1;
    int found = 0;
    while(fscanf(fp, "%ld", &pid) == 1)
    {
        if(pid == self_pid) {found = 1; break;}
    }
    fclose(fp);
    return found;
}

static int hier_shm_verify_true_cgroup_root(int want_v2, const char *mpoint)
{
    const char *mp_pfx = (strcmp(mpoint, "/") == 0) ? "" : mpoint;
    char p1[1024], p2[1024];
    if(want_v2)
    {
        /* In Linux cgroup v2 (kernel/cgroup/cgroup.c), cgroup.events carries CFTYPE_NOT_ON_ROOT
         * so it exists on every non-root cgroup (including nested cgroup namespace roots) and is
         * absent (ENOENT) ONLY on the true global root cgroup. */
        const int n1 = snprintf(p1, sizeof(p1), "%s/cgroup.controllers", mp_pfx);
        const int n2 = snprintf(p2, sizeof(p2), "%s/cgroup.events", mp_pfx);
        if(n1 <= 0 || (size_t) n1 >= sizeof(p1) || n2 <= 0 || (size_t) n2 >= sizeof(p2)) {return 0;}
        if(access(p1, F_OK) != 0) {return 0;}
        errno = 0;
        if(access(p2, F_OK) == 0 || errno != ENOENT) {return 0;}
        return 1;
    }
    /* In Linux cgroup v1 (kernel/cgroup/cgroup-v1.c), release_agent carries CFTYPE_ONLY_ON_ROOT
     * so it exists ONLY on the true global root cgroup (never on sub-cgroups or nested namespace roots). */
    const int n1 = snprintf(p1, sizeof(p1), "%s/release_agent", mp_pfx);
    if(n1 <= 0 || (size_t) n1 >= sizeof(p1)) {return 0;}
    return (access(p1, F_OK) == 0) ? 1 : 0;
}

static int hier_shm_resolve_cgroup_mount(int want_v2, const char *cg_path,
                                         char *mp_out, size_t mp_sz,
                                         char *rel_out, size_t rel_sz)
{
    if(hier_shm_path_has_dotdot(cg_path) || strchr(cg_path, '\\')) {return 0;}
    FILE *fm = fopen("/proc/self/mountinfo", "r");
    if(!fm) {return 0;}
    char line[2048];
    int found = 0;
    while(fgets(line, sizeof(line), fm))
    {
        const size_t len = strlen(line);
        if(len == sizeof(line) - 1 && line[len - 1] != '\n')
        {
            /* Skip overly long mountinfo lines safely without misparsing fragments. */
            int ch;
            while((ch = fgetc(fm)) != EOF && ch != '\n') {}
            continue;
        }
        char *sep = strstr(line, " - ");
        if(!sep) {continue;}
        char mroot[512] = {0}, mpoint[512] = {0};
        if(sscanf(line, "%*s %*s %*s %511s %511s", mroot, mpoint) != 2) {continue;}
        char fstype[64] = {0}, sopts[512] = {0};
        if(sscanf(sep + 3, "%63s %*s %511s", fstype, sopts) != 2) {continue;}

        if(want_v2)
        {
            if(strcmp(fstype, "cgroup2") != 0) {continue;}
        }
        else
        {
            if(strcmp(fstype, "cgroup") != 0) {continue;}
            const char *tok = strstr(sopts, "memory");
            if(!tok || (tok != sopts && tok[-1] != ',') || (tok[6] != '\0' && tok[6] != ',')) {continue;}
        }

        if(hier_shm_path_has_dotdot(mroot) || hier_shm_path_has_dotdot(mpoint)
           || strchr(mroot, '\\') || strchr(mpoint, '\\'))
        {
            continue;
        }

        /* Require full-hierarchy visibility (mount_root == "/" AND mount_point is provably
         * the true global root cgroup) so no hidden ancestor outside a bind-mount or cgroup
         * namespace can enforce a tighter limit or hold sibling usage we cannot observe. */
        if(strcmp(mroot, "/") != 0) {continue;}

        size_t mp_len = strlen(mpoint);
        while(mp_len > 1 && mpoint[mp_len - 1] == '/') {mpoint[--mp_len] = '\0';}
        if(!hier_shm_verify_true_cgroup_root(want_v2, mpoint)) {continue;}

        const int is_root = (cg_path[0] == '/' && cg_path[1] == '\0');
        char leaf_dir[1024];
        const int ln = is_root
            ? snprintf(leaf_dir, sizeof(leaf_dir), "%s", mpoint)
            : snprintf(leaf_dir, sizeof(leaf_dir), "%s%s", (strcmp(mpoint, "/") == 0) ? "" : mpoint, cg_path);
        if(ln <= 0 || (size_t) ln >= sizeof(leaf_dir)) {continue;}

        /* Verify our own PID actually resides in this mounted cgroup directory. This rejects
         * inherited host-hierarchy mounts when /proc/self/cgroup reports a namespace-relative path. */
        if(!hier_shm_dir_contains_self_pid(leaf_dir)) {continue;}

        if(strlen(mpoint) < mp_sz && strlen(cg_path) < rel_sz)
        {
            snprintf(mp_out, mp_sz, "%s", mpoint);
            snprintf(rel_out, rel_sz, "%s", cg_path);
            found = 1;
            break;
        }
    }
    fclose(fm);
    return found;
}

static void hier_shm_read_v1_hier_limits(const char *stat_path,
                                         int *have_mem_out, unsigned long long *hier_mem_out,
                                         int *have_memsw_out, unsigned long long *hier_memsw_out)
{
    *have_mem_out = 0;
    *have_memsw_out = 0;
    FILE *fs = fopen(stat_path, "r");
    if(!fs) {return;}
    char key[128];
    unsigned long long val = 0;
    while(fscanf(fs, "%127s %llu", key, &val) == 2)
    {
        if(strcmp(key, "hierarchical_memory_limit") == 0)
        {
            *hier_mem_out = val;
            *have_mem_out = 1;
        }
        else if(strcmp(key, "hierarchical_memsw_limit") == 0)
        {
            *hier_memsw_out = val;
            *have_memsw_out = 1;
        }
    }
    fclose(fs);
}

static int hier_shm_check_cgroup_headroom(uint64_t req_bytes, uint64_t margin_bytes)
{
    FILE *fp = fopen("/proc/self/cgroup", "r");
    if(!fp) {return 0;}
    char line[512];
    char v2_path[512] = {0};
    char v1_path[512] = {0};
    int have_v2 = 0, have_v1 = 0;
    while(fgets(line, sizeof(line), fp))
    {
        size_t len = strlen(line);
        while(len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {line[--len] = '\0';}
        char *c1 = strchr(line, ':');
        if(!c1) {continue;}
        char *c2 = strchr(c1 + 1, ':');
        if(!c2) {continue;}
        *c2 = '\0';
        const char *controllers = c1 + 1;
        const char *cg_path = c2 + 1;
        if(controllers[0] == '\0')
        {
            snprintf(v2_path, sizeof(v2_path), "%s", cg_path);
            have_v2 = 1;
        }
        else
        {
            const char *tok = strstr(controllers, "memory");
            if(tok && (tok == controllers || tok[-1] == ',')
               && (tok[6] == '\0' || tok[6] == ','))
            {
                snprintf(v1_path, sizeof(v1_path), "%s", cg_path);
                have_v1 = 1;
            }
        }
    }
    fclose(fp);

    const uint64_t need = (req_bytes > UINT64_MAX - margin_bytes) ? UINT64_MAX : (req_bytes + margin_bytes);
    /* Handle hybrid cgroup hosts (v1 memory controller alongside empty v2 mount) the same
     * way as hbt_subfind.cc: take v2 only when no v1 memory controller is present. */
    if(have_v2 && !have_v1)
    {
        char mpoint[512] = {0}, cur_rel[512] = {0};
        if(!hier_shm_resolve_cgroup_mount(/*want_v2=*/1, v2_path, mpoint, sizeof(mpoint),
                                          cur_rel, sizeof(cur_rel)))
        {
            return 0;
        }
        const char *mp_pfx = (strcmp(mpoint, "/") == 0) ? "" : mpoint;
        int verified_any = 0;
        for(;;)
        {
            char p_max[1024], p_cur[1024];
            const int is_root = (cur_rel[0] == '\0' || (cur_rel[0] == '/' && cur_rel[1] == '\0'));
            const int n1 = is_root
                ? snprintf(p_max, sizeof(p_max), "%s/memory.max", mp_pfx)
                : snprintf(p_max, sizeof(p_max), "%s%s/memory.max", mp_pfx, cur_rel);
            const int n2 = is_root
                ? snprintf(p_cur, sizeof(p_cur), "%s/memory.current", mp_pfx)
                : snprintf(p_cur, sizeof(p_cur), "%s%s/memory.current", mp_pfx, cur_rel);
            if(n1 <= 0 || (size_t) n1 >= sizeof(p_max) || n2 <= 0 || (size_t) n2 >= sizeof(p_cur)) {return 0;}
            FILE *fm = fopen(p_max, "r");
            if(fm)
            {
                char mbuf[64] = {0};
                if(fscanf(fm, "%63s", mbuf) == 1)
                {
                    fclose(fm);
                    verified_any = 1;
                    if(strcmp(mbuf, "max") != 0)
                    {
                        char *endp = NULL;
                        unsigned long long lim = strtoull(mbuf, &endp, 10);
                        if(!endp || *endp != '\0') {return 0;}
                        FILE *fc = fopen(p_cur, "r");
                        if(!fc) {return 0;}
                        unsigned long long cur_val = 0;
                        const int ok_cur = (fscanf(fc, "%llu", &cur_val) == 1);
                        fclose(fc);
                        if(!ok_cur || lim <= cur_val || (uint64_t)(lim - cur_val) < need) {return 0;}
                    }
                }
                else
                {
                    fclose(fm);
                    return 0;
                }
            }
            else if(is_root && errno == ENOENT)
            {
                /* Verified global cgroup v2 root has no memory.max; physical headroom check governs. */
                verified_any = 1;
            }
            else
            {
                return 0; /* cgroup v2 memory.max unreadable: cannot verify job limit */
            }
            if(is_root) {break;}
            char *slash = strrchr(cur_rel, '/');
            if(!slash || slash == cur_rel) {cur_rel[0] = '/'; cur_rel[1] = '\0';}
            else {*slash = '\0';}
        }
        return verified_any ? 1 : 0;
    }
    if(have_v1)
    {
        char mpoint[512] = {0}, cur_rel[512] = {0};
        if(!hier_shm_resolve_cgroup_mount(/*want_v2=*/0, v1_path, mpoint, sizeof(mpoint),
                                          cur_rel, sizeof(cur_rel)))
        {
            return 0;
        }
        const char *mp_pfx = (strcmp(mpoint, "/") == 0) ? "" : mpoint;
        char leaf_stat[1024];
        const int leaf_is_root = (cur_rel[0] == '\0' || (cur_rel[0] == '/' && cur_rel[1] == '\0'));
        const int ls_n = snprintf(leaf_stat, sizeof(leaf_stat), "%s%s/memory.stat", mp_pfx, leaf_is_root ? "" : cur_rel);
        if(ls_n <= 0 || (size_t) ls_n >= sizeof(leaf_stat)) {return 0;}
        unsigned long long leaf_hier_lim = (1ULL << 61), leaf_hier_memsw = (1ULL << 61);
        int have_leaf_hier = 0, have_leaf_memsw = 0;
        hier_shm_read_v1_hier_limits(leaf_stat, &have_leaf_hier, &leaf_hier_lim,
                                     &have_leaf_memsw, &leaf_hier_memsw);
        unsigned long long min_visible_lim = (1ULL << 61);
        unsigned long long min_visible_memsw = (1ULL << 61);
        int verified_any = 0;
        for(;;)
        {
            char p_lim[1024], p_use[1024], p_sw_lim[1024], p_sw_use[1024];
            const int is_root = (cur_rel[0] == '\0' || (cur_rel[0] == '/' && cur_rel[1] == '\0'));
            const char *sub = is_root ? "" : cur_rel;
            const int n1 = snprintf(p_lim, sizeof(p_lim), "%s%s/memory.limit_in_bytes", mp_pfx, sub);
            const int n2 = snprintf(p_use, sizeof(p_use), "%s%s/memory.usage_in_bytes", mp_pfx, sub);
            const int n3 = snprintf(p_sw_lim, sizeof(p_sw_lim), "%s%s/memory.memsw.limit_in_bytes", mp_pfx, sub);
            const int n4 = snprintf(p_sw_use, sizeof(p_sw_use), "%s%s/memory.memsw.usage_in_bytes", mp_pfx, sub);
            if(n1 <= 0 || (size_t) n1 >= sizeof(p_lim)
               || n2 <= 0 || (size_t) n2 >= sizeof(p_use)
               || n3 <= 0 || (size_t) n3 >= sizeof(p_sw_lim)
               || n4 <= 0 || (size_t) n4 >= sizeof(p_sw_use))
            {
                return 0;
            }
            FILE *fl = fopen(p_lim, "r");
            FILE *fu = fopen(p_use, "r");
            if(!fl || !fu)
            {
                if(fl) {fclose(fl);}
                if(fu) {fclose(fu);}
                return 0;
            }
            unsigned long long lim = 0, use = 0;
            const int ok = (fscanf(fl, "%llu", &lim) == 1) && (fscanf(fu, "%llu", &use) == 1);
            fclose(fl);
            fclose(fu);
            if(!ok) {return 0;}
            if(lim < min_visible_lim) {min_visible_lim = lim;}
            verified_any = 1;
            /* Pair each visible ancestor's limit strictly with its own usage_in_bytes.
             * Values >= 2^60 denote unlimited in Linux cgroup v1. */
            if(lim < (1ULL << 60))
            {
                if(lim <= use || (uint64_t)(lim - use) < need) {return 0;}
            }
            /* Also check combined memory+swap limit when swap accounting is enabled on this kernel. */
            errno = 0;
            FILE *fsl = fopen(p_sw_lim, "r");
            if(fsl)
            {
                unsigned long long sw_lim = 0, sw_use = 0;
                const int ok_swl = (fscanf(fsl, "%llu", &sw_lim) == 1);
                fclose(fsl);
                if(!ok_swl) {return 0;}
                if(sw_lim < min_visible_memsw) {min_visible_memsw = sw_lim;}
                if(sw_lim < (1ULL << 60))
                {
                    FILE *fsu = fopen(p_sw_use, "r");
                    if(!fsu) {return 0;}
                    const int ok_swu = (fscanf(fsu, "%llu", &sw_use) == 1);
                    fclose(fsu);
                    if(!ok_swu || sw_lim <= sw_use || (uint64_t)(sw_lim - sw_use) < need) {return 0;}
                }
            }
            else if(errno != ENOENT)
            {
                return 0; /* memsw file exists but is unreadable: cannot verify combined limit */
            }
            if(is_root) {break;}
            char *slash = strrchr(cur_rel, '/');
            if(!slash || slash == cur_rel) {cur_rel[0] = '/'; cur_rel[1] = '\0';}
            else {*slash = '\0';}
        }
        /* Defense-in-depth: if the kernel reports a tighter hierarchical limit (mem or memsw)
         * than any visible ancestor we inspected, a hidden ancestor exists -> decline safely. */
        if(have_leaf_hier && leaf_hier_lim < (1ULL << 60) && leaf_hier_lim < min_visible_lim)
        {
            return 0;
        }
        if(have_leaf_memsw && leaf_hier_memsw < (1ULL << 60) && leaf_hier_memsw < min_visible_memsw)
        {
            return 0;
        }
        return verified_any ? 1 : 0;
    }
    return 0;
}
#endif

extern int gizmo_node_physical_headroom_ok(long long node_bytes);

static int node_headroom_admits_impl(long long bytes_this_rank, int check_physical)
{
    gizmo_node_comm_init();
    long long node_bytes = 0;
    const long long b_clamped = (bytes_this_rank > 0) ? bytes_this_rank : 0LL;
    int rc = MPI_Allreduce(&b_clamped, &node_bytes, 1, MPI_LONG_LONG, MPI_SUM, GizmoNodeComm);
    if(rc != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "node_headroom_admits_impl: node MPI_Allreduce failed");
    int local_ok = 1;
    if(check_physical)
        local_ok = gizmo_node_physical_headroom_ok(node_bytes) ? 1 : 0;
    if(local_ok && node_bytes > 0)
    {
#if defined(__linux__)
        /* Check every allocating rank's own cgroup hierarchy (plus node rank 0) against
         * the aggregate node_bytes so both shared ancestors and tighter per-rank sibling
         * cgroups are verified before any rank allocates and touches pages. */
        if(b_clamped > 0 || GizmoNodeRankOfTask == 0)
        {
            const uint64_t cgroup_margin = 2ULL * 1024ULL * 1024ULL * 1024ULL;
            local_ok = hier_shm_check_cgroup_headroom((uint64_t) node_bytes, cgroup_margin);
        }
#else
        local_ok = 0;
#endif
    }
    int all_ok = 0;
    rc = MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(rc != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "node_headroom_admits_impl: world MPI_Allreduce failed");
    return all_ok;
}

int gizmo_node_phys_and_cgroup_headroom_admits(long long bytes_this_rank)
{
    return node_headroom_admits_impl(bytes_this_rank, /*check_physical=*/1);
}

#if defined(__linux__) && defined(SYS_memfd_create)
static int hier_shm_check_backing_cap(uint64_t shm_add_bytes, uint64_t recv_touch_bytes, uint64_t pt_span_bytes)
{
    /* Charge any new shared-memory backing (shm_add_bytes on the leader) PLUS per-rank
     * potentially untouched destination recvbuf pages (recv_touch_bytes) and page-table
     * overhead (pt_span_bytes/256 + 4 MB) that every rank may fault in during Stage 3.
     * Single node sum + single world verdict evaluates both physical/overcommit headroom
     * and every participating rank's cgroup hierarchy against the full node charge. */
    const uint64_t pt_bytes = ((pt_span_bytes + 255ULL) / 256ULL) + 4ULL * 1024ULL * 1024ULL;
    const uint64_t per_rank_touch = recv_touch_bytes + pt_bytes;
    const uint64_t node_rank_charge = (g_hier_local_rank == 0) ? (shm_add_bytes + per_rank_touch) : per_rank_touch;
    return node_headroom_admits_impl((long long) node_rank_charge, /*check_physical=*/1);
}

static int hier_shm_ensure_cap(uint64_t need_bytes)
{
    if(need_bytes > GIZMO_HIER_SHM_MAX_BYTES)
        return 0;
    if(need_bytes <= g_hier_shm_cap && g_hier_shm_base != NULL)
    {
        /* Even when reusing an existing shared mapping, verify that faulting destination
         * recvbuf pages + page tables fits safely; if not, release the retained mapping
         * before falling back to flat recursive doubling. */
        if(!hier_shm_check_backing_cap(/*shm_add_bytes=*/0ULL, /*recv_touch_bytes=*/need_bytes, /*pt_span_bytes=*/need_bytes))
        {
            hier_shm_win_release_sync();
            return 0;
        }
        return 1;
    }
    const uint64_t old_cap = g_hier_shm_cap;
    const uint64_t min_req = (need_bytes + 65535ULL) & ~65535ULL;
    if(min_req >= g_hier_shm_failed_cap)
    {
        /* Rank-uniform cooldown: release any retained smaller mapping before falling back
         * to flat recursive doubling, and retry transient failures after 64 calls. */
        if(++g_hier_shm_failed_cooldown < 64)
        {
            hier_shm_win_release_sync();
            return 0;
        }
        g_hier_shm_failed_cap = UINT64_MAX;
        g_hier_shm_failed_cooldown = 0;
    }

    uint64_t req = min_req;
    if(old_cap > 0 && req < old_cap * 2ULL) {req = old_cap * 2ULL;}
    if(req > GIZMO_HIER_SHM_MAX_BYTES) {req = GIZMO_HIER_SHM_MAX_BYTES;}

    /* Verify shared-memory backing + untouched recvbuf pages + cgroup + node headroom
     * collectively BEFORE attempting POSIX reservation/mapping. If geometric growth fails
     * preflight, retry exact rounded need_bytes; if a retained smaller mapping was consuming
     * headroom, release it collectively and retry exact-size admission once before latching
     * the cooldown and falling back to flat recursive doubling. */
    if(req >= g_hier_shm_failed_cap || !hier_shm_check_backing_cap(req, need_bytes, req))
    {
        if(min_req < req && hier_shm_check_backing_cap(min_req, need_bytes, min_req))
        {
            req = min_req;
        }
        else if(g_hier_shm_base != NULL)
        {
            hier_shm_win_release_sync();
            if(hier_shm_check_backing_cap(min_req, need_bytes, min_req))
            {
                req = min_req;
            }
            else
            {
                g_hier_shm_failed_cap = min_req;
                g_hier_shm_failed_cooldown = 0;
                return 0;
            }
        }
        else
        {
            g_hier_shm_failed_cap = min_req;
            g_hier_shm_failed_cooldown = 0;
            return 0;
        }
    }

    /* Reserve anonymous backing blocks eagerly via Linux memfd_create() + posix_fallocate()
     * + mmap() on the node leader, with local peers mapping /proc/<pid>/fd/<fd>. Because
     * memfd backing is completely anonymous, an interrupted job or SIGKILL can never leave
     * a stale file behind in /dev/shm. Any reservation, /proc open, or mmap failure falls
     * back cleanly to flat recursive doubling across MPI_COMM_WORLD. If geometric growth
     * (req > min_req) fails, retry exact min_req once before latching g_hier_shm_failed_cap. */
    for(int attempt = 0; attempt < 2; attempt++)
    {
        const uint64_t try_req = (attempt == 0) ? req : min_req;
        if(attempt == 1 && !(min_req < req)) {break;}

        void *new_base = MAP_FAILED;
        int lead_ok = 0;
        int lead_fd = -1;
        long long lead_info[5] = {-1LL, -1LL, 0LL, 0LL, 0LL}; /* {pid, fd, st_dev, st_ino, st_size} */
        if(g_hier_local_rank == 0)
        {
            /* Verify soft RLIMIT_FSIZE before posix_fallocate so extending the anonymous
             * memfd cannot trigger SIGXFSZ and terminate the leader before broadcasting. */
            struct rlimit fsz_lim;
            const int fsz_ok = (getrlimit(RLIMIT_FSIZE, &fsz_lim) == 0
                                && (fsz_lim.rlim_cur == RLIM_INFINITY || (uint64_t) fsz_lim.rlim_cur >= try_req)) ? 1 : 0;
            if(fsz_ok)
            {
                lead_fd = (int) syscall(SYS_memfd_create, "gizmo_agv", 1U /* MFD_CLOEXEC */);
                if(lead_fd >= 0)
                {
                    struct stat lst;
                    if(posix_fallocate(lead_fd, 0, (off_t) try_req) == 0
                       && fstat(lead_fd, &lst) == 0
                       && S_ISREG(lst.st_mode)
                       && lst.st_size >= 0
                       && (uint64_t) lst.st_size >= try_req)
                    {
                        new_base = mmap(NULL, (size_t) try_req, PROT_READ | PROT_WRITE, MAP_SHARED, lead_fd, 0);
                        if(new_base != MAP_FAILED)
                        {
                            lead_ok = 1;
                            lead_info[0] = (long long) getpid();
                            lead_info[1] = (long long) lead_fd;
                            lead_info[2] = (long long) lst.st_dev;
                            lead_info[3] = (long long) lst.st_ino;
                            lead_info[4] = (long long) lst.st_size;
                        }
                    }
                    if(!lead_ok) {close(lead_fd); lead_fd = -1;}
                }
            }
        }

        int rc = MPI_Bcast(&lead_ok, 1, MPI_INT, 0, g_hier_node_comm);
        if(rc != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: node MPI_Bcast(lead_ok) failed");
        if(lead_ok)
        {
            rc = MPI_Bcast(lead_info, 5, MPI_LONG_LONG, 0, g_hier_node_comm);
            if(rc != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: node MPI_Bcast(lead_info) failed");
            if(g_hier_local_rank > 0)
            {
                char proc_path[128];
                snprintf(proc_path, sizeof(proc_path), "/proc/%lld/fd/%lld", lead_info[0], lead_info[1]);
                int peer_fd = open(proc_path, O_RDWR | O_CLOEXEC);
                if(peer_fd >= 0)
                {
                    struct stat pst;
                    if(fstat(peer_fd, &pst) == 0
                       && S_ISREG(pst.st_mode)
                       && (long long) pst.st_dev == lead_info[2]
                       && (long long) pst.st_ino == lead_info[3]
                       && (long long) pst.st_size == lead_info[4]
                       && pst.st_size >= 0
                       && (uint64_t) pst.st_size >= try_req)
                    {
                        new_base = mmap(NULL, (size_t) try_req, PROT_READ | PROT_WRITE, MAP_SHARED, peer_fd, 0);
                    }
                    close(peer_fd);
                }
            }
            rc = MPI_Barrier(g_hier_node_comm);
            if(rc != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: node MPI_Barrier(mmap) failed");
            /* All local peers have finished mapping; close leader fd (mapping keeps backing alive). */
            if(g_hier_local_rank == 0 && lead_fd >= 0) {close(lead_fd); lead_fd = -1;}
        }

        const int local_ok = (lead_ok && new_base != MAP_FAILED && new_base != NULL) ? 1 : 0;
        int all_ok = 0;
        rc = MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
        if(rc != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_shm: world mmap check failed");
        if(all_ok)
        {
            hier_shm_win_release();
            g_hier_shm_base = new_base;
            g_hier_shm_cap  = try_req;
            if(g_hier_local_rank == 0)
                gizmo_mem_account_add(GIZMO_MEM_SHARED_HOST, (long long) try_req);
            return 1;
        }
        if(new_base != MAP_FAILED && new_base != NULL)
            munmap(new_base, (size_t) try_req);
        /* Before retrying exact min_req, run collective headroom preflight after all peers
         * have unmapped the failed geometric attempt (its node reduction also synchronizes
         * unmap completion so the leader never reserves min_req while peers still hold req). */
        if(attempt == 0 && min_req < req && !hier_shm_check_backing_cap(min_req, need_bytes, min_req))
            break;
    }

    hier_shm_win_release();
    /* Unconditionally synchronize node peers after unmapping any failed temporary attempt
     * (and any retained mapping) before returning to flat recursive doubling so no fast
     * peer faults flat-gather receive pages while another rank still holds failed backing. */
    if(g_hier_node_comm != MPI_COMM_NULL)
    {
        int brc = MPI_Barrier(g_hier_node_comm);
        if(brc != MPI_SUCCESS)
            gizmo_fatal_fast_exit(brc, "gizmo_mpi_allgatherv_hier_shm: node MPI_Barrier(fail_unmap) failed");
    }
    g_hier_shm_failed_cap = min_req;
    g_hier_shm_failed_cooldown = 0;
    return 0;
}
#endif /* defined(__linux__) && defined(SYS_memfd_create) */

void gizmo_mpi_allgatherv_hier_release_retained(void)
{
#if defined(__linux__) && defined(SYS_memfd_create)
    hier_shm_win_release_sync();
#endif
}

int gizmo_mpi_allgatherv_hier_shm(const void *sendbuf,
                                  void *recvbuf,
                                  const uint64_t *prefix_bytes,
                                  int ntask,
                                  int my_rank,
                                  MPI_Comm comm)
{
#if !defined(__linux__) || !defined(SYS_memfd_create)
    (void) sendbuf; (void) recvbuf; (void) prefix_bytes; (void) ntask; (void) my_rank; (void) comm;
    return 0;
#else
    if(comm != MPI_COMM_WORLD) {return 0;}
    const uint64_t total_bytes = prefix_bytes[ntask];
    if(total_bytes > GIZMO_HIER_SHM_MAX_BYTES)
    {
        /* Rank-uniform oversized world gather: release any retained shared mapping and
         * synchronize unmap completion before the flat fallback faults in a larger recvbuf. */
        hier_shm_win_release_sync();
        return 0;
    }
    if(total_bytes < GIZMO_ALLGATHERV_P2P_DENSE_BYTES)
        return 0;

    hier_shm_init_once(ntask, my_rank);
    if(!g_hier_eligible) {return 0;}
    if(!hier_shm_ensure_cap(total_bytes)) {return 0;}

    char *shm = (char *) g_hier_shm_base;
    const int ppn     = g_hier_ppn;
    const int n_nodes = g_hier_nnodes;
    const int node_id = g_hier_node_id;
    const int local_r = g_hier_local_rank;
    static const char dummy_byte = 0;

    auto checked_node_handoff = [&]() {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        const int hrc = MPI_Barrier(g_hier_node_comm);
        if(hrc != MPI_SUCCESS)
            gizmo_fatal_fast_exit(hrc, "gizmo_mpi_allgatherv_hier_shm: node MPI_Barrier failed");
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    };

    /* Stage 1: intra-node gather into shared memory window (zero NIC traffic).
     * Copy directly from sendbuf on out-of-place gathers (or recvbuf[my_off] for MPI_IN_PLACE)
     * AFTER admission has succeeded so recvbuf is never faulted before admission. */
    const uint64_t my_off = prefix_bytes[my_rank];
    const uint64_t my_len = prefix_bytes[my_rank + 1] - my_off;
    if(my_len > 0)
    {
        const char *my_src = (sendbuf == MPI_IN_PLACE)
                                 ? ((const char *) recvbuf + (size_t) my_off)
                                 : (const char *) sendbuf;
        memcpy(shm + (size_t) my_off, my_src, (size_t) my_len);
    }
    checked_node_handoff();

    /* Stage 2: log2(n_nodes) inter-node recursive doubling, striped across all ppn
     * local ranks so all NICs on each node transfer disjoint slices in parallel. */
    for(unsigned int mask = 1U; mask < (unsigned int) n_nodes; mask <<= 1)
    {
        const int peer_node = (int) ((unsigned int) node_id ^ mask);
        const int my_nlo    = (int) ((unsigned int) node_id & ~(mask - 1U));
        const int my_nhi    = my_nlo + (int) mask;
        const int peer_nlo  = (int) ((unsigned int) peer_node & ~(mask - 1U));
        const int peer_nhi  = peer_nlo + (int) mask;

        const uint64_t s_base = prefix_bytes[my_nlo * ppn];
        const uint64_t s_tot  = prefix_bytes[my_nhi * ppn] - s_base;
        const uint64_t r_base = prefix_bytes[peer_nlo * ppn];
        const uint64_t r_tot  = prefix_bytes[peer_nhi * ppn] - r_base;

        const uint64_t s_b  = (s_tot * (uint64_t) local_r) / (uint64_t) ppn;
        const uint64_t s_e  = (s_tot * (uint64_t) (local_r + 1)) / (uint64_t) ppn;
        const uint64_t r_b  = (r_tot * (uint64_t) local_r) / (uint64_t) ppn;
        const uint64_t r_e  = (r_tot * (uint64_t) (local_r + 1)) / (uint64_t) ppn;
        const uint64_t slen = s_e - s_b;
        const uint64_t rlen = r_e - r_b;

        const char *sptr = (slen > 0) ? (shm + (size_t) (s_base + s_b)) : &dummy_byte;
        char       *rptr = (rlen > 0) ? (shm + (size_t) (r_base + r_b)) : NULL;
        gizmo_mpi_sendrecv_bytes(sptr, slen, peer_node, rptr, rlen, peer_node,
                                 TAG_ALLGATHERV_P2P, g_hier_inter_comm);

        checked_node_handoff();
    }

    /* Stage 3: parallel local copy out from shared memory to each rank's recvbuf. */
    char *dst = (char *) recvbuf;
    const uint64_t chunk_sz = 1024ULL * 1024ULL;
    const uint64_t n_chunks = (total_bytes + chunk_sz - 1ULL) / chunk_sz;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n_chunks > 1)
#endif
    for(uint64_t c = 0; c < n_chunks; c++)
    {
        const uint64_t off = c * chunk_sz;
        const uint64_t len = ((total_bytes - off) < chunk_sz) ? (total_bytes - off) : chunk_sz;
        memcpy(dst + (size_t) off, shm + (size_t) off, (size_t) len);
    }
    /* Node barrier ensures no rank re-enters and overwrites shm while peers still read. */
    checked_node_handoff();
    return 1;
#endif /* defined(__linux__) && defined(SYS_memfd_create) */
}

