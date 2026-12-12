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
#if defined(OPEN_MPI) && defined(__has_include)
#if __has_include(<mpi-ext.h>)
#include <mpi-ext.h>
#endif
#endif
#include <string.h>
#include <limits.h>
#include <stdlib.h>
#include <stdio.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "mpi_allgatherv_chunked.h"


/* Persistent node-local (shared-memory) communicator and the counts derived from
   it. MPI_COMM_WORLD is split once by shared-memory node and the result is kept for
   the run, so anything that needs node-scoped grouping (node count, per-node memory
   aggregation) uses the same single communicator rather than re-splitting. */
MPI_Comm GizmoNodeComm       = MPI_COMM_NULL;
MPI_Comm GizmoNodeLeaderComm = MPI_COMM_NULL;
int      GizmoNodeRankOfTask = 0;   /* this task's rank within its node */
int      GizmoRanksThisNode  = 1;   /* MPI tasks sharing this node */
int      GizmoNodeCount      = 1;   /* number of distinct shared-memory nodes */
int      GizmoHierCommEnabled = 0;  /* communicator-wide: >1 nodes AND >1 rank on at least one node */
int      GizmoHierContiguousNodes = 0;     /* communicator-wide: GizmoHierCommEnabled && every node owns contiguous MPI_COMM_WORLD ranks */
int      GizmoHierUniformPow2NodeSize = 0; /* communicator-wide: GizmoHierContiguousNodes && uniform pow2 RanksThisNode>=2 && pow2 NodeCount>=2 */
int      GizmoMyNodeId       = 0;   /* this node's index in [0, GizmoNodeCount) */
int      GizmoMpiGpuDirectEnabled = 0; /* communicator-wide: discrete GPU backend + verified GPU-aware MPI runtime */
static int *GizmoNodeFirstRank = NULL; /* length GizmoNodeCount when GizmoHierContiguousNodes */
static int *GizmoNodeSize      = NULL; /* length GizmoNodeCount when GizmoHierContiguousNodes */

/** Build the persistent node-local communicator and its derived counts. The first
    (initializing) call is COLLECTIVE over MPI_COMM_WORLD -- it does an Allreduce to
    count nodes -- so it must run on all ranks; it is invoked once at startup. Later
    calls are local no-ops. Not for arbitrary subset-of-ranks use. */
void gizmo_node_comm_init(void)
{
    if(GizmoNodeComm != MPI_COMM_NULL) {return;}
    int world_rank = 0, world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, world_rank, MPI_INFO_NULL, &GizmoNodeComm);
    gizmo_mpi_set_failfast_errhandler(GizmoNodeComm);  /* fail-fast, not MPI's default wedge-prone abort */
    MPI_Comm_rank(GizmoNodeComm, &GizmoNodeRankOfTask);
    MPI_Comm_size(GizmoNodeComm, &GizmoRanksThisNode);
    int is_node_lead = (GizmoNodeRankOfTask == 0) ? 1 : 0;
    MPI_Allreduce(&is_node_lead, &GizmoNodeCount, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Comm_split(MPI_COMM_WORLD, is_node_lead ? 0 : MPI_UNDEFINED, world_rank, &GizmoNodeLeaderComm);
    if(GizmoNodeLeaderComm != MPI_COMM_NULL) {
        gizmo_mpi_set_failfast_errhandler(GizmoNodeLeaderComm);
    }
    GizmoHierCommEnabled = (GizmoNodeCount > 1 && world_size > GizmoNodeCount) ? 1 : 0;

    int my_node_id = 0;
    if(GizmoNodeRankOfTask == 0 && GizmoNodeLeaderComm != MPI_COMM_NULL) {
        MPI_Comm_rank(GizmoNodeLeaderComm, &my_node_id);
    }
    MPI_Bcast(&my_node_id, 1, MPI_INT, 0, GizmoNodeComm);
    GizmoMyNodeId = my_node_id;

    GizmoHierContiguousNodes = 0;
    GizmoHierUniformPow2NodeSize = 0;
    if(GizmoHierCommEnabled) {
        int node_first = world_rank;
        MPI_Bcast(&node_first, 1, MPI_INT, 0, GizmoNodeComm);
        int local_ok = (world_rank == node_first + GizmoNodeRankOfTask) ? 1 : 0;
        int *first_arr = (int *) malloc((size_t) GizmoNodeCount * sizeof(int));
        int *size_arr  = (int *) malloc((size_t) GizmoNodeCount * sizeof(int));
        int alloc_ok_local = (first_arr != NULL && size_arr != NULL) ? 1 : 0;
        int alloc_ok_all = 0;
        MPI_Allreduce(&alloc_ok_local, &alloc_ok_all, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(alloc_ok_all) {
            if(GizmoNodeRankOfTask == 0) {
                MPI_Allgather(&node_first, 1, MPI_INT, first_arr, 1, MPI_INT, GizmoNodeLeaderComm);
                MPI_Allgather(&GizmoRanksThisNode, 1, MPI_INT, size_arr, 1, MPI_INT, GizmoNodeLeaderComm);
            }
            MPI_Bcast(first_arr, GizmoNodeCount, MPI_INT, 0, GizmoNodeComm);
            MPI_Bcast(size_arr, GizmoNodeCount, MPI_INT, 0, GizmoNodeComm);
            if(first_arr[0] != 0) {local_ok = 0;}
            for(int k = 0; k < GizmoNodeCount && local_ok; k++) {
                const int expected_next = (k + 1 < GizmoNodeCount) ? first_arr[k + 1] : world_size;
                if(size_arr[k] <= 0 || first_arr[k] + size_arr[k] != expected_next) {local_ok = 0;}
            }
            if(GizmoMyNodeId < 0 || GizmoMyNodeId >= GizmoNodeCount
               || first_arr[GizmoMyNodeId] != node_first
               || size_arr[GizmoMyNodeId] != GizmoRanksThisNode) {
                local_ok = 0;
            }
        } else {
            local_ok = 0;
        }
        int all_ok = 0;
        MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        if(all_ok) {
            GizmoNodeFirstRank = first_arr;
            GizmoNodeSize = size_arr;
            GizmoHierContiguousNodes = 1;
            int uniform = 1;
            const int r0 = size_arr[0];
            if(r0 < 2 || (r0 & (r0 - 1)) != 0
               || GizmoNodeCount < 2 || (GizmoNodeCount & (GizmoNodeCount - 1)) != 0) {
                uniform = 0;
            }
            for(int k = 1; k < GizmoNodeCount && uniform; k++) {
                if(size_arr[k] != r0) {uniform = 0;}
            }
            GizmoHierUniformPow2NodeSize = uniform;
        } else {
            free(first_arr);
            free(size_arr);
        }
    }

    int local_gpu_mpi = 0;
    if(gizmo_gpu_is_host_backend() == 0) {
#if defined(CRAY_MPICH_VERSION)
        const char *env = getenv("MPICH_GPU_SUPPORT_ENABLED");
        if(env && env[0] == '1' && env[1] == '\0') {local_gpu_mpi = 1;}
#elif defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
        if(MPIX_Query_cuda_support() == 1) {local_gpu_mpi = 1;}
#endif
    }
    MPI_Allreduce(&local_gpu_mpi, &GizmoMpiGpuDirectEnabled, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
}

int gizmo_mpi_gpu_direct_enabled(void)
{
    return GizmoMpiGpuDirectEnabled;
}

/** 2-level node-hierarchical Allgatherv on MPI_COMM_WORLD: intra-node MPI_Gatherv into the
    node leader's recvbuf slice, inter-node gizmo_mpi_allgatherv_typed on GizmoNodeLeaderComm
    (cutting inter-node traffic by RanksPerNode x with zero intra-node NIC contention), and
    intra-node byte-chunked MPI_Bcast. Bit-exact and zero extra payload buffer; returns 0 to
    fall back to the flat communicator path whenever topology/layout prerequisites are not met. */
int gizmo_mpi_allgatherv_hier_world_try(const void *sendbuf,
                                        void       *recvbuf,
                                        const int  *recvcounts,
                                        const int  *recvdispls,
                                        size_t      elem_size,
                                        MPI_Comm    comm,
                                        uint64_t    total_elems,
                                        uint64_t    total_bytes,
                                        int         nonzero_ranks)
{
    if(comm != MPI_COMM_WORLD || !GizmoHierContiguousNodes || GizmoNodeComm == MPI_COMM_NULL
       || GizmoNodeFirstRank == NULL || GizmoNodeSize == NULL) {
        return 0;
    }
    if(nonzero_ranks <= 1 || total_bytes < GIZMO_ALLGATHERV_HIER_MIN_BYTES
       || total_bytes == UINT64_MAX || total_elems > (uint64_t) INT_MAX) {
        return 0;
    }

    const int nnodes = GizmoNodeCount;
    const int nlocal = GizmoRanksThisNode;
    int stack_node[2048];
    int stack_local[512];
    int *heap_buf = NULL;
    int *node_counts = NULL, *node_displs = NULL;
    int *local_bcounts = NULL, *local_bdispls = NULL;
    int can_local = 1;
    if(nnodes <= 1024 && nlocal <= 256) {
        node_counts   = stack_node;
        node_displs   = stack_node + nnodes;
        local_bcounts = stack_local;
        local_bdispls = stack_local + nlocal;
    } else {
        const size_t need_ints = 2u * (size_t) nnodes + 2u * (size_t) nlocal;
        heap_buf = (int *) malloc(need_ints * sizeof(int));
        if(heap_buf != NULL) {
            node_counts   = heap_buf;
            node_displs   = heap_buf + nnodes;
            local_bcounts = node_displs + nnodes;
            local_bdispls = local_bcounts + nlocal;
        } else {
            can_local = 0;
        }
    }

    const uint64_t elem_u64 = (uint64_t) elem_size;
    uint64_t my_node_off_bytes = 0;
    uint64_t my_node_total_bytes = 0;
    int node_any_zero = 0;
    int node_nonzero = 0;
    if(can_local) {
        uint64_t run_elems = 0;
        for(int k = 0; k < nnodes && can_local; k++) {
            const int first = GizmoNodeFirstRank[k];
            const int nsz   = GizmoNodeSize[k];
            const uint64_t node_start_elems = run_elems;
            uint64_t node_elems = 0;
            for(int lr = 0; lr < nsz; lr++) {
                const int r = first + lr;
                const int rc_r = recvcounts[r];
                if(rc_r > 0 && (uint64_t) recvdispls[r] != run_elems) {
                    can_local = 0;
                    break;
                }
                node_elems += (uint64_t) rc_r;
                run_elems += (uint64_t) rc_r;
            }
            if(!can_local) {break;}
            if(node_elems == 0) {node_any_zero = 1;} else {node_nonzero++;}
            if(node_elems > (uint64_t) INT_MAX || node_start_elems > (uint64_t) INT_MAX) {
                can_local = 0;
                break;
            }
            const uint64_t node_bytes = (node_elems > UINT64_MAX / elem_u64) ? UINT64_MAX : (node_elems * elem_u64);
            if(node_bytes > (uint64_t) INT_MAX) {
                can_local = 0;
                break;
            }
            node_counts[k] = (int) node_elems;
            node_displs[k] = (int) node_start_elems;
            if(k == GizmoMyNodeId) {
                my_node_off_bytes   = node_start_elems * elem_u64;
                my_node_total_bytes = node_bytes;
            }
        }
        if(can_local && run_elems != total_elems) {can_local = 0;}
        /* Do not downgrade a power-of-2 flat recursive-doubling exchange into a linear
         * O(nnodes) ring on an uneven non-power-of-2 node count. */
        if(can_local) {
            int world_size = 0;
            MPI_Comm_size(MPI_COMM_WORLD, &world_size);
            const int world_is_pow2 = (world_size > 1 && (world_size & (world_size - 1)) == 0);
            const int nodes_is_pow2 = (nnodes > 1 && (nnodes & (nnodes - 1)) == 0);
            const int leader_would_ring = !nodes_is_pow2 && node_nonzero > 4
                                          && ((node_any_zero && total_bytes > GIZMO_ALLGATHERV_P2P_SPARSE_BYTES)
                                              || (total_bytes > (uint64_t) INT_MAX));
            if(world_is_pow2 && leader_would_ring) {can_local = 0;}
        }
    }

    int can_all = 0;
    int rc = MPI_Allreduce(&can_local, &can_all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    if(rc != MPI_SUCCESS) {
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_world_try: eligibility MPI_Allreduce failed");
    }
    if(!can_all) {
        free(heap_buf);
        return 0;
    }

    static const char dummy_byte = 0;
    const int in_place = (sendbuf == MPI_IN_PLACE);
    const int my_first = GizmoNodeFirstRank[GizmoMyNodeId];
    const int my_world_rank = my_first + GizmoNodeRankOfTask;

    /* Stage 1: intra-node gather into leader's contiguous node slice inside recvbuf. */
    if(my_node_total_bytes > 0) {
        int b_off = 0;
        for(int lr = 0; lr < nlocal; lr++) {
            const int bc = (int) ((uint64_t) recvcounts[my_first + lr] * elem_u64);
            local_bcounts[lr] = bc;
            local_bdispls[lr] = b_off;
            b_off += bc;
        }
        const int my_bytes = local_bcounts[GizmoNodeRankOfTask];
        if(GizmoNodeRankOfTask == 0) {
            char *node_dst = (char *) recvbuf + (size_t) my_node_off_bytes;
            if(in_place) {
                rc = MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                                 node_dst, local_bcounts, local_bdispls,
                                 MPI_BYTE, 0, GizmoNodeComm);
            } else {
                const void *sb = (my_bytes > 0) ? sendbuf : &dummy_byte;
                rc = MPI_Gatherv((void *) sb, my_bytes, MPI_BYTE,
                                 node_dst, local_bcounts, local_bdispls,
                                 MPI_BYTE, 0, GizmoNodeComm);
            }
        } else {
            const void *sb = &dummy_byte;
            if(my_bytes > 0) {
                sb = in_place
                         ? (const void *) ((const char *) recvbuf + (size_t) ((uint64_t) recvdispls[my_world_rank] * elem_u64))
                         : sendbuf;
            }
            rc = MPI_Gatherv((void *) sb, my_bytes, MPI_BYTE,
                             NULL, NULL, NULL,
                             MPI_BYTE, 0, GizmoNodeComm);
        }
        if(rc != MPI_SUCCESS) {
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_hier_world_try: intra-node MPI_Gatherv failed");
        }
    }

    /* Stage 2: inter-node Allgatherv across node leaders only (comm != MPI_COMM_WORLD). */
    if(GizmoNodeRankOfTask == 0) {
        gizmo_mpi_allgatherv_typed(MPI_IN_PLACE, 0, recvbuf,
                                   node_counts, node_displs,
                                   elem_size, GizmoNodeLeaderComm);
    }

    /* Stage 3: intra-node shared-memory broadcast of the complete gathered buffer. */
    gizmo_mpi_bcast_bytes((char *) recvbuf, total_bytes, 0, GizmoNodeComm);
    free(heap_buf);
    return 1;
}

/** Node-hierarchical in-place MPI_SUM allreduce for int arrays (zero scratch, bit-exact
    integer sum, communicator-wide gate safe on heterogeneous node layouts including
    singleton nodes, size_t-chunked <= INT_MAX). Falls back cleanly to flat MPI_Allreduce
    for small buffers or single-node / 1-rank-per-node runs. */
void gizmo_mpi_allreduce_sum_hier_int_inplace(int *buf, size_t count)
{
    if(count == 0) {return;}
    const size_t max_chunk = (size_t)INT_MAX;
    if(!GizmoHierCommEnabled || GizmoNodeComm == MPI_COMM_NULL || count < 16384u) {
        for(size_t off = 0; off < count; ) {
            const size_t rem = count - off;
            const int chunk = (int)((rem > max_chunk) ? max_chunk : rem);
            MPI_Allreduce(MPI_IN_PLACE, buf + off, chunk, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            off += (size_t)chunk;
        }
        return;
    }
    for(size_t off = 0; off < count; ) {
        const size_t rem = count - off;
        const int chunk = (int)((rem > max_chunk) ? max_chunk : rem);
        if(GizmoNodeRankOfTask == 0) {
            MPI_Reduce(MPI_IN_PLACE, buf + off, chunk, MPI_INT, MPI_SUM, 0, GizmoNodeComm);
            MPI_Allreduce(MPI_IN_PLACE, buf + off, chunk, MPI_INT, MPI_SUM, GizmoNodeLeaderComm);
        } else {
            MPI_Reduce(buf + off, NULL, chunk, MPI_INT, MPI_SUM, 0, GizmoNodeComm);
        }
        MPI_Bcast(buf + off, chunk, MPI_INT, 0, GizmoNodeComm);
        off += (size_t)chunk;
    }
}

/** Node-hierarchical in-place MPI_SUM allreduce for float arrays (zero scratch,
    communicator-wide gate safe on heterogeneous node layouts including singleton nodes,
    size_t-chunked <= INT_MAX). Cuts inter-node collective traffic by RanksPerNode x
    for large multi-node float reductions such as domain_sumCost_ex. */
void gizmo_mpi_allreduce_sum_hier_float_inplace(float *buf, size_t count)
{
    if(count == 0) {return;}
    const size_t max_chunk = (size_t)INT_MAX;
    if(!GizmoHierCommEnabled || GizmoNodeComm == MPI_COMM_NULL || count < 16384u) {
        for(size_t off = 0; off < count; ) {
            const size_t rem = count - off;
            const int chunk = (int)((rem > max_chunk) ? max_chunk : rem);
            MPI_Allreduce(MPI_IN_PLACE, buf + off, chunk, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            off += (size_t)chunk;
        }
        return;
    }
    for(size_t off = 0; off < count; ) {
        const size_t rem = count - off;
        const int chunk = (int)((rem > max_chunk) ? max_chunk : rem);
        if(GizmoNodeRankOfTask == 0) {
            MPI_Reduce(MPI_IN_PLACE, buf + off, chunk, MPI_FLOAT, MPI_SUM, 0, GizmoNodeComm);
            MPI_Allreduce(MPI_IN_PLACE, buf + off, chunk, MPI_FLOAT, MPI_SUM, GizmoNodeLeaderComm);
        } else {
            MPI_Reduce(buf + off, NULL, chunk, MPI_FLOAT, MPI_SUM, 0, GizmoNodeComm);
        }
        MPI_Bcast(buf + off, chunk, MPI_FLOAT, 0, GizmoNodeComm);
        off += (size_t)chunk;
    }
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
