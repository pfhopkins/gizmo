/* mpi_allgatherv_chunked.h — overflow-safe wrapper around MPI_Allgatherv.
 *
 * Small calls (<= 64 KiB), dense calls on non-power-of-2 communicators (within
 * INT_MAX bytes), and medium dense calls (<= 4 MiB) use a single native
 * MPI_Allgatherv with MPI_BYTE whenever byte counts and displacements fit in
 * 32-bit int, falling back lazily to a contiguous derived datatype only when a
 * byte offset exceeds INT_MAX (or a rank-local scratch allocation fails at
 * >2048 ranks; n * elem_size entries of MPI_BYTE have the same MPI type
 * signature as n entries of MPI_Type_contiguous(elem_size, MPI_BYTE)).
 *
 * Larger dense power-of-2 calls (> 4 MiB), sparse calls (> 64 KiB with any
 * zero-count rank), and > INT_MAX-byte calls use:
 *  - For dense or sparse MPI_COMM_WORLD calls (> 4 MiB, <= 512 MiB) on power-of-2
 *    total rank counts with uniform multi-node power-of-2 node counts and
 *    contiguous prefix-sum layouts on Linux, a striped hierarchical node-shared
 *    route (gizmo_mpi_allgatherv_hier_shm in mpi_util.cc): eagerly reserved anonymous Linux memfd + mmap gather
 *    verified across peers via fstat(dev, ino, size), striped log2(N_nodes)
 *    inter-node recursive doubling across all local ranks/NICs, and local
 *    memcpy out. Retains up to one 512 MiB shared-memory mapping per node until
 *    gizmo_mpi_allgatherv_hier_finalize() at shutdown, or releases it earlier when
 *    headroom admission fails or cooldown falls back to flat recursive doubling.
 *  - Otherwise, byte-chunked point-to-point / broadcast paths over MPI_BYTE:
 *    single-contributor and <= 4-contributor MPI_Bcast, log2(P)-step in-place
 *    MPI_Sendrecv recursive doubling for power-of-2 communicators with
 *    contiguous prefix-sum layouts, and a zero-scratch ring fallback for
 *    arbitrary communicators or non-contiguous layouts. This avoids Cray MPICH
 *    9.1.0's MPI_Allgatherv regressions on zero-count/large exchanges while
 *    matching optimal O(log P) latency and full NIC bandwidth, with transparent
 *    1 GiB chunking past INT_MAX bytes. */

#ifndef MPI_ALLGATHERV_CHUNKED_H
#define MPI_ALLGATHERV_CHUNKED_H

#include <limits.h>
#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tags.h"

/* Fail-fast SSOT (core/gizmo_fatal.{h,cc}); matches mpi_alltoallv_typed.h and
 * core/gizmo_fatal.cc:128-146 (never touch MPI again after an MPI error). */
[[noreturn]] void gizmo_fatal_fast_exit(int code, const char *reason_static);

/* Striped hierarchical node-shared recursive doubling for large contiguous MPI_COMM_WORLD
 * Allgatherv calls (defined in system/mpi_util.cc; avoids 8x intra-node duplicate NIC traffic
 * while striping inter-node transfers across all ppn ranks to saturate all node NICs).
 * Returns 1 if completed collectively, 0 if caller should run flat P2P recursive doubling. */
int gizmo_mpi_allgatherv_hier_shm(const void *sendbuf,
                                  void *recvbuf,
                                  const uint64_t *prefix_bytes,
                                  int ntask,
                                  int my_rank,
                                  MPI_Comm comm);
/* Release any retained hierarchical shared-memory window before large non-SHM
 * allocations or fallbacks. COLLECTIVE across all ranks on every participating
 * node (enters a node barrier after munmap whenever a mapping is held; no-op
 * with zero barrier when no mapping is retained). */
void gizmo_mpi_allgatherv_hier_release_retained(void);
void gizmo_mpi_allgatherv_hier_finalize(void);

static constexpr uint64_t GIZMO_ALLGATHERV_P2P_DENSE_BYTES    = 4ULL * 1024ULL * 1024ULL;
static constexpr uint64_t GIZMO_ALLGATHERV_P2P_SPARSE_BYTES   = 64ULL * 1024ULL;
static constexpr uint64_t GIZMO_ALLGATHERV_P2P_CHUNK_BYTES    = 1ULL << 30; /* 1 GiB <= INT_MAX */
static constexpr uint64_t GIZMO_ALLGATHERV_HIER_SHM_MAX_BYTES = 512ULL * 1024ULL * 1024ULL;

static inline void gizmo_mpi_allgatherv_ensure_elem_type(MPI_Datatype *elem_type, size_t elem_size)
{
    if(*elem_type != MPI_DATATYPE_NULL) {return;}
    int rc = MPI_SUCCESS;
    if((rc = MPI_Type_contiguous((int) elem_size, MPI_BYTE, elem_type)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_contiguous failed");
    if((rc = MPI_Type_commit(elem_type)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_commit failed");
}

static inline void gizmo_mpi_bcast_bytes(char *buf, uint64_t len, int root, MPI_Comm comm)
{
    uint64_t done = 0;
    int rc = MPI_SUCCESS;
    while(done < len)
    {
        const uint64_t rem = len - done;
        const int bc = (rem > GIZMO_ALLGATHERV_P2P_CHUNK_BYTES) ? (int) GIZMO_ALLGATHERV_P2P_CHUNK_BYTES : (int) rem;
        if((rc = MPI_Bcast(buf + (size_t) done, bc, MPI_BYTE, root, comm)) != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Bcast failed");
        done += (uint64_t) bc;
    }
}

static inline void gizmo_mpi_sendrecv_bytes(const char *sbuf,
                                            uint64_t    slen,
                                            int         dst,
                                            char       *rbuf,
                                            uint64_t    rlen,
                                            int         src,
                                            int         tag,
                                            MPI_Comm    comm)
{
    uint64_t sent = 0, recvd = 0;
    int rc = MPI_SUCCESS;
    while(sent < slen || recvd < rlen)
    {
        const uint64_t srem = slen - sent;
        const uint64_t rrem = rlen - recvd;
        const int sc = (srem > GIZMO_ALLGATHERV_P2P_CHUNK_BYTES) ? (int) GIZMO_ALLGATHERV_P2P_CHUNK_BYTES : (int) srem;
        const int rcnt = (rrem > GIZMO_ALLGATHERV_P2P_CHUNK_BYTES) ? (int) GIZMO_ALLGATHERV_P2P_CHUNK_BYTES : (int) rrem;
        if(sc > 0 && rcnt > 0)
        {
            if((rc = MPI_Sendrecv((void *) (sbuf + (size_t) sent), sc, MPI_BYTE, dst, tag,
                                  rbuf + (size_t) recvd, rcnt, MPI_BYTE, src, tag,
                                  comm, MPI_STATUS_IGNORE)) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Sendrecv failed");
        }
        else if(sc > 0)
        {
            if((rc = MPI_Send((void *) (sbuf + (size_t) sent), sc, MPI_BYTE, dst, tag, comm)) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Send failed");
        }
        else if(rcnt > 0)
        {
            if((rc = MPI_Recv(rbuf + (size_t) recvd, rcnt, MPI_BYTE, src, tag, comm, MPI_STATUS_IGNORE)) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Recv failed");
        }
        sent += (uint64_t) sc;
        recvd += (uint64_t) rcnt;
    }
}

static inline void gizmo_mpi_allgatherv_typed(const void *sendbuf,
                                              int         sendcount,
                                              void       *recvbuf,
                                              const int  *recvcounts,
                                              const int  *recvdispls,
                                              size_t      elem_size,
                                              MPI_Comm    comm)
{
    if(elem_size == 0) {return;}
    if(elem_size > (size_t) INT_MAX)
        gizmo_fatal_fast_exit(90009101, "gizmo_mpi_allgatherv_typed: elem_size exceeds INT_MAX");

    int ntask = 0, my_rank = 0, rc = MPI_SUCCESS;
    if((rc = MPI_Comm_size(comm, &ntask)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Comm_size failed");
    if((rc = MPI_Comm_rank(comm, &my_rank)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Comm_rank failed");
    if(ntask <= 0) {return;}

    const int in_place = (sendbuf == MPI_IN_PLACE);
    if(!in_place && sendcount < 0)
        gizmo_fatal_fast_exit(90009102, "gizmo_mpi_allgatherv_typed: negative sendcount");

    const uint64_t elem_u64 = (uint64_t) elem_size;
    uint64_t total_elems = 0;
    uint64_t max_byte_end = 0;
    int any_zero = 0;
    int nonzero_ranks = 0;
    int only_rank = -1;
    for(int r = 0; r < ntask; r++)
    {
        if(recvcounts[r] < 0 || (recvcounts[r] > 0 && recvdispls[r] < 0))
            gizmo_fatal_fast_exit(90009103, "gizmo_mpi_allgatherv_typed: negative count or displacement");
        if(recvcounts[r] == 0)
        {
            any_zero = 1;
        }
        else
        {
            nonzero_ranks++;
            only_rank = r;
            total_elems += (uint64_t) recvcounts[r];
            const uint64_t end_elem = (uint64_t) recvdispls[r] + (uint64_t) recvcounts[r];
            const uint64_t end_byte = (end_elem > UINT64_MAX / elem_u64) ? UINT64_MAX : (end_elem * elem_u64);
            if(end_byte > max_byte_end) {max_byte_end = end_byte;}
        }
    }
    if(!in_place && sendcount != recvcounts[my_rank])
        gizmo_fatal_fast_exit(90009104, "gizmo_mpi_allgatherv_typed: sendcount != recvcounts[my_rank]");
    if(total_elems == 0) {return;}

    const uint64_t total_bytes = (total_elems > UINT64_MAX / elem_u64) ? UINT64_MAX : (total_elems * elem_u64);
    /* Rank-uniform oversized MPI_COMM_WORLD gather (> 512 MiB): release any retained
     * node-shared mapping synchronously BEFORE route selection or touching recvbuf. */
    if(comm == MPI_COMM_WORLD && total_bytes > GIZMO_ALLGATHERV_HIER_SHM_MAX_BYTES)
        gizmo_mpi_allgatherv_hier_release_retained();
    const int is_pow2 = ((ntask & (ntask - 1)) == 0);
    /* Routing depends strictly on recvcounts[] and ntask, which MPI requires all ranks to agree on.
     * Dense non-power-of-2 calls within INT_MAX stay on native MPI_Allgatherv to avoid O(P) ring fallback. */
    const int use_p2p = (ntask > 1) && ((any_zero && total_bytes > GIZMO_ALLGATHERV_P2P_SPARSE_BYTES)
                                        || (is_pow2 && total_bytes > GIZMO_ALLGATHERV_P2P_DENSE_BYTES)
                                        || (total_bytes > (uint64_t) INT_MAX));

    static const char dummy_byte = 0;

    if(!use_p2p)
    {
        MPI_Datatype elem_type = MPI_DATATYPE_NULL;
        int stack_buf[4096];
        int *heap_buf = NULL;
        int *sc_counts = NULL;
        int *sc_displs = NULL;

        if(elem_size > 1 && max_byte_end <= (uint64_t) INT_MAX)
        {
            if(ntask <= 2048)
            {
                sc_counts = stack_buf;
                sc_displs = stack_buf + ntask;
            }
            else
            {
                heap_buf = (int *) malloc(2 * (size_t) ntask * sizeof(int));
                if(heap_buf != NULL)
                {
                    sc_counts = heap_buf;
                    sc_displs = heap_buf + ntask;
                }
            }
        }

        if(elem_size == 1)
        {
            if(in_place)
            {
                if((rc = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                                        recvbuf, (int *) recvcounts, (int *) recvdispls,
                                        MPI_BYTE, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Allgatherv(in_place, byte) failed");
            }
            else
            {
                const void *sb = (sendcount > 0) ? sendbuf : &dummy_byte;
                if((rc = MPI_Allgatherv((void *) sb, sendcount, MPI_BYTE,
                                        recvbuf, (int *) recvcounts, (int *) recvdispls,
                                        MPI_BYTE, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Allgatherv(byte) failed");
            }
        }
        else if(sc_counts != NULL)
        {
            for(int r = 0; r < ntask; r++)
            {
                sc_counts[r] = (int) ((uint64_t) recvcounts[r] * elem_u64);
                sc_displs[r] = (recvcounts[r] > 0) ? (int) ((uint64_t) recvdispls[r] * elem_u64) : 0;
            }
            if(in_place)
            {
                if((rc = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                                        recvbuf, sc_counts, sc_displs,
                                        MPI_BYTE, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Allgatherv(in_place, byte) failed");
            }
            else
            {
                const int send_bytes = (int) ((uint64_t) sendcount * elem_u64);
                const void *sb = (send_bytes > 0) ? sendbuf : &dummy_byte;
                if((rc = MPI_Allgatherv((void *) sb, send_bytes, MPI_BYTE,
                                        recvbuf, sc_counts, sc_displs,
                                        MPI_BYTE, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Allgatherv(byte) failed");
            }
        }
        else
        {
            gizmo_mpi_allgatherv_ensure_elem_type(&elem_type, elem_size);
            if(in_place)
            {
                if((rc = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                                        recvbuf, (int *) recvcounts, (int *) recvdispls,
                                        elem_type, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Allgatherv(in_place) failed");
            }
            else
            {
                const void *sb = (sendcount > 0) ? sendbuf : &dummy_byte;
                if((rc = MPI_Allgatherv((void *) sb, sendcount, elem_type,
                                        recvbuf, (int *) recvcounts, (int *) recvdispls,
                                        elem_type, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Allgatherv failed");
            }
        }

        free(heap_buf);
        if(elem_type != MPI_DATATYPE_NULL)
        {
            if((rc = MPI_Type_free(&elem_type)) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_free failed");
        }
        return;
    }

    /* Seed own slice into recvbuf ONLY once a flat/broadcast/ring route is chosen (NOT
     * before hierarchical SHM admission, which may release an old mapping first and copies
     * directly from sendbuf on out-of-place gathers without faulting recvbuf early). */
    auto seed_own_slice = [&]() {
        if(!in_place && recvcounts[my_rank] > 0)
        {
            const uint64_t my_bytes = (uint64_t) recvcounts[my_rank] * elem_u64;
            char *my_dst = (char *) recvbuf + (size_t) ((uint64_t) recvdispls[my_rank] * elem_u64);
            memmove(my_dst, sendbuf, (size_t) my_bytes);
        }
    };

    /* Single-contributor fast path: one byte-chunked MPI_Bcast avoids all ring/doubling hops. */
    if(nonzero_ranks == 1)
    {
        seed_own_slice();
        const uint64_t r_bytes = (uint64_t) recvcounts[only_rank] * elem_u64;
        char *dst = (char *) recvbuf + (size_t) ((uint64_t) recvdispls[only_rank] * elem_u64);
        gizmo_mpi_bcast_bytes(dst, r_bytes, only_rank, comm);
        return;
    }

    /* Power-of-2 communicators with contiguous prefix-sum layouts run in log2(P) in-place steps. */
    if(is_pow2)
    {
        int is_contig_local = (total_bytes != UINT64_MAX) ? 1 : 0;
        if(is_contig_local)
        {
            uint64_t run_elems = 0;
            for(int r = 0; r < ntask; r++)
            {
                if(recvcounts[r] > 0 && (uint64_t) recvdispls[r] != run_elems)
                {
                    is_contig_local = 0;
                    break;
                }
                run_elems += (uint64_t) recvcounts[r];
            }
        }

        uint64_t stack_prefix[2049];
        uint64_t *heap_prefix = NULL;
        uint64_t *prefix_bytes = NULL;
        if(is_contig_local)
        {
            if(ntask <= 2048)
            {
                prefix_bytes = stack_prefix;
            }
            else
            {
                heap_prefix = (uint64_t *) malloc((size_t) (ntask + 1) * sizeof(uint64_t));
                prefix_bytes = heap_prefix;
            }
        }

        int can_rd_local = (is_contig_local && prefix_bytes != NULL) ? 1 : 0;
        int can_rd_all = 0;
        if((rc = MPI_Allreduce(&can_rd_local, &can_rd_all, 1, MPI_INT, MPI_LAND, comm)) != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: rd check MPI_Allreduce failed");

        if(can_rd_all)
        {
            prefix_bytes[0] = 0;
            for(int r = 0; r < ntask; r++)
                prefix_bytes[r + 1] = prefix_bytes[r] + (uint64_t) recvcounts[r] * elem_u64;

            if(gizmo_mpi_allgatherv_hier_shm(sendbuf, recvbuf, prefix_bytes, ntask, my_rank, comm))
            {
                free(heap_prefix);
                return;
            }

            seed_own_slice();
            for(unsigned int mask = 1U; mask < (unsigned int) ntask; mask <<= 1)
            {
                const int peer = (int) ((unsigned int) my_rank ^ mask);
                const int my_lo = (int) ((unsigned int) my_rank & ~(mask - 1U));
                const int my_hi = my_lo + (int) mask;
                const int peer_lo = (int) ((unsigned int) peer & ~(mask - 1U));
                const int peer_hi = peer_lo + (int) mask;
                const uint64_t send_off = prefix_bytes[my_lo];
                const uint64_t send_len = prefix_bytes[my_hi] - send_off;
                const uint64_t recv_off = prefix_bytes[peer_lo];
                const uint64_t recv_len = prefix_bytes[peer_hi] - recv_off;
                const char *sptr = (send_len > 0) ? ((const char *) recvbuf + (size_t) send_off) : &dummy_byte;
                char *rptr = (recv_len > 0) ? ((char *) recvbuf + (size_t) recv_off) : NULL;
                gizmo_mpi_sendrecv_bytes(sptr, send_len, peer, rptr, recv_len, peer, TAG_ALLGATHERV_P2P, comm);
            }
            free(heap_prefix);
            return;
        }
        free(heap_prefix);
        /* If prefix allocation failed or layout fell back out of recursive doubling on
         * MPI_COMM_WORLD, release any retained shared-memory mapping collectively before
         * the broadcast/ring fallback begins touching destination receive pages. */
        if(comm == MPI_COMM_WORLD)
            gizmo_mpi_allgatherv_hier_release_retained();
    }

    /* Few-contributor sparse fallback: bounded broadcasts beat P-1 ring hops on large non-pow2 comms. */
    seed_own_slice();
    if(nonzero_ranks <= 4)
    {
        for(int r = 0; r < ntask; r++)
        {
            if(recvcounts[r] <= 0) {continue;}
            const uint64_t r_bytes = (uint64_t) recvcounts[r] * elem_u64;
            char *dst = (char *) recvbuf + (size_t) ((uint64_t) recvdispls[r] * elem_u64);
            gizmo_mpi_bcast_bytes(dst, r_bytes, r, comm);
        }
        return;
    }

    /* General zero-scratch ring for arbitrary communicators or non-contiguous receive layouts. */
    const int next_rank = (my_rank + 1) % ntask;
    const int prev_rank = (my_rank + ntask - 1) % ntask;
    for(int step = 0; step < ntask - 1; step++)
    {
        const int send_idx = (my_rank - step + ntask) % ntask;
        const int recv_idx = (my_rank - step - 1 + ntask) % ntask;
        const uint64_t send_len = (uint64_t) recvcounts[send_idx] * elem_u64;
        const uint64_t recv_len = (uint64_t) recvcounts[recv_idx] * elem_u64;
        const char *sptr = (send_len > 0)
                               ? ((const char *) recvbuf + (size_t) ((uint64_t) recvdispls[send_idx] * elem_u64))
                               : &dummy_byte;
        char *rptr = (recv_len > 0)
                         ? ((char *) recvbuf + (size_t) ((uint64_t) recvdispls[recv_idx] * elem_u64))
                         : NULL;
        gizmo_mpi_sendrecv_bytes(sptr, send_len, next_rank, rptr, recv_len, prev_rank, TAG_ALLGATHERV_P2P, comm);
    }
}

#endif /* MPI_ALLGATHERV_CHUNKED_H */
