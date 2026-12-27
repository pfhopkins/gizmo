/* mpi_alltoallv_typed.h — overflow-safe wrapper around MPI_Alltoallv.
 *
 * Background. Classic MPI_Alltoallv takes int* count/displ arrays. With
 * MPI_BYTE that means any per-peer payload above INT_MAX (2.1 GB) overflows
 * the count argument and the call aborts with MPI_ERR_COUNT.
 *
 * Fast paths:
 *  - gizmo_mpi_alltoallv_typed(): uses MPI_BYTE whenever all per-rank send and
 *    receive byte extents fit in 32-bit int, falling back lazily to
 *    MPI_Type_contiguous(elem_size, MPI_BYTE) only past INT_MAX (or if scratch
 *    allocation fails at > 2048 ranks). Keeping dense calls on MPI_BYTE avoids
 *    derived-datatype slow paths on Cray MPICH 9.1.0 while preserving exact MPI
 *    type-signature interoperability across ranks.
 *  - gizmo_mpi_alltoallv_p2p(): for spatially sparse exchanges (e.g. ghost
 *    exchange, ghost writeback, targeted LET patches), performs local O(NTask)
 *    count scans and posts non-blocking MPI_Irecv / MPI_Isend only for nonzero
 *    peers in cyclic peer order using MPI_BYTE with 1 GiB chunking past INT_MAX,
 *    avoiding zero-peer MPI traffic, idle-rank barriers, and MPI_Type_contiguous
 *    overhead. Admission-checked callers can pre-reserve request storage via
 *    gizmo_mpi_alltoallv_p2p_req_count() + gizmo_mpi_alltoallv_p2p_with_reqs(). */

#ifndef MPI_ALLTOALLV_TYPED_H
#define MPI_ALLTOALLV_TYPED_H

#include <limits.h>
#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "tags.h"

/* Fail-fast SSOT (core/gizmo_fatal.{h,cc}); forward-declared so this header is
 * self-contained. Matches the core/proto.h declaration. */
[[noreturn]] void gizmo_fatal_fast_exit(int code, const char *reason_static);

static constexpr uint64_t GIZMO_ALLTOALLV_P2P_CHUNK_BYTES = 1ULL << 30; /* 1 GiB <= INT_MAX */

static inline void gizmo_mpi_alltoallv_typed(const void *sendbuf,
                                             const int  *sendcount,
                                             const int  *senddisp,
                                             void       *recvbuf,
                                             const int  *recvcount,
                                             const int  *recvdisp,
                                             size_t      elem_size,
                                             MPI_Comm    comm)
{
    if(elem_size == 0) {return;}
    if(elem_size > (size_t) INT_MAX)
        gizmo_fatal_fast_exit(90009201, "gizmo_mpi_alltoallv_typed: elem_size exceeds INT_MAX");

    int ntask = 0, rc = MPI_SUCCESS;
    if((rc = MPI_Comm_size(comm, &ntask)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_typed: MPI_Comm_size failed");
    if(ntask <= 0) {return;}

    const uint64_t elem_u64 = (uint64_t) elem_size;
    uint64_t max_send_end = 0, max_recv_end = 0;
    uint64_t tot_send = 0, tot_recv = 0;
    for(int r = 0; r < ntask; r++)
    {
        if(sendcount[r] < 0 || recvcount[r] < 0
           || (sendcount[r] > 0 && senddisp[r] < 0)
           || (recvcount[r] > 0 && recvdisp[r] < 0))
            gizmo_fatal_fast_exit(90009202, "gizmo_mpi_alltoallv_typed: negative count or displacement");
        if(sendcount[r] > 0)
        {
            tot_send += (uint64_t) sendcount[r];
            const uint64_t end_e = (uint64_t) senddisp[r] + (uint64_t) sendcount[r];
            const uint64_t end_b = (end_e > UINT64_MAX / elem_u64) ? UINT64_MAX : (end_e * elem_u64);
            if(end_b > max_send_end) {max_send_end = end_b;}
        }
        if(recvcount[r] > 0)
        {
            tot_recv += (uint64_t) recvcount[r];
            const uint64_t end_e = (uint64_t) recvdisp[r] + (uint64_t) recvcount[r];
            const uint64_t end_b = (end_e > UINT64_MAX / elem_u64) ? UINT64_MAX : (end_e * elem_u64);
            if(end_b > max_recv_end) {max_recv_end = end_b;}
        }
    }

    static char dummy_byte = 0;
    void *sb = (tot_send > 0 && sendbuf != NULL) ? (void *) sendbuf : (void *) &dummy_byte;
    void *rb = (tot_recv > 0 && recvbuf != NULL) ? recvbuf : (void *) &dummy_byte;

    if(elem_size == 1)
    {
        if((rc = MPI_Alltoallv(sb, (int *) sendcount, (int *) senddisp, MPI_BYTE,
                               rb, (int *) recvcount, (int *) recvdisp, MPI_BYTE,
                               comm)) != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_typed: MPI_Alltoallv(byte) failed");
        return;
    }

    int stack_buf[4 * 2048];
    int *heap_buf = NULL;
    int *sc_b = NULL, *sd_b = NULL, *rc_b = NULL, *rd_b = NULL;
    if(max_send_end <= (uint64_t) INT_MAX && max_recv_end <= (uint64_t) INT_MAX)
    {
        if(ntask <= 2048)
        {
            sc_b = stack_buf;
            sd_b = sc_b + ntask;
            rc_b = sd_b + ntask;
            rd_b = rc_b + ntask;
        }
        else
        {
            heap_buf = (int *) malloc(4 * (size_t) ntask * sizeof(int));
            if(heap_buf != NULL)
            {
                sc_b = heap_buf;
                sd_b = sc_b + ntask;
                rc_b = sd_b + ntask;
                rd_b = rc_b + ntask;
            }
        }
    }

    if(sc_b != NULL)
    {
        for(int r = 0; r < ntask; r++)
        {
            sc_b[r] = (int) ((uint64_t) sendcount[r] * elem_u64);
            sd_b[r] = (sendcount[r] > 0) ? (int) ((uint64_t) senddisp[r] * elem_u64) : 0;
            rc_b[r] = (int) ((uint64_t) recvcount[r] * elem_u64);
            rd_b[r] = (recvcount[r] > 0) ? (int) ((uint64_t) recvdisp[r] * elem_u64) : 0;
        }
        if((rc = MPI_Alltoallv(sb, sc_b, sd_b, MPI_BYTE,
                               rb, rc_b, rd_b, MPI_BYTE,
                               comm)) != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_typed: MPI_Alltoallv(byte) failed");
        free(heap_buf);
        return;
    }

    /* Fallback for buffers whose byte offsets exceed INT_MAX (or >2048 ranks OOM on scratch). */
    MPI_Datatype t;
    if((rc = MPI_Type_contiguous((int) elem_size, MPI_BYTE, &t)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_typed: MPI_Type_contiguous failed");
    if((rc = MPI_Type_commit(&t)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_typed: MPI_Type_commit failed");
    if((rc = MPI_Alltoallv(sb, (int *) sendcount, (int *) senddisp, t,
                           rb, (int *) recvcount, (int *) recvdisp, t,
                           comm)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_typed: MPI_Alltoallv failed");
    if((rc = MPI_Type_free(&t)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_typed: MPI_Type_free failed");
}

/* Compute the exact MPI_Request count required by gizmo_mpi_alltoallv_p2p_with_reqs()
 * on this rank so admission-checked callers can pre-reserve request storage before
 * their collective all-rank check. Returns UINT64_MAX on invalid inputs or overflow. */
static inline uint64_t gizmo_mpi_alltoallv_p2p_req_count(const int *sendcount,
                                                         const int *recvcount,
                                                         size_t     elem_size,
                                                         MPI_Comm   comm)
{
    if(elem_size == 0) {return 0;}
    int ntask = 0, my_rank = 0;
    if(MPI_Comm_size(comm, &ntask) != MPI_SUCCESS || MPI_Comm_rank(comm, &my_rank) != MPI_SUCCESS)
        return UINT64_MAX;
    if(ntask <= 0) {return 0;}
    const uint64_t elem_u64 = (uint64_t) elem_size;
    const uint64_t max_elems = UINT64_MAX / elem_u64;
    uint64_t n_reqs = 0;
    for(int r = 0; r < ntask; r++)
    {
        if(sendcount[r] < 0 || recvcount[r] < 0) {return UINT64_MAX;}
        if(r == my_rank) {continue;}
        if(recvcount[r] > 0)
        {
            if((uint64_t) recvcount[r] > max_elems) {return UINT64_MAX;}
            const uint64_t rb = (uint64_t) recvcount[r] * elem_u64;
            n_reqs += (rb - 1ULL) / GIZMO_ALLTOALLV_P2P_CHUNK_BYTES + 1ULL;
        }
        if(sendcount[r] > 0)
        {
            if((uint64_t) sendcount[r] > max_elems) {return UINT64_MAX;}
            const uint64_t sb = (uint64_t) sendcount[r] * elem_u64;
            n_reqs += (sb - 1ULL) / GIZMO_ALLTOALLV_P2P_CHUNK_BYTES + 1ULL;
        }
    }
    return n_reqs;
}

/* Non-blocking point-to-point Alltoallv posting requests only for nonzero peers.
 * Uses MPI_BYTE with transparent 1 GiB chunking (relying on MPI strict FIFO
 * ordering per (src, dst, tag, comm) for multi-chunk peers) and cyclic peer
 * ordering to avoid NIC hot-spotting. Idle ranks with zero messages return
 * immediately without any collective sync. When ext_reqs_cap >= required
 * request count (or when required count <= 2048), zero heap allocations occur. */
static inline void gizmo_mpi_alltoallv_p2p_impl(const void  *sendbuf,
                                                const int   *sendcount,
                                                const int   *senddisp,
                                                void        *recvbuf,
                                                const int   *recvcount,
                                                const int   *recvdisp,
                                                size_t       elem_size,
                                                MPI_Comm     comm,
                                                MPI_Request *ext_reqs,
                                                size_t       ext_reqs_cap,
                                                const void  *alt_sendbuf,
                                                const int   *alt_senddisp,
                                                void        *alt_recvbuf,
                                                const int   *alt_recvdisp)
{
    if(elem_size == 0) {return;}
    int ntask = 0, my_rank = 0, rc = MPI_SUCCESS;
    if((rc = MPI_Comm_size(comm, &ntask)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_p2p: MPI_Comm_size failed");
    if((rc = MPI_Comm_rank(comm, &my_rank)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_p2p: MPI_Comm_rank failed");
    if(ntask <= 0) {return;}

    const uint64_t elem_u64 = (uint64_t) elem_size;
    const uint64_t max_elems = UINT64_MAX / elem_u64;
    uint64_t n_reqs = 0;
    uint64_t tot_send_pri = 0, tot_recv_pri = 0;
    uint64_t tot_send_alt = 0, tot_recv_alt = 0;
    for(int r = 0; r < ntask; r++)
    {
        if(sendcount[r] < 0 || recvcount[r] < 0)
            gizmo_fatal_fast_exit(90009203, "gizmo_mpi_alltoallv_p2p: negative count or displacement");
        const int use_alt_s = (r != my_rank && alt_sendbuf != NULL && alt_senddisp != NULL && alt_senddisp[r] >= 0);
        const int use_alt_r = (r != my_rank && alt_recvbuf != NULL && alt_recvdisp != NULL && alt_recvdisp[r] >= 0);
        const int sdisp = use_alt_s ? alt_senddisp[r] : senddisp[r];
        const int rdisp = use_alt_r ? alt_recvdisp[r] : recvdisp[r];
        if((sendcount[r] > 0 && sdisp < 0) || (recvcount[r] > 0 && rdisp < 0))
            gizmo_fatal_fast_exit(90009203, "gizmo_mpi_alltoallv_p2p: negative count or displacement");
        if(sendcount[r] > 0)
        {
            const uint64_t end_e = (uint64_t) sdisp + (uint64_t) sendcount[r];
            if(end_e > max_elems)
                gizmo_fatal_fast_exit(90009207, "gizmo_mpi_alltoallv_p2p: send byte extent overflows uint64");
            if(use_alt_s) {tot_send_alt += (uint64_t) sendcount[r];}
            else {tot_send_pri += (uint64_t) sendcount[r];}
        }
        if(recvcount[r] > 0)
        {
            const uint64_t end_e = (uint64_t) rdisp + (uint64_t) recvcount[r];
            if(end_e > max_elems)
                gizmo_fatal_fast_exit(90009208, "gizmo_mpi_alltoallv_p2p: recv byte extent overflows uint64");
            if(use_alt_r) {tot_recv_alt += (uint64_t) recvcount[r];}
            else {tot_recv_pri += (uint64_t) recvcount[r];}
        }
        if(r == my_rank) {continue;}
        if(recvcount[r] > 0)
        {
            const uint64_t rb = (uint64_t) recvcount[r] * elem_u64;
            n_reqs += (rb - 1ULL) / GIZMO_ALLTOALLV_P2P_CHUNK_BYTES + 1ULL;
        }
        if(sendcount[r] > 0)
        {
            const uint64_t sb = (uint64_t) sendcount[r] * elem_u64;
            n_reqs += (sb - 1ULL) / GIZMO_ALLTOALLV_P2P_CHUNK_BYTES + 1ULL;
        }
    }

    if((tot_send_pri > 0 && sendbuf == NULL) || (tot_recv_pri > 0 && recvbuf == NULL)
       || (tot_send_alt > 0 && alt_sendbuf == NULL) || (tot_recv_alt > 0 && alt_recvbuf == NULL))
        gizmo_fatal_fast_exit(90009209, "gizmo_mpi_alltoallv_p2p: null buffer with nonzero count");

    if(sendcount[my_rank] != recvcount[my_rank])
        gizmo_fatal_fast_exit(90009204, "gizmo_mpi_alltoallv_p2p: self sendcount != recvcount");
    if(sendcount[my_rank] > 0)
    {
        const size_t self_bytes = (size_t) ((uint64_t) sendcount[my_rank] * elem_u64);
        const char *ssrc = (const char *) sendbuf + (size_t) ((uint64_t) senddisp[my_rank] * elem_u64);
        char *rdst = (char *) recvbuf + (size_t) ((uint64_t) recvdisp[my_rank] * elem_u64);
        memmove(rdst, ssrc, self_bytes);
    }

    if(n_reqs == 0) {return;}
    if(n_reqs > (uint64_t) INT_MAX)
        gizmo_fatal_fast_exit(90009205, "gizmo_mpi_alltoallv_p2p: request count exceeds INT_MAX");

    MPI_Request stack_reqs[2048];
    MPI_Request *heap_reqs = NULL;
    MPI_Request *reqs = NULL;
    if(ext_reqs != NULL && (uint64_t) ext_reqs_cap >= n_reqs)
    {
        reqs = ext_reqs;
    }
    else if(n_reqs <= 2048)
    {
        reqs = stack_reqs;
    }
    else
    {
        heap_reqs = (MPI_Request *) malloc((size_t) n_reqs * sizeof(MPI_Request));
        if(heap_reqs == NULL)
            gizmo_fatal_fast_exit(90009206, "gizmo_mpi_alltoallv_p2p: request array malloc failed");
        reqs = heap_reqs;
    }

    int posted = 0;
    /* Post all receives first in cyclic peer order, then all sends, so no peer pair can deadlock. */
    for(int d = 1; d < ntask; d++)
    {
        const int peer = (my_rank + d) % ntask;
        if(recvcount[peer] <= 0) {continue;}
        const uint64_t total = (uint64_t) recvcount[peer] * elem_u64;
        const int use_alt = (alt_recvbuf != NULL && alt_recvdisp != NULL && alt_recvdisp[peer] >= 0);
        char *base = use_alt
            ? ((char *) alt_recvbuf + (size_t) ((uint64_t) alt_recvdisp[peer] * elem_u64))
            : ((char *) recvbuf + (size_t) ((uint64_t) recvdisp[peer] * elem_u64));
        uint64_t off = 0;
        while(off < total)
        {
            const uint64_t rem = total - off;
            const int chunk = (rem > GIZMO_ALLTOALLV_P2P_CHUNK_BYTES) ? (int) GIZMO_ALLTOALLV_P2P_CHUNK_BYTES : (int) rem;
            if((rc = MPI_Irecv(base + (size_t) off, chunk, MPI_BYTE, peer, TAG_ALLTOALLV_P2P, comm, &reqs[posted++])) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_p2p: MPI_Irecv failed");
            off += (uint64_t) chunk;
        }
    }
    for(int d = 1; d < ntask; d++)
    {
        const int peer = (my_rank + d) % ntask;
        if(sendcount[peer] <= 0) {continue;}
        const uint64_t total = (uint64_t) sendcount[peer] * elem_u64;
        const int use_alt = (alt_sendbuf != NULL && alt_senddisp != NULL && alt_senddisp[peer] >= 0);
        const char *base = use_alt
            ? ((const char *) alt_sendbuf + (size_t) ((uint64_t) alt_senddisp[peer] * elem_u64))
            : ((const char *) sendbuf + (size_t) ((uint64_t) senddisp[peer] * elem_u64));
        uint64_t off = 0;
        while(off < total)
        {
            const uint64_t rem = total - off;
            const int chunk = (rem > GIZMO_ALLTOALLV_P2P_CHUNK_BYTES) ? (int) GIZMO_ALLTOALLV_P2P_CHUNK_BYTES : (int) rem;
            if((rc = MPI_Isend((void *) (base + (size_t) off), chunk, MPI_BYTE, peer, TAG_ALLTOALLV_P2P, comm, &reqs[posted++])) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_p2p: MPI_Isend failed");
            off += (uint64_t) chunk;
        }
    }

    if((rc = MPI_Waitall(posted, reqs, MPI_STATUSES_IGNORE)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_alltoallv_p2p: MPI_Waitall failed");
    free(heap_reqs);
}

static inline void gizmo_mpi_alltoallv_p2p_with_reqs(const void  *sendbuf,
                                                     const int   *sendcount,
                                                     const int   *senddisp,
                                                     void        *recvbuf,
                                                     const int   *recvcount,
                                                     const int   *recvdisp,
                                                     size_t       elem_size,
                                                     MPI_Comm     comm,
                                                     MPI_Request *ext_reqs,
                                                     size_t       ext_reqs_cap)
{
    gizmo_mpi_alltoallv_p2p_impl(sendbuf, sendcount, senddisp,
                                 recvbuf, recvcount, recvdisp,
                                 elem_size, comm, ext_reqs, ext_reqs_cap,
                                 NULL, NULL, NULL, NULL);
}

static inline void gizmo_mpi_alltoallv_p2p_hybrid(const void *sendbuf,
                                                  const int  *sendcount,
                                                  const int  *senddisp,
                                                  const void *alt_sendbuf,
                                                  const int  *alt_senddisp,
                                                  void       *recvbuf,
                                                  const int  *recvcount,
                                                  const int  *recvdisp,
                                                  void       *alt_recvbuf,
                                                  const int  *alt_recvdisp,
                                                  size_t      elem_size,
                                                  MPI_Comm    comm)
{
    gizmo_mpi_alltoallv_p2p_impl(sendbuf, sendcount, senddisp,
                                 recvbuf, recvcount, recvdisp,
                                 elem_size, comm, NULL, 0,
                                 alt_sendbuf, alt_senddisp,
                                 alt_recvbuf, alt_recvdisp);
}

static inline void gizmo_mpi_alltoallv_p2p(const void *sendbuf,
                                           const int  *sendcount,
                                           const int  *senddisp,
                                           void       *recvbuf,
                                           const int  *recvcount,
                                           const int  *recvdisp,
                                           size_t      elem_size,
                                           MPI_Comm    comm)
{
    gizmo_mpi_alltoallv_p2p_impl(sendbuf, sendcount, senddisp,
                                 recvbuf, recvcount, recvdisp,
                                 elem_size, comm, NULL, 0,
                                 NULL, NULL, NULL, NULL);
}

#endif /* MPI_ALLTOALLV_TYPED_H */
