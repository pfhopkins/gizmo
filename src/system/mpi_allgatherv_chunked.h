/* mpi_allgatherv_chunked.h — overflow-safe, chunked wrapper around MPI_Allgatherv.
 *
 * Uses MPI_BYTE whenever byte counts and displacements fit in 32-bit int
 * (shifting the receive base per chunk so contiguous prefix-sum buffers stay on
 * the MPI_BYTE fast path well past 2 GiB), falling back lazily to a contiguous
 * derived datatype only when a byte span genuinely exceeds INT_MAX (or a local
 * scratch allocation fails at >2048 ranks on an unchunked call; MPI_BYTE and
 * MPI_Type_contiguous(elem_size, MPI_BYTE) have identical MPI type signatures).
 * This avoids Cray MPICH 9.1.0's derived-datatype slowdown on MPI_Allgatherv
 * while keeping the fail-fast MPI error contract of mpi_alltoallv_typed.h.
 *
 * When the aggregate payload exceeds 8 MiB, partitions ranks into contiguous
 * chunks of at most 8 MiB each (and uses MPI_Bcast for any single rank whose
 * own contribution exceeds 8 MiB). This avoids large-collective regressions on
 * multi-hundred-node MPI stacks (e.g., Cray MPICH 9.1.0 at 1,024 ranks, where
 * MPI_Allgatherv above 16 MiB with sparse/zero rank-0 counts drops ~500x to
 * 0.29 MB/s) while using a single data collective on small/medium exchanges. */

#ifndef MPI_ALLGATHERV_CHUNKED_H
#define MPI_ALLGATHERV_CHUNKED_H

#include <limits.h>
#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Fail-fast SSOT (core/gizmo_fatal.{h,cc}); matches mpi_alltoallv_typed.h and
 * core/gizmo_fatal.cc:128-146 (never touch MPI again after an MPI error). */
[[noreturn]] void gizmo_fatal_fast_exit(int code, const char *reason_static);

static constexpr uint64_t GIZMO_ALLGATHERV_CHUNK_MAX_BYTES = 8ULL * 1024ULL * 1024ULL;

static inline void gizmo_mpi_allgatherv_ensure_elem_type(MPI_Datatype *elem_type, size_t elem_size)
{
    if(*elem_type != MPI_DATATYPE_NULL) {return;}
    int rc = MPI_SUCCESS;
    if((rc = MPI_Type_contiguous((int) elem_size, MPI_BYTE, elem_type)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_contiguous failed");
    if((rc = MPI_Type_commit(elem_type)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_commit failed");
}

static inline void gizmo_mpi_allgatherv_bcast_rank(const void   *sendbuf,
                                                   int           in_place,
                                                   int           my_rank,
                                                   int           root,
                                                   void         *recvbuf,
                                                   int           count,
                                                   int           displ,
                                                   size_t        elem_size,
                                                   MPI_Datatype *elem_type,
                                                   MPI_Comm      comm)
{
    const uint64_t r_bytes = (uint64_t) count * (uint64_t) elem_size;
    char *dst = (char *) recvbuf + (size_t) displ * elem_size;
    if(!in_place && my_rank == root)
        memmove(dst, sendbuf, (size_t) r_bytes);
    int rc = MPI_SUCCESS;
    if(r_bytes <= (uint64_t) INT_MAX)
    {
        if((rc = MPI_Bcast(dst, (int) r_bytes, MPI_BYTE, root, comm)) != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Bcast(byte) failed");
    }
    else
    {
        gizmo_mpi_allgatherv_ensure_elem_type(elem_type, elem_size);
        if((rc = MPI_Bcast(dst, count, *elem_type, root, comm)) != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Bcast failed");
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
    for(int r = 0; r < ntask; r++)
    {
        if(recvcounts[r] < 0 || (recvcounts[r] > 0 && recvdispls[r] < 0))
            gizmo_fatal_fast_exit(90009103, "gizmo_mpi_allgatherv_typed: negative count or displacement");
        if(recvcounts[r] > 0)
        {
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
    /* do_chunked depends strictly on recvcounts[] and ntask, which MPI requires all ranks to agree on. */
    const int do_chunked = (total_bytes > GIZMO_ALLGATHERV_CHUNK_MAX_BYTES && ntask > 1);

    static const char dummy_byte = 0;
    MPI_Datatype elem_type = MPI_DATATYPE_NULL;
    int chunk_oom = 0;
    int stack_buf[4096];
    int *heap_buf = NULL;
    int *sc_counts = NULL;
    int *sc_displs = NULL;

    if(do_chunked)
    {
        if(ntask <= 2048)
        {
            sc_counts = stack_buf;
            sc_displs = stack_buf + ntask;
        }
        else
        {
            heap_buf = (int *) malloc(2 * (size_t) ntask * sizeof(int));
            int fail_local = (heap_buf == NULL) ? 1 : 0;
            int fail_any = 0;
            if((rc = MPI_Allreduce(&fail_local, &fail_any, 1, MPI_INT, MPI_MAX, comm)) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: alloc MPI_Allreduce failed");
            if(fail_any)
            {
                free(heap_buf);
                heap_buf = NULL;
                chunk_oom = 1;
            }
            else
            {
                sc_counts = heap_buf;
                sc_displs = heap_buf + ntask;
            }
        }
    }
    else if(elem_size > 1 && max_byte_end <= (uint64_t) INT_MAX)
    {
        /* Rank-local scratch for MPI_BYTE conversion; no collective here so rank-local
         * displacements or OOM cannot split the collective sequence. */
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

    if(!do_chunked)
    {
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
    }
    else if(chunk_oom)
    {
        /* Zero-scratch fallback for >2048 ranks on OOM: avoids re-entering a >8 MiB MPI_Allgatherv. */
        for(int r = 0; r < ntask; r++)
        {
            if(recvcounts[r] <= 0) {continue;}
            gizmo_mpi_allgatherv_bcast_rank(sendbuf, in_place, my_rank, r,
                                            recvbuf, recvcounts[r], recvdispls[r],
                                            elem_size, &elem_type, comm);
        }
    }
    else
    {
        int r = 0;
        while(r < ntask)
        {
            while(r < ntask && recvcounts[r] == 0) {r++;}
            if(r >= ntask) {break;}

            const uint64_t r_bytes = (uint64_t) recvcounts[r] * elem_u64;
            if(r_bytes > GIZMO_ALLGATHERV_CHUNK_MAX_BYTES)
            {
                gizmo_mpi_allgatherv_bcast_rank(sendbuf, in_place, my_rank, r,
                                                recvbuf, recvcounts[r], recvdispls[r],
                                                elem_size, &elem_type, comm);
                r++;
                continue;
            }

            int r_lo = r, r_hi = r;
            uint64_t chunk_bytes = 0;
            uint64_t min_elem = UINT64_MAX;
            uint64_t max_end_elem = 0;
            while(r_hi < ntask)
            {
                const uint64_t add_bytes = (uint64_t) recvcounts[r_hi] * elem_u64;
                if(add_bytes > 0 && chunk_bytes + add_bytes > GIZMO_ALLGATHERV_CHUNK_MAX_BYTES) {break;}
                if(recvcounts[r_hi] > 0)
                {
                    const uint64_t d = (uint64_t) recvdispls[r_hi];
                    const uint64_t e = d + (uint64_t) recvcounts[r_hi];
                    if(d < min_elem) {min_elem = d;}
                    if(e > max_end_elem) {max_end_elem = e;}
                }
                chunk_bytes += add_bytes;
                r_hi++;
            }

            const uint64_t span_elems = max_end_elem - min_elem;
            const uint64_t span_bytes = (span_elems > UINT64_MAX / elem_u64) ? UINT64_MAX : (span_elems * elem_u64);

            memset(sc_counts, 0, (size_t) ntask * sizeof(int));
            memset(sc_displs, 0, (size_t) ntask * sizeof(int));

            if(span_bytes <= (uint64_t) INT_MAX)
            {
                char *chunk_base = (char *) recvbuf + (size_t) min_elem * elem_size;
                for(int k = r_lo; k < r_hi; k++)
                {
                    if(recvcounts[k] > 0)
                    {
                        sc_counts[k] = (int) ((uint64_t) recvcounts[k] * elem_u64);
                        sc_displs[k] = (int) (((uint64_t) recvdispls[k] - min_elem) * elem_u64);
                    }
                }
                if(in_place)
                {
                    if((rc = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                                            chunk_base, sc_counts, sc_displs,
                                            MPI_BYTE, comm)) != MPI_SUCCESS)
                        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: chunked MPI_Allgatherv(in_place, byte) failed");
                }
                else
                {
                    const int in_chunk = (my_rank >= r_lo && my_rank < r_hi);
                    const int sc = in_chunk ? (int) ((uint64_t) sendcount * elem_u64) : 0;
                    const void *sb = (in_chunk && sc > 0) ? sendbuf : &dummy_byte;
                    if((rc = MPI_Allgatherv((void *) sb, sc, MPI_BYTE,
                                            chunk_base, sc_counts, sc_displs,
                                            MPI_BYTE, comm)) != MPI_SUCCESS)
                        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: chunked MPI_Allgatherv(byte) failed");
                }
            }
            else
            {
                gizmo_mpi_allgatherv_ensure_elem_type(&elem_type, elem_size);
                for(int k = r_lo; k < r_hi; k++)
                {
                    if(recvcounts[k] > 0)
                    {
                        sc_counts[k] = recvcounts[k];
                        sc_displs[k] = recvdispls[k];
                    }
                }
                if(in_place)
                {
                    if((rc = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                                            recvbuf, sc_counts, sc_displs,
                                            elem_type, comm)) != MPI_SUCCESS)
                        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: chunked MPI_Allgatherv(in_place) failed");
                }
                else
                {
                    const int in_chunk = (my_rank >= r_lo && my_rank < r_hi);
                    const int sc = in_chunk ? sendcount : 0;
                    const void *sb = (in_chunk && sc > 0) ? sendbuf : &dummy_byte;
                    if((rc = MPI_Allgatherv((void *) sb, sc, elem_type,
                                            recvbuf, sc_counts, sc_displs,
                                            elem_type, comm)) != MPI_SUCCESS)
                        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: chunked MPI_Allgatherv failed");
                }
            }
            r = r_hi;
        }
    }

    free(heap_buf);
    if(elem_type != MPI_DATATYPE_NULL)
    {
        if((rc = MPI_Type_free(&elem_type)) != MPI_SUCCESS)
            gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_free failed");
    }
}

#endif /* MPI_ALLGATHERV_CHUNKED_H */
