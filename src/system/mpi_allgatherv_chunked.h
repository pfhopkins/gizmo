/* mpi_allgatherv_chunked.h — overflow-safe, chunked wrapper around MPI_Allgatherv.
 *
 * Uses a contiguous MPI datatype matching elem_size (same pattern and fail-fast
 * MPI error contract as mpi_alltoallv_typed.h / core/gizmo_fatal.cc:128-146) so
 * counts and displacements stay in element units rather than overflowing 32-bit
 * byte offsets.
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

    uint64_t total_elems = 0;
    for(int r = 0; r < ntask; r++)
    {
        if(recvcounts[r] < 0 || (recvcounts[r] > 0 && recvdispls[r] < 0))
            gizmo_fatal_fast_exit(90009103, "gizmo_mpi_allgatherv_typed: negative count or displacement");
        total_elems += (uint64_t) recvcounts[r];
    }
    if(!in_place && sendcount != recvcounts[my_rank])
        gizmo_fatal_fast_exit(90009104, "gizmo_mpi_allgatherv_typed: sendcount != recvcounts[my_rank]");
    if(total_elems == 0) {return;}

    const uint64_t elem_u64 = (uint64_t) elem_size;
    const uint64_t total_bytes = (total_elems > UINT64_MAX / elem_u64) ? UINT64_MAX : (total_elems * elem_u64);

    /* Same return-checked fail-fast datatype pattern as mpi_alltoallv_typed.h. */
    MPI_Datatype elem_type;
    if((rc = MPI_Type_contiguous((int) elem_size, MPI_BYTE, &elem_type)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_contiguous failed");
    if((rc = MPI_Type_commit(&elem_type)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_commit failed");

    static const char dummy_byte = 0;
    int do_chunked = (total_bytes > GIZMO_ALLGATHERV_CHUNK_MAX_BYTES && ntask > 1);
    int use_bcast_fallback = 0;
    int stack_buf[2048];
    int *heap_buf = NULL;
    int *chunk_counts = NULL;
    int *chunk_displs = NULL;

    if(do_chunked)
    {
        if(ntask <= 1024)
        {
            chunk_counts = stack_buf;
            chunk_displs = stack_buf + ntask;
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
                use_bcast_fallback = 1;
            }
            else
            {
                chunk_counts = heap_buf;
                chunk_displs = heap_buf + ntask;
            }
        }
    }

    if(!do_chunked)
    {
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
    else if(use_bcast_fallback)
    {
        /* Zero-scratch fallback for >1024 ranks on OOM: avoids re-entering a >8 MiB MPI_Allgatherv. */
        for(int r = 0; r < ntask; r++)
        {
            if(recvcounts[r] <= 0) {continue;}
            char *dst = (char *) recvbuf + (size_t) recvdispls[r] * elem_size;
            if(!in_place && my_rank == r)
                memmove(dst, sendbuf, (size_t) recvcounts[r] * elem_size);
            if((rc = MPI_Bcast(dst, recvcounts[r], elem_type, r, comm)) != MPI_SUCCESS)
                gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: fallback MPI_Bcast failed");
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
                char *dst = (char *) recvbuf + (size_t) recvdispls[r] * elem_size;
                if(!in_place && my_rank == r)
                    memmove(dst, sendbuf, (size_t) recvcounts[r] * elem_size);
                if((rc = MPI_Bcast(dst, recvcounts[r], elem_type, r, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Bcast failed");
                r++;
                continue;
            }

            int r_lo = r, r_hi = r;
            uint64_t chunk_bytes = 0;
            while(r_hi < ntask)
            {
                const uint64_t add_bytes = (uint64_t) recvcounts[r_hi] * elem_u64;
                if(add_bytes > 0 && chunk_bytes + add_bytes > GIZMO_ALLGATHERV_CHUNK_MAX_BYTES) {break;}
                chunk_bytes += add_bytes;
                r_hi++;
            }

            memset(chunk_counts, 0, (size_t) ntask * sizeof(int));
            memset(chunk_displs, 0, (size_t) ntask * sizeof(int));
            for(int k = r_lo; k < r_hi; k++)
            {
                if(recvcounts[k] > 0)
                {
                    chunk_counts[k] = recvcounts[k];
                    chunk_displs[k] = recvdispls[k];
                }
            }

            if(in_place)
            {
                if((rc = MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                                        recvbuf, chunk_counts, chunk_displs,
                                        elem_type, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: chunked MPI_Allgatherv(in_place) failed");
            }
            else
            {
                const int in_chunk = (my_rank >= r_lo && my_rank < r_hi);
                const int sc = in_chunk ? sendcount : 0;
                const void *sb = (in_chunk && sc > 0) ? sendbuf : &dummy_byte;
                if((rc = MPI_Allgatherv((void *) sb, sc, elem_type,
                                        recvbuf, chunk_counts, chunk_displs,
                                        elem_type, comm)) != MPI_SUCCESS)
                    gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: chunked MPI_Allgatherv failed");
            }
            r = r_hi;
        }
    }

    free(heap_buf);
    if((rc = MPI_Type_free(&elem_type)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Type_free failed");
}

#endif /* MPI_ALLGATHERV_CHUNKED_H */
