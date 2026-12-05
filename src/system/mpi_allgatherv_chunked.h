/* mpi_allgatherv_chunked.h — overflow-safe, chunked wrapper around MPI_Allgatherv.
 *
 * Uses a contiguous MPI datatype matching elem_size (same pattern as
 * mpi_alltoallv_typed.h) so counts and displacements stay in element units
 * rather than overflowing 32-bit byte offsets.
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

/* Fail-fast and controlled-stop declarations (core/proto.h / core/gizmo_fatal.h). */
[[noreturn]] void gizmo_fatal_fast_exit(int code, const char *reason_static);
void gizmo_request_controlled_stop(int code, const char *reason, const char *file, int line, const char *func);

static constexpr uint64_t GIZMO_ALLGATHERV_CHUNK_MAX_BYTES = 8ULL * 1024ULL * 1024ULL;

/* Returns 0 on success. If local validation or datatype setup fails on any rank,
 * all ranks agree via MPI_Allreduce, request a controlled stop, skip the data
 * exchange, and return non-zero so callers skip applying recvbuf. */
static inline int gizmo_mpi_allgatherv_typed(const void *sendbuf,
                                             int         sendcount,
                                             void       *recvbuf,
                                             const int  *recvcounts,
                                             const int  *recvdispls,
                                             size_t      elem_size,
                                             MPI_Comm    comm)
{
    if(elem_size == 0) {return 0;}

    int ntask = 0, my_rank = 0, rc = MPI_SUCCESS;
    if((rc = MPI_Comm_size(comm, &ntask)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Comm_size failed");
    if((rc = MPI_Comm_rank(comm, &my_rank)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: MPI_Comm_rank failed");
    if(ntask <= 0) {return 0;}

    const int in_place = (sendbuf == MPI_IN_PLACE);
    int setup_fail = 0;
    if(elem_size > (size_t) INT_MAX) {setup_fail = 1;}
    if(!in_place && sendcount < 0) {setup_fail = 1;}

    uint64_t total_elems = 0;
    for(int r = 0; r < ntask; r++)
    {
        if(recvcounts[r] < 0 || (recvcounts[r] > 0 && recvdispls[r] < 0))
            {setup_fail = 1; break;}
        total_elems += (uint64_t) recvcounts[r];
    }
    if(!setup_fail && total_elems == 0)
    {
        if(!in_place && sendcount != 0) {setup_fail = 1;}
        else {return 0;}
    }
    if(!setup_fail && !in_place && sendcount != recvcounts[my_rank]) {setup_fail = 1;}

    MPI_Datatype elem_type = MPI_DATATYPE_NULL;
    if(!setup_fail)
    {
        if(MPI_Type_contiguous((int) elem_size, MPI_BYTE, &elem_type) != MPI_SUCCESS)
            {elem_type = MPI_DATATYPE_NULL; setup_fail = 1;}
        else if(MPI_Type_commit(&elem_type) != MPI_SUCCESS)
            {MPI_Type_free(&elem_type); elem_type = MPI_DATATYPE_NULL; setup_fail = 1;}
    }

    int setup_fail_any = 0;
    if((rc = MPI_Allreduce(&setup_fail, &setup_fail_any, 1, MPI_INT, MPI_MAX, comm)) != MPI_SUCCESS)
        gizmo_fatal_fast_exit(rc, "gizmo_mpi_allgatherv_typed: setup MPI_Allreduce failed");
    if(setup_fail_any)
    {
        if(elem_type != MPI_DATATYPE_NULL) {MPI_Type_free(&elem_type);}
        gizmo_request_controlled_stop(90009100, "gizmo_mpi_allgatherv_typed: invalid arguments or MPI datatype setup failed",
                                      __FILE__, __LINE__, __FUNCTION__);
        return 1;
    }

    const uint64_t elem_u64 = (uint64_t) elem_size;
    const uint64_t total_bytes = (total_elems > UINT64_MAX / elem_u64) ? UINT64_MAX : (total_elems * elem_u64);

    static const char dummy_byte = 0;
    int do_chunked = (total_bytes > GIZMO_ALLGATHERV_CHUNK_MAX_BYTES && ntask > 1);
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
                do_chunked = 0;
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
    return 0;
}

#endif /* MPI_ALLGATHERV_CHUNKED_H */
