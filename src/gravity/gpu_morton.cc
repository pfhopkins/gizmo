/* gpu_morton.cc
 *
 * 128-bit Morton encoding (42 bits/axis) + parallel sort infrastructure for
 * the GPU tree-build insertion kernel.  See gpu_morton.h for the API and
 * integration plan.
 *
 * Keys store as Morton128 = (uint64_t hi, uint64_t lo)
 * to match GIZMO's CPU build precision (BITS_PER_DIMENSION = 42).  The
 * position -> integer coordinate mapping is the shared one in
 * domain/domain_key_functions.h, the same source the host decomposition
 * keys with.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <exception>
#include <string>

#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../declarations/gpu_error_check.h"
#include "../system/gpu_particles_arena.h"
#include "../domain/domain_key_functions.h"
#include "gpu_morton.h"
#include "gpu_morton_functions.h"

static_assert(BITS_PER_DIMENSION == 42, "the 128-bit Morton encode splits each axis into two 21-bit halves");


namespace {

static Morton128 *g_morton_keys     = NULL;  /* SharedSpace, [g_morton_keys_cap] */
static int        g_morton_keys_cap = 0;

}  /* anonymous namespace */

extern "C" struct Morton128 *gpu_morton_keys_acquire(int npart)
{
    const int cap_needed = (npart > 1) ? npart : 1;   /* a rank holding no particles still gets storage: NULL means a failed allocation */
    if(g_morton_keys_cap < cap_needed) {
        if(g_morton_keys) {
            Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_morton_keys);
            g_morton_keys = NULL;
        }
        g_morton_keys = (Morton128 *) gizmo_gpu_alloc_shared((long)cap_needed * sizeof(Morton128), "treescratch_build_morton");
        if(!g_morton_keys) {
            printf("gpu_morton: keys alloc failed (npart=%d)\n", npart);
            g_morton_keys_cap = 0;
            return NULL;
        }
        g_morton_keys_cap = cap_needed;
    }
    return g_morton_keys;
}

extern "C" int gpu_morton_compute_global_keys(int npart)
{
    if(npart <= 0) {return 0;}
    GIZMO_GPU_ENSURE_ALL_FRESH();

    if(!gpu_morton_keys_acquire(npart)) {return 1;}

    /* Acquire the particles arena.  Caller is expected to have an active
     * arena already (this is called from inside the gravity-tree build,
     * which arena-acquires earlier), but the call is idempotent. */
    gpu_particles_arena_set_site("gpu_morton_compute_global_keys");
    gpu_particles_arena_acquire(NumPart, P, CellP);
    struct particle_data *P_dev = gpu_particles_arena_P();
    if(!P_dev) {
        printf("gpu_morton: P_dev null (npart=%d)\n", npart);
        return 1;
    }

    /* Capture domain bounds.  DomainCorner / DomainLen are host globals not
     * mirrored in All_dev; pass by value into the kernel. */
    const double dc0 = DomainCorner[0];
    const double dc1 = DomainCorner[1];
    const double dc2 = DomainCorner[2];
    const double dlen = DomainLen;
    const int    bits = BITS_PER_DIMENSION;

    Morton128 *keys = g_morton_keys;
    Kokkos::parallel_for("morton_encode_global", npart, KOKKOS_LAMBDA(int i) {
        uint64_t c[3];
        domain_key_integer_coordinates(P_dev[i].Pos[0], P_dev[i].Pos[1], P_dev[i].Pos[2], dc0, dc1, dc2, dlen, bits, c);
        keys[i] = gpu_morton_encode128(c[0], c[1], c[2]);
    });
    Kokkos::DefaultExecutionSpace().fence();
    gizmo_gpu_check_last_error("morton_encode_global", npart);
    return 0;
}

static const std::string g_lbl_morton_gather("morton_sort_gather");
static const std::string g_lbl_morton_scatter("morton_sort_scatter");
static const std::string g_lbl_morton_fence("morton_sort_fence");
static const std::string g_lbl_morton_recover("morton_sort_recover");

extern "C" int gpu_morton_sort_indices(int count, int *indices_inout)
{
    if(count <= 1) {return 0;}
    if(!g_morton_keys || g_morton_keys_cap <= 0) {
        printf("gpu_morton_sort_indices: keys not populated\n");
        return 1;
    }
    if(!indices_inout) {
        printf("gpu_morton_sort_indices: indices_inout null\n");
        return 1;
    }

    using ExSpace  = Kokkos::DefaultExecutionSpace;
    using MemSpace = ExSpace::memory_space;
    using UM       = Kokkos::MemoryTraits<Kokkos::Unmanaged>;

    /* Device-local scratch via gizmo_gpu_alloc_device (returns NULL on OOM rather than throwing)
     * so scratch stays alive across any recovery fence before returning failure to the tree-build reduction. */
    Morton128 *keys_buf = (Morton128 *) gizmo_gpu_alloc_device((size_t) count * sizeof(Morton128), "morton_sort_keys");
    int       *vals_buf = keys_buf ? (int *) gizmo_gpu_alloc_device((size_t) count * sizeof(int), "morton_sort_vals") : NULL;
    if(!keys_buf || !vals_buf) {
        gizmo_gpu_free_device_unfenced(vals_buf);
        gizmo_gpu_free_device_unfenced(keys_buf);
        printf("gpu_morton_sort_indices: scratch alloc failed (count=%d)\n", count);
        return 1;
    }

    ExSpace ex;
    Kokkos::View<Morton128*, MemSpace, UM> keys_work(keys_buf, count);
    Kokkos::View<int*,       MemSpace, UM> vals_work(vals_buf, count);

    int              keys_cap = g_morton_keys_cap;
    const Morton128 *keys_src = g_morton_keys;
    int sort_ok = 1;
    try {
        Kokkos::parallel_for(g_lbl_morton_gather, Kokkos::RangePolicy<ExSpace>(ex, 0, count), KOKKOS_LAMBDA(int j) {
            int idx = indices_inout[j];
            Morton128 k;
            if(idx >= 0 && idx < keys_cap) {
                k = keys_src[idx];
            } else {
                k.hi = 0; k.lo = 0;
            }
            keys_work(j) = k;
            vals_work(j) = idx;
        });
        ex.fence(g_lbl_morton_fence);
        if(gizmo_gpu_check_last_error("morton_sort_gather", count) != 0) {sort_ok = 0;}

        if(sort_ok) {
            /* Comparator overload of sort_by_key: lexicographic on (hi, lo).
             * Falls back from radix to merge-sort on the CUDA backend (still
             * deterministic + stable). */
            Kokkos::Experimental::sort_by_key(ex, keys_work, vals_work, Morton128Less{});
            ex.fence(g_lbl_morton_fence);

            Kokkos::parallel_for(g_lbl_morton_scatter, Kokkos::RangePolicy<ExSpace>(ex, 0, count), KOKKOS_LAMBDA(int j) {
                indices_inout[j] = vals_work(j);
            });
            ex.fence(g_lbl_morton_fence);
            if(gizmo_gpu_check_last_error("morton_sort_scatter", count) != 0) {sort_ok = 0;}
        }
    } catch(const std::exception &e) {
        printf("gpu_morton_sort_indices: sort failed (count=%d): %s\n", count, e.what());
        sort_ok = 0;
        try {
            ex.fence(g_lbl_morton_recover);
        } catch(const std::exception &re) {
            char fmsg[256];
            snprintf(fmsg, sizeof(fmsg), "gpu_morton_sort_indices: recovery fence failed: %s", re.what());
            gizmo_fatal_hard_exit_reviewed(90009004, fmsg, __FILE__, __LINE__, __FUNCTION__);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "gpu_morton_sort_indices: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        (void) gizmo_gpu_check_last_error("morton_sort_indices", count);
    } catch(...) {
        printf("gpu_morton_sort_indices: sort failed (count=%d)\n", count);
        sort_ok = 0;
        try {
            ex.fence(g_lbl_morton_recover);
        } catch(...) {
            gizmo_fatal_hard_exit_reviewed(90009004, "gpu_morton_sort_indices: recovery fence failed",
                                           __FILE__, __LINE__, __FUNCTION__);
        }
        (void) gizmo_gpu_check_last_error("morton_sort_indices", count);
    }

    gizmo_gpu_free_device_unfenced(vals_buf);
    gizmo_gpu_free_device_unfenced(keys_buf);
    return sort_ok ? 0 : 1;
}

extern "C" const struct Morton128 *gpu_morton_keys(void)
{
    return g_morton_keys;
}

extern "C" void gpu_morton_release(void)
{
    if(g_morton_keys) {
        Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(g_morton_keys);
        g_morton_keys = NULL;
        g_morton_keys_cap = 0;
    }
}


