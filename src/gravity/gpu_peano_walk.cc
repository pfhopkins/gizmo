/* gpu_peano_walk.cc
 *
 * Host-side mirror lifecycle for the device Peano walk.  See
 * gpu_peano_walk.h for the API and gpu_peano_walk_functions.h for the
 * device-side primitives.
 *
 * Lifecycle notes:
 *   - TopNodes[] and DomainNodeIndex[] are populated on host as part of
 *     domain decomposition (TopNodes) and force_treebuild (DomainNodeIndex
 *     via force_create_empty_nodes).  We mirror them into device-only HBM
 *     (on discrete GPUs; SharedSpace on coherent APU/host backends) after
 *     both are valid -- typically just before the GPU build kernel fires.
 *   - Mirrors reserve room for the domain high-water mark when HBM allows, so the realloc
 *     path is rare.  Free + re-alloc when host arrays grow beyond the
 *     mirror capacity.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <climits>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <Kokkos_Core.hpp>

#include "../declarations/gpu_all_mirror.h"
#include "../declarations/gpu_dispatch_templates.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../system/gpu_particles_arena.h"
#include "gpu_peano_walk.h"
#include "gpu_peano_walk_functions.h"  /* syntax-check device-side header */


namespace {

static struct topnode_data *g_topnodes_dev      = NULL;  /* Device HBM (discrete GPU) or SharedSpace mirror */
static int                 *g_domain_idx_dev    = NULL;  /* Device HBM (discrete GPU) or SharedSpace mirror */
static int                 *g_domain_task_dev   = NULL;  /* Device HBM (discrete GPU) or SharedSpace mirror */
static int                  g_topnodes_cap      = 0;     /* allocated entries */
static int                  g_domain_idx_cap    = 0;
static int                  g_domain_task_cap   = 0;
static int                  g_topnodes_hbm      = 0;
static int                  g_domain_idx_hbm    = 0;
static int                  g_domain_task_hbm   = 0;

/* Separate host-mutation epochs for TopNodes, DomainNodeIndex, and DomainTask so
 * gpu_peano_walk_acquire() skips redundant multi-tens-of-MB H2D uploads and fences
 * when TopNodes/DomainTask did not change since the last upload (including the
 * second acquire inside force_treebuild_single()). */
static uint64_t             g_topnodes_epoch           = 1;
static uint64_t             g_domain_idx_epoch         = 1;
static uint64_t             g_domain_task_epoch        = 1;
static uint64_t             g_topnodes_uploaded_epoch  = 0;
static uint64_t             g_domain_idx_uploaded_epoch = 0;
static uint64_t             g_domain_task_uploaded_epoch = 0;
static uint64_t             g_domain_idx_upload_seq_next = 0;
static uint64_t             g_domain_task_upload_seq_next = 0;
static uint64_t             g_domain_idx_uploaded_seq    = 0;
static uint64_t             g_domain_task_uploaded_seq   = 0;
static int                  g_topnodes_uploaded_n      = -1;
static int                  g_domain_idx_uploaded_n    = -1;
static int                  g_domain_task_uploaded_n   = -1;
static const void          *g_topnodes_uploaded_src    = NULL;
static const void          *g_domain_idx_uploaded_src  = NULL;
static const void          *g_domain_task_uploaded_src = NULL;

static void peano_invalidate_uploaded(void)
{
    g_topnodes_uploaded_epoch    = 0; g_topnodes_uploaded_n    = -1; g_topnodes_uploaded_src    = NULL;
    g_domain_idx_uploaded_epoch  = 0; g_domain_idx_uploaded_seq  = 0; g_domain_idx_uploaded_n  = -1; g_domain_idx_uploaded_src  = NULL;
    g_domain_task_uploaded_epoch = 0; g_domain_task_uploaded_seq = 0; g_domain_task_uploaded_n = -1; g_domain_task_uploaded_src = NULL;
}

static void peano_free_buf(void *ptr, int is_hbm)
{
    if(!ptr) {return;}
    if(is_hbm) {gizmo_gpu_free_device_unfenced(ptr);}
    else       {Kokkos::kokkos_free<GIZMO_KOKKOS_SHARED_SPACE>(ptr);}
}

static void *peano_alloc_buf(size_t bytes, const char *label, int want_hbm, int *is_hbm_out)
{
    if(want_hbm) {
        void *p = gizmo_gpu_alloc_device(bytes, label);
        if(p) {*is_hbm_out = 1; return p;}
    }
    *is_hbm_out = 0;
    return gizmo_gpu_alloc_shared(bytes, label);
}

static void *peano_alloc_mirror(int count, size_t stride, const char *label, int want_hbm,
                                int *is_hbm, int *capacity, bool allow_padding)
{
    const int pad = MaxTopNodes > NTopnodes ? MaxTopNodes - NTopnodes : 0;
    if(allow_padding && pad > 0 && count <= INT_MAX - pad && !gizmo_gpu_default_space_is_host()) {
        const size_t bytes = (size_t)(count + pad) * stride;
        if(gizmo_gpu_let_hbm_fits(bytes)) {
            void *buf = want_hbm ? gizmo_gpu_alloc_device(bytes, label) : gizmo_gpu_alloc_shared(bytes, label);
            if(buf) {
                *is_hbm = want_hbm;
                *capacity = count + pad;
                return buf;
            }
        }
    }
    void *buf = peano_alloc_buf((size_t)count * stride, label, want_hbm, is_hbm);
    if(buf) {*capacity = count;}
    return buf;
}

static int peano_upload_buf(Kokkos::DefaultExecutionSpace &exec, void *dst, const void *src, size_t bytes, int is_hbm, int *need_fence)
{
    if(bytes == 0 || !src || !dst) {return 0;}
    if(is_hbm) {
        /* Large buffers (>= 4 MiB, e.g. 26 MB TopNodes at 128N) use staged pinned DMA;
         * smaller buffers queue async H2D copies behind a single shared fence. Catch transfer
         * exceptions so callers convert failures through the collective treebuild vote. */
        try {
            if(bytes >= (4ULL << 20)) {
                if(*need_fence) {exec.fence("gpu_peano_walk_pre_staged"); *need_fence = 0;}
                return gizmo_gpu_copy_to_device_staged(dst, src, bytes) ? 0 : 1;
            }
            Kokkos::View<char *, GIZMO_KOKKOS_DEVICE_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged>> d_v((char *)dst, bytes);
            Kokkos::View<const char *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> h_v((const char *)src, bytes);
            *need_fence = 1;
            Kokkos::deep_copy(exec, d_v, h_v);
            return 0;
        } catch(const std::exception &) {
            if(*need_fence) {
                try { exec.fence("gpu_peano_walk_upload_err"); }
                catch(const std::exception &e) {
                    char fmsg[256];
                    snprintf(fmsg, sizeof(fmsg), "gpu_peano_walk_acquire: H2D recovery fence failed: %s", e.what());
                    gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
                }
                *need_fence = 0;
            }
            return 1;
        }
    }
    memcpy(dst, src, bytes);
    return 0;
}

}  /* anonymous namespace */

/* Status 2 is an allocation refusal before any uploads were queued. */
static int peano_walk_acquire(bool allow_padding)
{
    const int want_hbm = (!gizmo_gpu_default_space_is_host() && !gizmo_particle_storage_device_reads_in_place()) ? 1 : 0;

    /* Grow any undersized mirrors after at most one device fence. */
    const int grow_tn = (g_topnodes_cap < NTopnodes);
    const int grow_di = (g_domain_idx_cap < NTopleaves);
    const int grow_dt = (g_domain_task_cap < NTopleaves);
    if((grow_tn && g_topnodes_dev && g_topnodes_hbm)
       || (grow_di && g_domain_idx_dev && g_domain_idx_hbm)
       || (grow_dt && g_domain_task_dev && g_domain_task_hbm)) {
        try { Kokkos::fence("gpu_peano_walk_grow"); }
        catch(const std::exception &) {
            try { Kokkos::fence("gpu_peano_walk_grow_rec"); }
            catch(const std::exception &e) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "gpu_peano_walk_acquire: grow fence recovery failed: %s", e.what());
                gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
            }
            return 1;
        }
    }

    if(grow_tn) {
        peano_free_buf(g_topnodes_dev, g_topnodes_hbm);
        g_topnodes_dev = NULL; g_topnodes_hbm = 0; g_topnodes_cap = 0;
        g_topnodes_uploaded_epoch = 0; g_topnodes_uploaded_n = -1; g_topnodes_uploaded_src = NULL;
        long bytes = (long)NTopnodes * (long)sizeof(struct topnode_data);
        g_topnodes_dev = (struct topnode_data *) peano_alloc_mirror(NTopnodes, sizeof(struct topnode_data), "treescratch_build_topnodes",
                                                            want_hbm, &g_topnodes_hbm, &g_topnodes_cap, allow_padding);
        if(!g_topnodes_dev) {
            printf("gpu_peano_walk: TopNodes mirror alloc failed (NTopnodes=%d, %ld B)\n",
                   NTopnodes, bytes);
            return 2;
        }
    }

    if(grow_di) {
        peano_free_buf(g_domain_idx_dev, g_domain_idx_hbm);
        g_domain_idx_dev = NULL; g_domain_idx_hbm = 0; g_domain_idx_cap = 0;
        g_domain_idx_uploaded_epoch = 0; g_domain_idx_uploaded_seq = 0; g_domain_idx_uploaded_n = -1; g_domain_idx_uploaded_src = NULL;
        long bytes = (long)NTopleaves * (long)sizeof(int);
        g_domain_idx_dev = (int *) peano_alloc_mirror(NTopleaves, sizeof(int), "treescratch_build_domainidx",
                                                            want_hbm, &g_domain_idx_hbm, &g_domain_idx_cap, allow_padding);
        if(!g_domain_idx_dev) {
            printf("gpu_peano_walk: DomainNodeIndex mirror alloc failed (NTopleaves=%d, %ld B)\n",
                   NTopleaves, bytes);
            return 2;
        }
    }

    if(grow_dt) {
        peano_free_buf(g_domain_task_dev, g_domain_task_hbm);
        g_domain_task_dev = NULL; g_domain_task_hbm = 0; g_domain_task_cap = 0;
        g_domain_task_uploaded_epoch = 0; g_domain_task_uploaded_seq = 0; g_domain_task_uploaded_n = -1; g_domain_task_uploaded_src = NULL;
        long bytes = (long)NTopleaves * (long)sizeof(int);
        g_domain_task_dev = (int *) peano_alloc_mirror(NTopleaves, sizeof(int), "treescratch_build_domaintask",
                                                            want_hbm, &g_domain_task_hbm, &g_domain_task_cap, allow_padding);
        if(!g_domain_task_dev) {
            printf("gpu_peano_walk: DomainTask mirror alloc failed (NTopleaves=%d, %ld B)\n",
                   NTopleaves, bytes);
            return 2;
        }
    }

    /* Copy host -> Device HBM (staged DMA for large arrays, single-fence async for small) or SharedSpace,
     * skipping any mirror whose host epoch, length, and source pointer already match the uploaded copy. */
    const int need_tn = (NTopnodes > 0 && TopNodes)
        && (grow_tn || g_topnodes_uploaded_epoch != g_topnodes_epoch
            || g_topnodes_uploaded_n != NTopnodes || g_topnodes_uploaded_src != (const void *)TopNodes);
    const int need_di = (NTopleaves > 0 && DomainNodeIndex)
        && (grow_di || g_domain_idx_uploaded_epoch != g_domain_idx_epoch
            || g_domain_idx_uploaded_n != NTopleaves || g_domain_idx_uploaded_src != (const void *)DomainNodeIndex);
    const int need_dt = (NTopleaves > 0 && DomainTask)
        && (grow_dt || g_domain_task_uploaded_epoch != g_domain_task_epoch
            || g_domain_task_uploaded_n != NTopleaves || g_domain_task_uploaded_src != (const void *)DomainTask);
    if(!need_tn && !need_di && !need_dt) {return 0;}

    Kokkos::DefaultExecutionSpace exec;
    int need_fence = 0;
    int upload_err = 0;
    if(need_tn) {
        if(peano_upload_buf(exec, g_topnodes_dev, TopNodes, (size_t)NTopnodes * sizeof(struct topnode_data), g_topnodes_hbm, &need_fence) != 0) {upload_err = 1;}
    }
    if(!upload_err && need_di) {
        if(peano_upload_buf(exec, g_domain_idx_dev, DomainNodeIndex, (size_t)NTopleaves * sizeof(int), g_domain_idx_hbm, &need_fence) != 0) {upload_err = 1;}
    }
    if(!upload_err && need_dt) {
        if(peano_upload_buf(exec, g_domain_task_dev, DomainTask, (size_t)NTopleaves * sizeof(int), g_domain_task_hbm, &need_fence) != 0) {upload_err = 1;}
    }
    if(need_fence) {
        try { exec.fence("gpu_peano_walk_upload"); }
        catch(const std::exception &) {
            try { exec.fence("gpu_peano_walk_upload_rec"); }
            catch(const std::exception &e) {
                char fmsg[256];
                snprintf(fmsg, sizeof(fmsg), "gpu_peano_walk_acquire: upload fence recovery failed: %s", e.what());
                gizmo_fatal_hard_exit_reviewed(90009003, fmsg, __FILE__, __LINE__, __FUNCTION__);
            }
            upload_err = 1;
        }
    }
    if(upload_err) {
        if(need_tn) {g_topnodes_uploaded_epoch = 0; g_topnodes_uploaded_n = -1; g_topnodes_uploaded_src = NULL;}
        if(need_di) {g_domain_idx_uploaded_epoch = 0; g_domain_idx_uploaded_seq = 0; g_domain_idx_uploaded_n = -1; g_domain_idx_uploaded_src = NULL;}
        if(need_dt) {g_domain_task_uploaded_epoch = 0; g_domain_task_uploaded_seq = 0; g_domain_task_uploaded_n = -1; g_domain_task_uploaded_src = NULL;}
    } else {
        if(need_tn) {g_topnodes_uploaded_epoch = g_topnodes_epoch; g_topnodes_uploaded_n = NTopnodes; g_topnodes_uploaded_src = (const void *)TopNodes;}
        if(need_di) {
            g_domain_idx_uploaded_epoch = g_domain_idx_epoch;
            g_domain_idx_uploaded_seq = ++g_domain_idx_upload_seq_next;
            if(g_domain_idx_uploaded_seq == 0) {g_domain_idx_uploaded_seq = ++g_domain_idx_upload_seq_next;}
            g_domain_idx_uploaded_n = NTopleaves;
            g_domain_idx_uploaded_src = (const void *)DomainNodeIndex;
        }
        if(need_dt) {
            g_domain_task_uploaded_epoch = g_domain_task_epoch;
            g_domain_task_uploaded_seq = ++g_domain_task_upload_seq_next;
            if(g_domain_task_uploaded_seq == 0) {g_domain_task_uploaded_seq = ++g_domain_task_upload_seq_next;}
            g_domain_task_uploaded_n = NTopleaves;
            g_domain_task_uploaded_src = (const void *)DomainTask;
        }
    }
    return upload_err;
}

extern "C" int gpu_peano_walk_acquire(void)
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    int rc = peano_walk_acquire(true);
    if(rc == 2 && (g_topnodes_cap > NTopnodes || g_domain_idx_cap > NTopleaves || g_domain_task_cap > NTopleaves)) {
        /* An earlier mirror may have used memory needed by a required mirror.
         * Rebuild the group with only its live extents after releasing the old views. */
        gpu_peano_walk_release();
        rc = peano_walk_acquire(false);
    }
    return rc != 0;
}

extern "C" void gpu_peano_walk_mark_topnodes_dirty(void)
{
    g_topnodes_epoch++;
    g_domain_task_epoch++;
}

extern "C" void gpu_peano_walk_mark_domain_task_dirty(void)
{
    g_domain_task_epoch++;
}

extern "C" void gpu_peano_walk_mark_domain_idx_dirty(void)
{
    g_domain_idx_epoch++;
}

extern "C" void gpu_peano_walk_mark_all_dirty(void)
{
    g_topnodes_epoch++;
    g_domain_idx_epoch++;
    g_domain_task_epoch++;
    peano_invalidate_uploaded();
}

extern "C" uint64_t gpu_peano_walk_topnodes_epoch(void)
{
    return g_topnodes_epoch;
}

extern "C" uint64_t gpu_peano_walk_domain_task_epoch(void)
{
    return g_domain_task_epoch;
}

extern "C" void gpu_peano_walk_release(void)
{
    peano_invalidate_uploaded();
    if((g_topnodes_dev && g_topnodes_hbm)
       || (g_domain_idx_dev && g_domain_idx_hbm)
       || (g_domain_task_dev && g_domain_task_hbm)) {
        Kokkos::fence("gpu_peano_walk_release");
    }
    if(g_topnodes_dev) {
        peano_free_buf(g_topnodes_dev, g_topnodes_hbm);
        g_topnodes_dev = NULL; g_topnodes_hbm = 0; g_topnodes_cap = 0;
    }
    if(g_domain_idx_dev) {
        peano_free_buf(g_domain_idx_dev, g_domain_idx_hbm);
        g_domain_idx_dev = NULL; g_domain_idx_hbm = 0; g_domain_idx_cap = 0;
    }
    if(g_domain_task_dev) {
        peano_free_buf(g_domain_task_dev, g_domain_task_hbm);
        g_domain_task_dev = NULL; g_domain_task_hbm = 0; g_domain_task_cap = 0;
    }
}

extern "C" const struct topnode_data *gpu_peano_walk_topnodes(void)
{
    return g_topnodes_dev;
}

extern "C" const int *gpu_peano_walk_domain_node_index(void)
{
    return g_domain_idx_dev;
}

extern "C" const int *gpu_peano_walk_domain_task(void)
{
    return g_domain_task_dev;
}

extern "C" int gpu_peano_walk_domain_node_index_current(uint64_t *upload_seq_out)
{
    if(upload_seq_out) {*upload_seq_out = 0;}
    if(NTopleaves <= 0 || !DomainNodeIndex || !g_domain_idx_dev) {return 0;}
    if(g_domain_idx_cap < NTopleaves) {return 0;}
    if(g_domain_idx_uploaded_epoch == 0 || g_domain_idx_uploaded_epoch != g_domain_idx_epoch) {return 0;}
    if(g_domain_idx_uploaded_seq == 0) {return 0;}
    if(g_domain_idx_uploaded_n != NTopleaves || g_domain_idx_uploaded_src != (const void *)DomainNodeIndex) {return 0;}
    if(upload_seq_out) {*upload_seq_out = g_domain_idx_uploaded_seq;}
    return 1;
}

extern "C" int gpu_peano_walk_domain_task_current(uint64_t *upload_seq_out)
{
    if(upload_seq_out) {*upload_seq_out = 0;}
    if(NTopleaves <= 0 || !DomainTask || !g_domain_task_dev) {return 0;}
    if(g_domain_task_cap < NTopleaves) {return 0;}
    if(g_domain_task_uploaded_epoch == 0 || g_domain_task_uploaded_epoch != g_domain_task_epoch) {return 0;}
    if(g_domain_task_uploaded_seq == 0) {return 0;}
    if(g_domain_task_uploaded_n != NTopleaves || g_domain_task_uploaded_src != (const void *)DomainTask) {return 0;}
    if(upload_seq_out) {*upload_seq_out = g_domain_task_uploaded_seq;}
    return 1;
}


