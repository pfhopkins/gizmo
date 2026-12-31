/* gpu_error_check.h — single-source helper for post-kernel GPU error check.
 *
 * Replaces the inline #if defined(__CUDACC__) / __HIPCC__ block that was
 * previously copy-pasted after every Kokkos::parallel_for + fence in the
 * GPU TUs.  Usage:
 *
 *     Kokkos::parallel_for("mykernel", N, KOKKOS_LAMBDA(int j) { ... });
 *     Kokkos::fence();
 *     gizmo_gpu_check_last_error("mykernel", N);
 *
 * For batched dispatches that want to log the active batch range, pass the
 * batch_start as the third argument:
 *
 *     gizmo_gpu_check_last_error("cooling", batch_n, batch_start);
 *
 * Pure host-side helper — cudaGetLastError / hipGetLastError are host APIs.
 * No-op on pure-CPU builds.
 */
#ifndef GIZMO_GPU_ERROR_CHECK_H
#define GIZMO_GPU_ERROR_CHECK_H

#include <stdio.h>

#ifdef GIZMO_GPU_COMPILER

#include "gpu_device_error_sentinel.h"

/* Forward-declared rather than pulling in proto.h (same approach gpu_all_mirror.h
   uses for gizmo_gpu_sync_all). Host-side controlled-stop request: no MPI / alloc
   / Kokkos, safe to call from a dispatcher's host context after the fence. */
extern void gizmo_request_controlled_stop(int code, const char *reason,
                                          const char *file, int line, const char *func);

/* Post-kernel error check. Consumes any device-side endrun (recorded in the
   per-TU sentinel before the device trap) AND any CUDA/HIP runtime error, then
   routes a single graceful controlled-stop request -- the next all-rank poll
   drains it to a clean finalize (no MPI_Abort). NOTE: this only runs if host
   control returns after Kokkos::fence() following a trapped kernel; that
   behavior is the Vista-CUDA runtime validation gate. */
static inline int gizmo_gpu_check_last_error(const char *tag, int N, int batch_start = -1, bool stop_on_error = true)
{
    int have_rt_err = 0;
    int skip_managed_read = 0;
    const char *rt_msg = "";
#if defined(__CUDACC__)
    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess) {
        have_rt_err = 1;
        rt_msg = cudaGetErrorString(err);
        /* A CUDA device trap / illegal instruction poisons the context; avoid dereferencing
         * __managed__ storage when the runtime already reported a sticky device error. */
        skip_managed_read = 1;
    }
#elif defined(__HIPCC__)
    hipError_t err = hipGetLastError();
    if(err != hipSuccess) { have_rt_err = 1; rt_msg = hipGetErrorString(err); }
#endif
    int dev_code = 0, dev_line = 0;
    unsigned int dev_file_hash = 0u;
    int have_sentinel = skip_managed_read ? 0 : gizmo_gpu_consume_device_error(&dev_code, &dev_line, &dev_file_hash);
    if(!skip_managed_read) {
        unsigned int dev_warns = 0u, dev_warn_fh = 0u;
        int dev_warn_line = 0;
        if(gizmo_gpu_consume_device_warnings(&dev_warns, &dev_warn_line, &dev_warn_fh)) {
            static int s_gpu_warn_prints = 0;
            if(s_gpu_warn_prints < 16) {
                s_gpu_warn_prints++;
                printf("[GPU WARNING] kernel '%s': %u device warning(s) (first at file_hash=0x%08x line %d)%s\n",
                       tag, dev_warns, dev_warn_fh, dev_warn_line,
                       (s_gpu_warn_prints == 16) ? " [further per-TU device warnings suppressed]" : "");
                fflush(stdout);
            }
        }
    }
    if(have_sentinel || have_rt_err) {
        char reason[512];
        snprintf(reason, sizeof(reason),
                 "GPU kernel '%s' device error (N=%d, batch_start=%d): runtime='%s' [device endrun code=%d file_hash=0x%08x line=%d]",
                 tag, N, batch_start, rt_msg, dev_code, dev_file_hash, dev_line);
        fflush(stdout); printf("[GPU] %s\n", reason); fflush(stdout);
        int route_code = have_sentinel ? dev_code : 90009001;  /* generic GPU runtime error if no sentinel */
        if(stop_on_error) {gizmo_request_controlled_stop(route_code, reason, __FILE__, __LINE__, "gizmo_gpu_check_last_error");}
        return 1;
    }
    return 0;
}

/* Launch-only runtime error check for unfenced stream-ordered kernels:
 * avoids reading the __managed__ device error sentinel while kernels are in flight
 * (safe on CUDA concurrentManagedAccess == 0). */
static inline int gizmo_gpu_check_launch_error(const char *tag, int N)
{
    int have_rt_err = 0;
    const char *rt_msg = "";
#if defined(__CUDACC__)
    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess) { have_rt_err = 1; rt_msg = cudaGetErrorString(err); }
#elif defined(__HIPCC__)
    hipError_t err = hipGetLastError();
    if(err != hipSuccess) { have_rt_err = 1; rt_msg = hipGetErrorString(err); }
#endif
    if(have_rt_err) {
        char reason[256];
        snprintf(reason, sizeof(reason), "GPU kernel '%s' launch error (N=%d): runtime='%s'", tag, N, rt_msg);
        gizmo_request_controlled_stop(90009001, reason, __FILE__, __LINE__, "gizmo_gpu_check_launch_error");
        return 1;
    }
    return 0;
}

/* Consume ONLY a pending recoverable out-of-memory runtime error after a caught
 * std::bad_alloc, leaving any other async runtime error intact for gizmo_gpu_check_last_error(). */
static inline void gizmo_gpu_clear_oom_error(void)
{
#if defined(__CUDACC__)
    if(cudaPeekAtLastError() == cudaErrorMemoryAllocation) {(void) cudaGetLastError();}
#elif defined(__HIPCC__)
    if(hipPeekAtLastError() == hipErrorOutOfMemory) {(void) hipGetLastError();}
#endif
}

#else  /* !GIZMO_GPU_COMPILER */

static inline int gizmo_gpu_check_last_error(const char *tag, int N, int batch_start = -1, bool stop_on_error = true)
{
    (void)tag; (void)N; (void)batch_start; (void)stop_on_error;
    return 0;
}

static inline int gizmo_gpu_check_launch_error(const char *tag, int N)
{
    (void)tag; (void)N;
    return 0;
}

static inline void gizmo_gpu_clear_oom_error(void) {}

#endif /* GIZMO_GPU_COMPILER */

#endif /* GIZMO_GPU_ERROR_CHECK_H */
