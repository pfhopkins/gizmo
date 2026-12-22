/* gpu_device_error_sentinel.h -- device->host bridge for a device-side endrun.
 *
 * A device endrun cannot touch host MPI or the controlled-stop flag. Instead it
 * records the numeric code + source line into a per-TU managed sentinel; when
 * the host fence returns control, the post-kernel error check (gpu_error_check.h)
 * consumes the sentinel and routes to gizmo_request_controlled_stop, which
 * drains gracefully at the next all-rank poll. On CUDA, endrun traps after
 * recording so the kernel stops immediately. On AMD ROCm/HIP, a hardware trap
 * (s_trap 2) aborts the process asynchronously inside ROCr before fence()
 * returns or device printf flushes, so HIP flushes the sentinel to system scope
 * and ends the faulting wavefront with __builtin_amdgcn_endpgm() (s_endpgm),
 * preventing fall-through while still flushing printf and letting the host
 * post-fence check consume the sentinel cleanly. Other wavefronts skip
 * dependent work via gizmo_gpu_device_has_error(). Device code stays MPI-free;
 * the sentinel is the only device write.
 *
 * Storage is per-TU `static __managed__`, the same idiom and rationale as
 * gpu_all_mirror.h: this Makefile builds without -rdc, so a cross-TU shared
 * device symbol is not available. Per-TU is correct here because a kernel and
 * its own post-fence error check always live in the SAME translation unit, so
 * the check consumes the same TU's sentinel that the kernel wrote. This is NOT
 * a global cross-TU device error bus.
 *
 * No Kokkos dependency: __managed__ and device atomics are GPU-compiler
 * builtins, so this header is safe to include from the universally-included
 * macros.h.
 */
#ifndef GPU_DEVICE_ERROR_SENTINEL_H
#define GPU_DEVICE_ERROR_SENTINEL_H

#if defined(GIZMO_GPU_COMPILER)

#include <stdio.h>

struct gizmo_gpu_err_sentinel_t {
    int set;
    int code;
    int line;
    unsigned int file_hash;
    unsigned int warn_count;
    int warn_line;
    unsigned int warn_file_hash;
};
static __managed__ struct gizmo_gpu_err_sentinel_t gizmo_gpu_err_sentinel = {0, 0, 0, 0u, 0u, 0, 0u};

/* Compile-time FNV-1a hash of the source basename so device diagnostics identify
 * header call sites without passing string pointers or invoking ROCm hostcall printf. */
#if defined(__cplusplus)
static __host__ __device__ constexpr unsigned int gizmo_gpu_fnv1a_basename(const char *path) {
    const char *base = path;
    for(const char *p = path; *p != '\0'; ++p) {
        if(*p == '/' || *p == '\\') { base = p + 1; }
    }
    unsigned int h = 2166136261u;
    for(const char *p = base; *p != '\0'; ++p) {
        h ^= (unsigned int)(unsigned char)(*p);
        h *= 16777619u;
    }
    return h;
}
#else
static inline unsigned int gizmo_gpu_fnv1a_basename(const char *path) {
    (void)path; return 0u;
}
#endif

/* Compiler-appropriate cold/noinline attribute so device error and warning
 * recording stay out of hot kernel instruction streams and register frames. */
#if defined(__CUDACC__)
#define GIZMO_GPU_DIAG_NOINLINE __noinline__
#elif defined(__HIPCC__) || defined(__clang__) || defined(__GNUC__)
#define GIZMO_GPU_DIAG_NOINLINE __attribute__((noinline, cold))
#else
#define GIZMO_GPU_DIAG_NOINLINE inline
#endif

/* HD (not __device__-only): host-side management functions that call endrun still
 * get compiled in the device pass, and clang rejects a __device__-only callee from
 * a __host__ caller (nvcc prunes it silently). The sentinel write is device-only;
 * on host this is a no-op (the host endrun path is the soft-stop request, which
 * does not route through here). On CUDA, trap poisons the context so post-fence
 * host code skips reading __managed__ memory; printing inside this cold noinline
 * helper preserves the exact file:line:code diagnostic on CUDA with zero hot-path
 * bloat. On HIP/ROCm, device printf pulls hidden_hostcall_buffer + buffer_wbl2
 * into every caller even across noinline calls, so HIP stays sentinel-only. */
static __host__ __device__ GIZMO_GPU_DIAG_NOINLINE void gizmo_gpu_device_record_error(int code, const char *file, int line, unsigned int file_hash) {
#if defined(__CUDA_ARCH__)
    if(atomicCAS(&gizmo_gpu_err_sentinel.set, 0, 1) == 0) {
        gizmo_gpu_err_sentinel.code = code;
        gizmo_gpu_err_sentinel.line = line;
        gizmo_gpu_err_sentinel.file_hash = file_hash;
        printf("ENDRUN(device): %s:%d code %d\n", file, line, code);
        __threadfence_system();
    }
#elif defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    (void)file;
    if(atomicCAS(&gizmo_gpu_err_sentinel.set, 0, 1) == 0) {
        gizmo_gpu_err_sentinel.code = code;
        gizmo_gpu_err_sentinel.line = line;
        gizmo_gpu_err_sentinel.file_hash = file_hash;
        __threadfence_system();
    }
#else
    (void)code; (void)file; (void)line; (void)file_hash;
#endif
}

static __host__ __device__ GIZMO_GPU_DIAG_NOINLINE void gizmo_gpu_device_record_warning(unsigned int file_hash, int line) {
#if defined(__CUDA_ARCH__) || __HIP_DEVICE_COMPILE__
    unsigned int cur = atomicAdd(&gizmo_gpu_err_sentinel.warn_count, 0u);
    while(cur != 0xFFFFFFFFu) {
        unsigned int old = atomicCAS(&gizmo_gpu_err_sentinel.warn_count, cur, cur + 1u);
        if(old == cur) {
            if(cur == 0u) {
                gizmo_gpu_err_sentinel.warn_line = line;
                gizmo_gpu_err_sentinel.warn_file_hash = file_hash;
            }
            break;
        }
        cur = old;
    }
#else
    (void)file_hash; (void)line;
#endif
}

#if defined(__cplusplus)
template<typename... Ts>
static __host__ __device__ inline void gizmo_gpu_discard_warn_args(Ts...) {}
#endif

static __host__ __device__ inline int gizmo_gpu_device_has_error(void) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    return __atomic_load_n(&gizmo_gpu_err_sentinel.set, __ATOMIC_RELAXED) != 0;
#elif defined(__CUDA_ARCH__)
    return (*(const volatile int *)&gizmo_gpu_err_sentinel.set) != 0;
#else
    return 0;
#endif
}

/* Host pass: consume (read + clear) this TU's sentinel. Returns 1 if a device
 * endrun was recorded since the last consume, else 0. Clearing avoids a later
 * check on the same TU re-reporting a stale device error. */
static inline int gizmo_gpu_consume_device_error(int *code, int *line, unsigned int *file_hash = nullptr) {
    if(gizmo_gpu_err_sentinel.set) {
        if(code) { *code = gizmo_gpu_err_sentinel.code; }
        if(line) { *line = gizmo_gpu_err_sentinel.line; }
        if(file_hash) { *file_hash = gizmo_gpu_err_sentinel.file_hash; }
        gizmo_gpu_err_sentinel.set = 0;
        return 1;
    }
    return 0;
}

static inline int gizmo_gpu_consume_device_warnings(unsigned int *count, int *first_line, unsigned int *file_hash = nullptr) {
    unsigned int n = __atomic_load_n(&gizmo_gpu_err_sentinel.warn_count, __ATOMIC_ACQUIRE);
    if(n != 0u) {
        int line = __atomic_load_n(&gizmo_gpu_err_sentinel.warn_line, __ATOMIC_RELAXED);
        unsigned int fh = __atomic_load_n(&gizmo_gpu_err_sentinel.warn_file_hash, __ATOMIC_RELAXED);
        unsigned int total = __atomic_exchange_n(&gizmo_gpu_err_sentinel.warn_count, 0u, __ATOMIC_ACQ_REL);
        if(total != 0u) {
            if(count) { *count = total; }
            if(first_line) { *first_line = line; }
            if(file_hash) { *file_hash = fh; }
            return 1;
        }
    }
    return 0;
}

#else  /* host-only build (e.g. Mac OpenMP): no device sentinel */

static inline int gizmo_gpu_consume_device_error(int *code, int *line, unsigned int *file_hash = nullptr) {
    (void)code; (void)line; (void)file_hash; return 0;
}

static inline int gizmo_gpu_consume_device_warnings(unsigned int *count, int *first_line, unsigned int *file_hash = nullptr) {
    (void)count; (void)first_line; (void)file_hash; return 0;
}

static inline int gizmo_gpu_device_has_error(void) {
    return 0;
}

#endif /* GIZMO_GPU_COMPILER */

#endif /* GPU_DEVICE_ERROR_SENTINEL_H */
