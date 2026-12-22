/* gpu_all_mirror.h — per-TU pure-HBM device mirror of `All`, with central
 * auto-registered resolver sync and HBM broadcast publication.
 *
 * Each GPU TU that includes this header gets its own private pure-device HBM
 * `static __device__ AllDeviceMirror` (NOT `__managed__`, avoiding unprefetched
 * fine-grain host-DRAM fetches across every GPU kernel) plus automatic
 * registration of a pure-host symbol-resolver callback with the central
 * registry owned by cooling/cooling.cc:
 *
 *   1. __attribute__((constructor)) function — fires before main() on both
 *      HIP and CUDA, touching ZERO GPU runtime APIs (safe before MPI_Init /
 *      Kokkos::initialize select the rank's GPU). Registers only a host
 *      function pointer that resolves this TU's `AllDeviceMirror` via
 *      hipGetSymbolAddress / cudaGetSymbolAddress on first sync.
 *   2. Dispatch-boundary belt — every call to GIZMO_GPU_ENSURE_ALL_FRESH()
 *      ensures this TU's resolver is registered and invokes gizmo_gpu_sync_all().
 *   3. Lazy resolution & HBM broadcast — gizmo_gpu_sync_all() resolves any new
 *      TU resolvers on the bound Kokkos GPU (failing closed on resolution or
 *      duplicate-address errors), performs ONE single H2D copy into a staging
 *      HBM buffer when host `All` bytes change, and broadcasts at HBM bandwidth
 *      into all registered TU mirrors on the Kokkos execution stream.
 *
 * During the device compilation pass (__CUDA_ARCH__ /
 * __HIP_DEVICE_COMPILE__), `#define All AllDeviceMirror` redirects
 * device-side `All.*` reads to the TU's local HBM mirror. Host-pass reads in
 * the same TU see the regular host extern `All`. Keeping `All` mapped to a
 * single identifier preserves scoped enums/identifiers named `All`.
 *
 * Why per-TU mirrors rather than one shared symbol:
 * Cross-TU `extern __managed__` and `extern __device__` both require
 * CUDA Relocatable Device Code (`-rdc=true` / `-dc`), which this
 * Makefile does not enable. Per-TU `static __device__` mirrors with a single
 * H2D copy + HBM broadcast kernel give identical single-source ergonomics and
 * pure-HBM scalar/L1-cached reads without RDC (~2–3 MB total HBM per rank).
 *
 * On host-only Kokkos backends (GIZMO_GPU_COMPILER undef): `All` is the
 * regular host extern; no mirror exists.
 *
 * Conventionally included before allvars.h in GPU TUs.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
#ifndef GPU_ALL_MIRROR_H
#define GPU_ALL_MIRROR_H

#include "global_data_all_struct.h"
#include <cstddef>
#include <cstring>

/* Rank-local timing statistics are only consumed by host logging. Preserve
 * their order and storage in All for binary restarts. Compare every other
 * byte, including TimeLimitCPU between the two timing regions. */
static inline bool gizmo_all_mirror_equal(const global_data_all_processes &a,
                                         const global_data_all_processes &b)
{
    using AllType = global_data_all_processes;
    constexpr std::size_t counts = offsetof(AllType, CPU_TimeBinCountMeasurements);
    constexpr std::size_t counts_end = counts + sizeof(a.CPU_TimeBinCountMeasurements);
    constexpr std::size_t measurements = offsetof(AllType, CPU_TimeBinMeasurements);
    constexpr std::size_t measurements_end = measurements + sizeof(a.CPU_TimeBinMeasurements);
    constexpr std::size_t sum = offsetof(AllType, CPU_Sum);
    constexpr std::size_t sum_end = sum + sizeof(a.CPU_Sum);
    static_assert(counts_end <= measurements && measurements_end <= sum &&
                  sum_end <= sizeof(AllType), "All timing fields must be in declaration order");
    const auto *x = reinterpret_cast<const unsigned char *>(&a);
    const auto *y = reinterpret_cast<const unsigned char *>(&b);
    return std::memcmp(x, y, counts) == 0 &&
           std::memcmp(x + counts_end, y + counts_end, measurements - counts_end) == 0 &&
           std::memcmp(x + measurements_end, y + measurements_end, sum - measurements_end) == 0 &&
           std::memcmp(x + sum_end, y + sum_end, sizeof(AllType) - sum_end) == 0;
}


/* Host extern, declared in both compilation passes so the host pass of a
   GPU TU sees the real host extern even when the device-pass macro fires
   below. */
extern struct global_data_all_processes All;

#if defined(GIZMO_GPU_COMPILER)

#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif
/* Central registry entry point. Defined in cooling/cooling.cc using a
 * Meyer's-singleton vector so static-init-order across TUs is safe.
 * Registers a pure-host per-TU symbol resolver callback (NO GPU runtime call
 * before main()) that resolves this TU's pure-HBM `static __device__ AllDeviceMirror`
 * address after MPI + Kokkos device selection. De-duplicates on call. */
typedef void *(*gizmo_all_device_addr_fn_t)(void);
void gizmo_register_all_device_resolver(gizmo_all_device_addr_fn_t resolver);
#ifdef __cplusplus
}
#endif

/* Per-TU private mirror in pure device HBM (`static __device__`, NOT `__managed__`).
 * Every device-side `All.*` read hits pure HBM through the GPU scalar/L1 cache with
 * zero pointer indirection and zero fine-grain host-DRAM traffic. Keeping `All`
 * mapped to a single identifier (`AllDeviceMirror`) preserves scoped enums/identifiers
 * named `All` across all headers. */
static __device__ struct global_data_all_processes AllDeviceMirror;

static void *gizmo_all_device_mirror_addr_this_tu(void)
{
    void *p = nullptr;
#if defined(__HIPCC__) || defined(KOKKOS_ENABLE_HIP)
    if(hipGetSymbolAddress(&p, HIP_SYMBOL(AllDeviceMirror)) == hipSuccess && p) {
        return p;
    }
    (void) hipGetLastError();
    return nullptr;
#elif defined(__CUDACC__) || defined(KOKKOS_ENABLE_CUDA)
    if(cudaGetSymbolAddress(&p, AllDeviceMirror) == cudaSuccess && p) {
        return p;
    }
    (void) cudaGetLastError();
    return nullptr;
#else
    return nullptr;
#endif
}

/* Per-TU registration helper. Touches ZERO HIP/CUDA runtime APIs, so it is safe
 * to invoke from pre-main __attribute__((constructor)) on multi-GPU nodes before
 * MPI_Init / Kokkos::initialize select the rank's GPU. */
static inline void gizmo_all_device_mirror_register_this_tu(void) {
    static bool registered = false;
    if(!registered) {
        gizmo_register_all_device_resolver(&gizmo_all_device_mirror_addr_this_tu);
        registered = true;
    }
}

/* Broad safety net. Fires before main() in every GPU TU that
 * includes this header. Registers only a host function pointer (no GPU API calls). */
namespace {
    __attribute__((constructor))
    static void _gizmo_all_device_mirror_autoreg(void) {
        gizmo_all_device_mirror_register_this_tu();
    }
}

/* Device-compilation-pass-only redirect. `__CUDA_ARCH__` is defined by
   nvcc only during the device-side compile pass; `__HIP_DEVICE_COMPILE__`
   is the HIP equivalent. On the host pass of the same GPU TU, the
   redirect is NOT defined, so `All.foo` resolves to the host extern
   declared above. */
#if defined(__CUDA_ARCH__) || __HIP_DEVICE_COMPILE__
#define All AllDeviceMirror
#endif

/* Declared with normal C++ linkage in core/proto.h; do NOT add extern
   "C" here — a second declaration with different linkage would conflict. */
void gizmo_gpu_sync_all(void);

/* Central no-arg freshness guard. Layer 2: forces registration of this
 * TU's mirror (idempotent after first call), then runs the central
 * sync. Cheap and idempotent; safe to call at the top of any GPU
 * dispatch function. */
#define GIZMO_GPU_ENSURE_ALL_FRESH() do { \
    gizmo_all_device_mirror_register_this_tu(); \
    gizmo_gpu_sync_all(); \
} while(0)

#else  /* GIZMO_GPU_COMPILER undef — pure host build */

#define GIZMO_GPU_ENSURE_ALL_FRESH() ((void)0)

#endif

#endif /* GPU_ALL_MIRROR_H */
