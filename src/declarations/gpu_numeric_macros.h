/* gpu_numeric_macros.h — GPU-safe overrides of host-only math macros.
 *
 * glibc's isfinite / isnan expand to functions tagged host-only.  nvcc stubs
 * them to return 0 on device, so every device-side value appears non-finite.
 * The arithmetic replacements below are identical on host and device and
 * compile to cheap PTX/HIP comparison intrinsics.
 *
 * Include AFTER <math.h> (or the TU's stdlib preamble) and BEFORE any
 * _functions.h header that uses isfinite/isnan on device.
 *
 * No-op on pure-CPU builds (GIZMO_GPU_COMPILER undefined).
 */
#ifndef GIZMO_GPU_NUMERIC_MACROS_H
#define GIZMO_GPU_NUMERIC_MACROS_H

#ifdef GIZMO_GPU_COMPILER
#include <string.h>
static inline __device__ __host__ int gizmo_gpu_isfinite(double x) {
    /* Branchless IEEE-754 exponent-bit check (compiles to a single hardware
     * v_cmp_class_f64 on AMDGPU and integer bitmask on CUDA/CPU). Avoids both
     * `(x - x == 0.0)` FMA contraction into `fma(a, b, -x) != 0` on finite
     * products and extra CFG branches / 64-bit FP constants in register-heavy
     * device kernels (e.g., cooling.cc on ROCm 7.0.2). Evaluates `x` once. */
    static_assert(sizeof(double) == sizeof(unsigned long long),
                  "gizmo_gpu_isfinite requires 64-bit IEEE-754 double");
    unsigned long long bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}
static inline __device__ __host__ int gizmo_gpu_isnan(double x) {
    /* Branchless IEEE-754 bit check (immune to -ffast-math folding `x != x` to false). */
    unsigned long long bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL;
}
#undef isfinite
#undef isnan
#define isfinite(x) gizmo_gpu_isfinite((double)(x))
#define isnan(x)    gizmo_gpu_isnan((double)(x))
#endif

#endif /* GIZMO_GPU_NUMERIC_MACROS_H */
