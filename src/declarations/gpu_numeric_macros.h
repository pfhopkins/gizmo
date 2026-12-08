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
static inline __device__ __host__ int gizmo_gpu_isfinite(double x) {
    /* Range check avoids `(x - x == 0.0)`, which clang/hipcc under default FP
     * contraction fuses with an upstream `a * b` into `fma(a, b, -x) != 0`
     * (the rounding residual), falsely returning 0 for almost every finite
     * floating-point product on GPU. Also evaluates `x` only once. */
    return (x >= -1.7976931348623157e+308) && (x <= 1.7976931348623157e+308);
}
static inline __device__ __host__ int gizmo_gpu_isnan(double x) {
    return (x != x);
}
#undef isfinite
#undef isnan
#define isfinite(x) gizmo_gpu_isfinite((double)(x))
#define isnan(x)    gizmo_gpu_isnan((double)(x))
#endif

#endif /* GIZMO_GPU_NUMERIC_MACROS_H */
